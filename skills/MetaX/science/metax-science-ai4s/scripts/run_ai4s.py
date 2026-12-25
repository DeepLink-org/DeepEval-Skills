#!/usr/bin/env python3
"""Deterministic runner for the external ai4s_operator tool on MetaX GPUs.

Two engines, both reuse-only on the canonical CPU golden (never self-generate):
  --engine batch (default): benchmark_batch.py. Single visible GPU -> two batch
    processes (validate then performance). Multiple visible GPUs -> run_multi_gpu_batch.sh
    round-robin sharding, one batch process per GPU. Nested output layout.
  --engine single: benchmark_operator.py per operator, flat accuracy/<Op>.json +
    perf/<Op>.json (debug / single_test layout).

Clears the output directory first (freshness) and stamps a run-token marker tied
to AIBENCH_WORKLOAD_FINGERPRINT. Operator subset via --operators / AI4S_OPERATORS.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# baseline dir uses fp32/fp16/bf16; golden meta records the torch dtype name
DTYPE_META = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def _is_jax(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "import jax" in text or "from jax" in text


def _operators(tool_root: Path):
    op_dir = tool_root / "operators"
    return sorted(p for p in op_dir.glob("*.py") if not _is_jax(p))


def _filter_operators(ops, selection):
    """Select a subset by operator name (file stem). 'all'/empty keeps everything."""
    selection = (selection or "all").strip()
    if not selection or selection.lower() == "all":
        return ops
    wanted = {s.strip() for s in selection.split(",") if s.strip()}
    by_stem = {p.stem: p for p in ops}
    chosen, unknown = [], []
    for name in sorted(wanted):
        (chosen.append(by_stem[name]) if name in by_stem else unknown.append(name))
    if unknown:
        print(f"  warning: unknown operators skipped: {', '.join(unknown)}", flush=True)
    return chosen


def _canonical_golden(baseline: Path, dtype: str, scope: str, name: str):
    """Resolve a pre-built canonical CPU golden; return (path|None, reason).

    Never generates. Validates that the golden is the aligned CPU FP64 reference
    narrowed to the target dtype, so every chip compares against the same basis.
    """
    cand = baseline / dtype / scope / name
    meta_path = cand / "meta.json"
    if not meta_path.is_file():
        return None, "missing"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "unreadable-meta"
    if meta.get("status") != "success":
        return None, "golden-not-success"
    if meta.get("reference_device") != "cpu":
        return None, "not-cpu-reference"
    if meta.get("reference_dtype") != "float64":
        return None, "not-fp64-reference"
    if not meta.get("aligned"):
        return None, "not-aligned"
    if meta.get("target_dtype") != DTYPE_META.get(dtype):
        return None, "target-dtype-mismatch"
    for f in ("case.pt", "outputs.pt"):
        if not (cand / f).is_file():
            return None, f"missing-{f}"
    if scope == "forward_backward" and not (cand / "gradients.pt").is_file():
        return None, "missing-gradients.pt"
    return cand, "ok"


def _run(cmd, cwd, timeout, env=None):
    try:
        return subprocess.run(cmd, cwd=str(cwd), env=env or dict(os.environ),
                              timeout=timeout, check=False).returncode
    except subprocess.TimeoutExpired:
        return 124


def _visible_devices():
    """GPU ids allocated to this task (CUDA_VISIBLE_DEVICES or MACA_VISIBLE_DEVICES)."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        raw = os.environ.get("MACA_VISIBLE_DEVICES", "").strip()
    return [x.strip() for x in raw.split(",") if x.strip()] if raw else []


def _write_sidecars(out: Path, started: float, ok: int, total: int, missing: dict,
                    dtype: str, scope: str):
    duration = time.time() - started
    token = os.environ.get("AIBENCH_WORKLOAD_FINGERPRINT", "")
    (out / "aibench_run_token.txt").write_text(
        f"{token} {started:.6f} {duration:.6f} {ok}/{total}\n", encoding="utf-8")
    if missing:
        (out / "missing_golden.json").write_text(
            json.dumps({"dtype": dtype, "scope": scope, "missing": missing},
                       ensure_ascii=False, indent=2), encoding="utf-8")


def _run_single(args, golden_paths, ops, pytorch, scope, started, missing):
    """Single-operator engine: flat accuracy/<Op>.json + perf/<Op>.json."""
    runner = pytorch / "benchmark_operator.py"
    acc_dir = args.output_dir / "accuracy"
    perf_dir = args.output_dir / "perf"
    for d in (acc_dir, perf_dir):
        d.mkdir(parents=True, exist_ok=True)
    bw = ["--with-backward"] if args.with_backward else []
    print(f"[single] GPU validate+performance for {len(golden_paths)} operators", flush=True)
    ok = 0
    for op, g in golden_paths.items():
        name = op.stem
        common = [sys.executable, str(runner), "--file", str(op),
                  "--dtype", args.dtype, "--accept-grade", args.accept_grade] + bw
        rc_v = _run(common + ["--mode", "validate", "--device", "cuda",
                              "--golden", str(g), "--accuracy-repeat", str(args.accuracy_repeat),
                              "--output", str(acc_dir / f"{name}.json")],
                    pytorch, args.timeout)
        rc_p = _run(common + ["--mode", "performance", "--device", "cuda",
                              "--golden", str(g), "--warmup", str(args.warmup),
                              "--iterations", str(args.iterations),
                              "--execution-mode", "eager",
                              "--output", str(perf_dir / f"{name}.json")],
                    pytorch, args.timeout)
        if rc_v in (0, 2) and rc_p == 0:
            ok += 1
        print(f"  {name}: validate={rc_v} perf={rc_p}", flush=True)
    return ok


def _batch_outcomes(summary_path: Path, phase: str, return_code: int):
    if return_code not in (0, 1):
        raise SystemExit(f"AI4S {phase} subprocess failed (exit {return_code})")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        outcomes = summary["outcomes"]
        if summary["mode"] != phase or not isinstance(outcomes, list) or not outcomes:
            raise ValueError("unrecognized batch summary")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"AI4S {phase} produced no usable summary at {summary_path}: {exc}") from exc
    return outcomes


def _run_batch(args, golden_paths, ops, pytorch, scope, started, missing):
    """Batch engine: benchmark_batch.py (1 GPU) or run_multi_gpu_batch.sh (>1 GPU).

    Validation uses the canonical golden directory. Single-GPU CUDA Graph
    performance uses calibrated cases independently of validation outcomes.
    """
    out = args.output_dir
    golden_dir = args.golden_baseline / args.dtype / scope
    selected = list(golden_paths.keys())
    devs = _visible_devices()
    bw = ["--with-backward"] if args.with_backward else []

    if len(devs) > 1:
        # Multi-GPU round-robin sharding via the tool's external script.
        sh = pytorch / "run_multi_gpu_batch.sh"
        op_dir = out / "_selected_operators"
        op_dir.mkdir(parents=True, exist_ok=True)
        for op in selected:
            link = op_dir / op.name
            if not link.exists():
                link.symlink_to(op)
        env = {**os.environ,
               "SKIP_GOLDEN": "1", "GOLDEN_DIR": str(golden_dir),
               "SKIP_ACCURACY_GATE": "1",
               "WITH_BACKWARD": "1" if args.with_backward else "0",
               "EXECUTION_MODE": args.execution_mode, "GRAPH_FALLBACK": "error",
               "ACCURACY_REPEAT": str(args.accuracy_repeat),
               "ACCURACY_PROBE": str(args.accuracy_probe),
               "WARMUP": str(args.warmup)}
        # run_multi_gpu_batch.sh pins each worker with CUDA_VISIBLE_DEVICES=<card>;
        # clear MACA_VISIBLE_DEVICES so the parent allocation cannot shadow per-worker pinning.
        env.pop("MACA_VISIBLE_DEVICES", None)
        cmd = ["bash", str(sh), str(op_dir), str(out), args.dtype,
               args.accept_grade, ",".join(devs)]
        print(f"[batch] multi-GPU sharding across {len(devs)} GPUs ({','.join(devs)}) "
              f"for {len(selected)} operators", flush=True)
        rc = _run(cmd, pytorch, args.timeout, env=env)
        print(f"[batch] run_multi_gpu_batch.sh exit={rc} "
              f"(below-grade also exits 1; judge by perf files)", flush=True)
        if rc == 2:
            # Argument validation failed: nothing ran, and stale files from a prior
            # run would otherwise be collected as if they were this run's results.
            raise SystemExit(f"multi-GPU script rejected the arguments (exit 2); "
                             f"execution_mode={args.execution_mode}")
    else:
        # Single-GPU batch: validate then performance, reuse-only.
        batch = pytorch / "benchmark_batch.py"
        op_list = out / "_operator_list.txt"
        op_list.write_text("\n".join(op.name for op in selected) + "\n", encoding="utf-8")
        common = [sys.executable, str(batch),
                  "--operator-dir", str(args.tool_root / "operators"),
                  "--device", "cuda", "--dtype", args.dtype,
                  "--accept-grade", args.accept_grade,
                  "--output-dir", str(out)] + bw
        golden_args = ["--golden-dir", str(golden_dir)]
        target = out / scope / "reports" / "cuda" / args.dtype
        perf_dir = out / scope / "perf" / "cuda" / args.dtype
        passed = set()
        if selected:
            print(f"[batch] validating {len(selected)} operators on one GPU", flush=True)
            rc_v = _run(common + golden_args + ["--mode", "validate", "--operator-list", str(op_list),
                                  "--accuracy-repeat", str(args.accuracy_repeat),
                                  "--accuracy-probe", str(args.accuracy_probe),
                                  "--warmup", str(args.warmup),
                                  "--execution-mode", args.execution_mode], pytorch, args.timeout)
            validation = _batch_outcomes(target / "validate.summary.json", "validate", rc_v)
            passed = {row["op"] for row in validation
                      if row.get("mode") == "validate" and row.get("status") == "success"}
            print(f"[batch] validation exit={rc_v}. {len(passed)} passed.", flush=True)
        else:
            print("[batch] validation skipped: no compatible canonical golden", flush=True)
        if any(perf_dir.rglob("*.json")):
            raise SystemExit("AI4S validate wrote perf JSONs. Update the mounted tool to a version "
                             "that keeps validation timings in its accuracy JSONs.")

        fixed_cases = None
        if args.execution_mode == "cuda_graph":
            table_path = pytorch / "fixed_graph_repeats.json"
            try:
                fixed_cases = json.loads(table_path.read_text(encoding="utf-8"))["cases"]
                if not isinstance(fixed_cases, dict) or not fixed_cases:
                    raise ValueError("empty or invalid fixed K table")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"cannot load the fixed K table at {table_path}: {exc}") from exc
        if fixed_cases is not None:
            eligible = [op for op in ops if op.stem in fixed_cases]
            # Replay the canonical golden case (saved tensors) rather than regenerating
            # from seed: regeneration is torch-version-sensitive and breaks the fixed-K
            # input fingerprint across environments. --skip-accuracy-gate keeps fixed-K
            # selection independent of validation grades.
            perf_case_args = golden_args + ["--skip-accuracy-gate"]
        else:
            eligible = [op for op in selected if op.stem in passed]
            perf_case_args = golden_args
        print(f"[batch] {len(eligible)} selected for performance.", flush=True)
        if not eligible:
            return 0

        perf_list = out / "_performance_operator_list.txt"
        perf_list.write_text("\n".join(op.name for op in eligible) + "\n", encoding="utf-8")
        rc_p = _run(common + perf_case_args + ["--mode", "performance", "--operator-list", str(perf_list),
                              "--warmup", str(args.warmup), "--iterations", str(args.iterations),
                              "--execution-mode", args.execution_mode], pytorch, args.timeout)
        perf_outcomes = _batch_outcomes(target / args.execution_mode / "performance.summary.json",
                                        "performance", rc_p)
        successful = {row["op"] for row in perf_outcomes
                      if row.get("mode") == "performance" and row.get("status") == "success"}
        if fixed_cases is not None:
            for op in successful:
                result = json.loads((perf_dir / args.execution_mode / f"{op}.json").read_text(encoding="utf-8"))
                entry = fixed_cases[op]
                if (result.get("graph_repeats"), result.get("fixed_graph_case_id")) != (
                        entry["graph_repeats"], entry["case_id"]):
                    raise SystemExit(f"AI4S performance result for {op} does not match the fixed K table")
        print(f"[batch] performance exit={rc_p}. {len(successful)}/{len(eligible)} succeeded.", flush=True)
        return len(successful)

    # Count produced perf JSONs (batch exit code is not a reliable success signal).
    perf_files = list(out.glob("**/perf/cuda/*/*/*.json")) + list(out.glob("**/perf/cuda/*/*.json"))
    ok = sum(1 for p in perf_files if _perf_success(p))
    return ok


def _perf_success(path: Path) -> bool:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return d.get("status") == "success" and bool(d.get("metrics", {}).get("kernel_time_us"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool-root", type=Path, default=Path("/workspace/ai4s"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--with-backward", action="store_true")
    parser.add_argument("--accept-grade", default="B")
    parser.add_argument("--accuracy-probe", type=int, default=10,
                        help="compare this many repeats first; stop comparing once all agree")
    parser.add_argument("--accuracy-repeat", type=int, default=None,
                        help="graded validation repeats; defaults to --iterations so accuracy and "
                             "timing use the same sample count and the same median statistic")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--golden-baseline", type=Path, required=True,
                        help="canonical CPU golden baseline <baseline>/<dtype>/<scope>/<Op>; "
                             "reuse-only (never self-generate) so all chips share one aligned reference")
    parser.add_argument("--operators", default=None,
                        help="comma-separated operator names (file stems) to run; "
                             "default: env AI4S_OPERATORS, or 'all' for the full set")
    parser.add_argument("--execution-mode", default=os.environ.get("AI4S_EXECUTION_MODE", "eager"),
                        choices=("eager", "cuda_graph", "compile", "compile_cudagraph"),
                        help="execution path; each is measured separately, no fallback")
    parser.add_argument("--engine", choices=("batch", "single"), default="batch",
                        help="batch (default): benchmark_batch.py, multi-GPU sharding when >1 "
                             "visible GPU; single: benchmark_operator.py per op (flat layout)")
    args = parser.parse_args()
    if args.accuracy_repeat is None:
        args.accuracy_repeat = args.iterations

    pytorch = args.tool_root / "pytorch"
    if not (pytorch / "benchmark_operator.py").is_file():
        print(f"ai4s tool not found at {pytorch}", file=sys.stderr)
        return 2

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ops = _operators(args.tool_root)
    selection = args.operators if args.operators is not None else os.environ.get("AI4S_OPERATORS", "all")
    ops = _filter_operators(ops, selection)
    if not ops:
        print(f"no operators selected (selection={selection!r})", file=sys.stderr)
        return 2
    print(f"[select] {len(ops)} operators (selection={selection!r}, engine={args.engine})", flush=True)

    scope = "forward_backward" if args.with_backward else "forward"
    started = time.time()

    # Resolve canonical CPU golden from the baseline ONLY (never generate). An
    # operator without a valid aligned golden is skipped in validation and reported.
    golden_paths = {}
    missing = {}
    for op in ops:
        path, reason = _canonical_golden(args.golden_baseline, args.dtype, scope, op.stem)
        if path is not None:
            golden_paths[op] = path
        else:
            missing[op.stem] = reason
    print(f"[golden] canonical: {len(golden_paths)} reused, {len(missing)} skipped for validation "
          f"(no aligned baseline golden; not self-generated)", flush=True)
    for name, reason in sorted(missing.items()):
        print(f"  {name}: skip ({reason})", flush=True)
    fixed_batch = (args.engine == "batch" and args.execution_mode == "cuda_graph"
                   and len(_visible_devices()) <= 1)
    if not golden_paths and not fixed_batch:
        _write_sidecars(args.output_dir, started, 0, len(ops), missing, args.dtype, scope)
        print("no canonical golden for any selected operator; "
              "build the baseline on the reference CPU first", file=sys.stderr)
        return 2

    if args.engine == "single":
        ok = _run_single(args, golden_paths, ops, pytorch, scope, started, missing)
    else:
        ok = _run_batch(args, golden_paths, ops, pytorch, scope, started, missing)

    _write_sidecars(args.output_dir, started, ok, len(ops), missing, args.dtype, scope)
    print(f"ai4s {args.engine} run: {ok} operators produced perf results "
          f"({len(missing)} without canonical golden, {len(ops)} selected)", flush=True)
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
