#!/usr/bin/env python3
"""Deterministic single-operator runner for the external ai4s_operator tool.

Runs benchmark_operator.py per operator (golden -> validate -> performance),
mirroring the single_test layout: one accuracy JSON and one perf JSON per op.
No batch/multi-GPU sharding. Clears the output directory first (freshness) and
stamps a run-token marker tied to AIBENCH_WORKLOAD_FINGERPRINT.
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


def _run(cmd, cwd, timeout):
    try:
        return subprocess.run(cmd, cwd=str(cwd), env=dict(os.environ),
                              timeout=timeout, check=False).returncode
    except subprocess.TimeoutExpired:
        return 124


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool-root", type=Path, default=Path("/workspace/ai4s"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--with-backward", action="store_true")
    parser.add_argument("--accept-grade", default="B")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--golden-baseline", type=Path, required=True,
                        help="canonical CPU golden baseline <baseline>/<dtype>/<scope>/<Op>; "
                             "reuse-only (never self-generate) so all chips share one aligned reference")
    parser.add_argument("--operators", default=None,
                        help="comma-separated operator names (file stems) to run; "
                             "default: env AI4S_OPERATORS, or 'all' for the full set")
    args = parser.parse_args()

    pytorch = args.tool_root / "pytorch"
    runner = pytorch / "benchmark_operator.py"
    if not runner.is_file():
        print(f"ai4s tool not found at {pytorch}", file=sys.stderr)
        return 2

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    acc_dir = args.output_dir / "accuracy"
    perf_dir = args.output_dir / "perf"
    for d in (acc_dir, perf_dir):
        d.mkdir(parents=True, exist_ok=True)

    ops = _operators(args.tool_root)
    selection = args.operators if args.operators is not None else os.environ.get("AI4S_OPERATORS", "all")
    ops = _filter_operators(ops, selection)
    if not ops:
        print(f"no operators selected (selection={selection!r})", file=sys.stderr)
        return 2
    print(f"[select] {len(ops)} operators (selection={selection!r})", flush=True)

    bw = ["--with-backward"] if args.with_backward else []
    scope = "forward_backward" if args.with_backward else "forward"
    started = time.time()

    # Phase 1: resolve canonical CPU golden from the baseline ONLY (never generate).
    # An operator without a valid aligned golden is skipped and reported, so a
    # domestic chip can never substitute its own unaligned CPU reference.
    golden_paths = {}
    missing = {}
    for op in ops:
        path, reason = _canonical_golden(args.golden_baseline, args.dtype, scope, op.stem)
        if path is not None:
            golden_paths[op] = path
        else:
            missing[op.stem] = reason
    print(f"[phase 1] canonical golden: {len(golden_paths)} reused, "
          f"{len(missing)} skipped (no aligned baseline golden; not self-generated)", flush=True)
    if missing:
        for name, reason in sorted(missing.items()):
            print(f"  {name}: skip ({reason})", flush=True)
        (args.output_dir / "missing_golden.json").write_text(
            json.dumps({"dtype": args.dtype, "scope": scope, "missing": missing},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    if not golden_paths:
        print("no canonical golden for any selected operator; "
              "build the baseline on the reference CPU first", file=sys.stderr)
        return 2

    # Phase 2: GPU validate + performance for operators with a valid golden.
    print(f"[phase 2] GPU validate+performance for {len(golden_paths)} operators", flush=True)
    ok = 0
    for op, g in golden_paths.items():
        name = op.stem
        common = [sys.executable, str(runner), "--file", str(op),
                  "--dtype", args.dtype, "--accept-grade", args.accept_grade] + bw
        rc_v = _run(common + ["--mode", "validate", "--device", "cuda",
                              "--golden", str(g), "--output", str(acc_dir / f"{name}.json")],
                    pytorch, args.timeout)
        rc_p = _run(common + ["--mode", "performance", "--device", "cuda",
                              "--golden", str(g), "--warmup", str(args.warmup),
                              "--iterations", str(args.iterations),
                              "--execution-mode", "cuda_graph", "--graph-fallback", "eager",
                              "--output", str(perf_dir / f"{name}.json")],
                    pytorch, args.timeout)
        # validate exit 2 = below accept grade (still a valid graded result).
        if rc_v in (0, 2) and rc_p == 0:
            ok += 1
        print(f"  {name}: validate={rc_v} perf={rc_p}", flush=True)

    duration = time.time() - started
    token = os.environ.get("AIBENCH_WORKLOAD_FINGERPRINT", "")
    (args.output_dir / "aibench_run_token.txt").write_text(
        f"{token} {started:.6f} {duration:.6f} {ok}/{len(ops)}\n", encoding="utf-8"
    )
    print(f"ai4s single-op run: {ok}/{len(golden_paths)} evaluated operators produced results "
          f"({len(missing)} skipped for missing canonical golden, {len(ops)} selected)", flush=True)
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
