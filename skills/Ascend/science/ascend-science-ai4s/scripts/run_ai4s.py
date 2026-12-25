#!/usr/bin/env python3
"""Run the external AI4S tool on allocated Ascend NPUs, reusing canonical CPU golden."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

DTYPE_META = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
EXECUTION_MODES = ("eager", "cuda_graph")


def select_operators(root: Path, selection: str) -> list[Path]:
    candidates = {}
    for path in sorted((root / "operators").glob("*.py")):
        source = path.read_text(encoding="utf-8", errors="ignore")
        if "import jax" not in source and "from jax" not in source:
            candidates[path.stem] = path
    if not selection.strip() or selection.strip().lower() == "all":
        return list(candidates.values())
    names = {name.strip() for name in selection.split(",") if name.strip()}
    if names - candidates.keys():
        print(f"warning: unknown operators skipped: {', '.join(sorted(names - candidates.keys()))}", flush=True)
    return [candidates[name] for name in sorted(names & candidates.keys())]


def golden_reason(baseline: Path, op: Path, dtype: str, backward: bool) -> str | None:
    scope = "forward_backward" if backward else "forward"
    directory = baseline / dtype / scope / op.stem
    try:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "missing-or-unreadable-meta"
    expected = {
        "schema_version": 2, "status": "success", "op": op.stem,
        "reference_device": "cpu", "reference_dtype": "float64", "aligned": True,
        "target_dtype": DTYPE_META[dtype], "with_backward": backward, "seed": 42,
        "source_sha256": hashlib.sha256(op.read_bytes()).hexdigest(),
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            return f"mismatch-{key}"
    files = ["case.pt", "outputs.pt"] + (["gradients.pt"] if backward else [])
    for name in files:
        if not (directory / name).is_file():
            return f"missing-{name}"
    return None


def prepare_npu_tool(tool_root: Path, work_root: Path, execution_mode: str = "eager") -> Path:
    """Adapt the CUDA-only external runner in a private copy, leaving mounted code read-only.

    The native NPU paths use torch.npu device contexts, Events, streams, memory
    APIs and NPUGraph capture/replay.
    Keep the upstream grading, inputs, timing statistics and batch orchestration intact.
    """
    source_dir = tool_root / "pytorch"
    target_dir = work_root / "pytorch"
    target_dir.mkdir()
    for path in source_dir.iterdir():
        if path.is_file():
            (target_dir / path.name).symlink_to(path)
    (work_root / "operators").symlink_to(tool_root / "operators", target_is_directory=True)
    (work_root / "accuracy_policy.json").symlink_to(tool_root / "accuracy_policy.json")

    operator = (source_dir / "benchmark_operator.py").read_text(encoding="utf-8")
    for marker in ('import torch\n', 'device.type == "cuda"', 'torch.cuda.Event', '("cpu", "cuda")', '"cuda_event"'):
        if marker not in operator:
            raise RuntimeError(f"unsupported benchmark_operator.py: missing {marker!r}")
    operator = (operator.replace('import torch\n', 'import torch\nimport torch_npu\n', 1)
                .replace('device.type == "cuda"', 'device.type == "npu"')
                .replace('device.type != "cuda"', 'device.type != "npu"')
                .replace('("cpu", "cuda")', '("cpu", "npu")')
                .replace('torch.cuda.OutOfMemoryError', 'torch.OutOfMemoryError')
                .replace('torch.cuda.', 'torch.npu.')
                .replace('"cuda_event"', '"npu_event"')
                .replace('sum_of_cuda_event_replay_durations', 'sum_of_npu_event_replay_durations')
                .replace('CUDA graph setup failed', 'NPU graph setup failed'))
    path = target_dir / "benchmark_operator.py"
    path.unlink()
    path.write_text(operator, encoding="utf-8")

    batch = (source_dir / "benchmark_batch.py").read_text(encoding="utf-8")
    for marker in ('args.device != "cuda"', 'args.device.startswith("cuda:")'):
        if marker not in batch:
            raise RuntimeError(f"unsupported benchmark_batch.py: missing {marker!r}")
    batch = (batch.replace('args.device != "cuda"', 'args.device != "npu"')
             .replace('args.device.startswith("cuda:") and args.device[5:].isdigit()',
                      'args.device.startswith("npu:") and args.device[4:].isdigit()')
             .replace('--device must be cpu, cuda or cuda:<index>', '--device must be cpu, npu or npu:<index>'))
    path = target_dir / "benchmark_batch.py"
    path.unlink()
    path.write_text(batch, encoding="utf-8")

    if execution_mode == "cuda_graph":
        graph = (source_dir / "cuda_graph_runner.py").read_text(encoding="utf-8")
        for marker in ('torch.cuda.CUDAGraph()', 'torch.cuda.graph(', 't.device.type != "cuda"'):
            if marker not in graph:
                raise RuntimeError(f"unsupported cuda_graph_runner.py: missing {marker!r}")
        graph = (graph.replace('t.device.type != "cuda"', 't.device.type != "npu"')
                 .replace('torch.cuda.CUDAGraph()', 'torch.npu.NPUGraph()')
                 .replace('torch.cuda.', 'torch.npu.')
                 .replace('graph inputs must all be CUDA tensors', 'graph inputs must all be NPU tensors'))
        path = target_dir / "cuda_graph_runner.py"
        path.unlink()
        path.write_text(graph, encoding="utf-8")
    return target_dir


def batch_outcomes(path: Path, phase: str, returncode: int) -> list[dict]:
    if returncode not in (0, 1):
        raise RuntimeError(f"AI4S {phase} subprocess failed (exit {returncode})")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("mode") != phase or not data.get("outcomes"):
        raise RuntimeError(f"AI4S {phase} produced no usable summary at {path}")
    return data["outcomes"]


def run_shard(args, tool: Path, out: Path, device: str, ops: list[Path]) -> int:
    scope = "forward_backward" if args.with_backward else "forward"
    out.mkdir(parents=True, exist_ok=True)
    op_list = out / "_operator_list.txt"
    op_list.write_text("\n".join(op.name for op in ops) + "\n", encoding="utf-8")
    env = {**os.environ, "ASCEND_RT_VISIBLE_DEVICES": device, "PYTHONDONTWRITEBYTECODE": "1"}
    common = [sys.executable, str(tool / "benchmark_batch.py"),
              "--operator-dir", str(args.tool_root / "operators"), "--operator-list", str(op_list),
              "--device", "npu", "--dtype", args.dtype, "--accept-grade", args.accept_grade,
              "--policy", str(args.tool_root / "accuracy_policy.json"),
              "--golden-dir", str(args.golden_baseline / args.dtype / scope),
              "--output-dir", str(out), "--execution-mode", args.execution_mode, "--graph-fallback", "error"]
    if args.with_backward:
        common.append("--with-backward")
    report = out / scope / "reports" / "npu" / args.dtype
    print(f"[npu {device}] validating {len(ops)} operators", flush=True)
    result = subprocess.run(common + ["--mode", "validate", "--accuracy-repeat", str(args.accuracy_repeat),
                                     "--accuracy-probe", str(args.accuracy_probe), "--warmup", str(args.warmup)],
                            cwd=tool, env=env, timeout=args.timeout, check=False)
    outcomes = batch_outcomes(report / "validate.summary.json", "validate", result.returncode)
    measured = {row["op"] for row in outcomes
                if row.get("status") in ("success", "below_accept_grade") and row.get("mode") == "validate"}
    selected = [op for op in ops if op.stem in measured]
    if not selected:
        print(f"[npu {device}] no validation successes for performance", flush=True)
        return 0
    op_list.write_text("\n".join(op.name for op in selected) + "\n", encoding="utf-8")
    result = subprocess.run(common + ["--mode", "performance", "--skip-accuracy-gate", "--warmup", str(args.warmup),
                                     "--iterations", str(args.iterations)],
                            cwd=tool, env=env, timeout=args.timeout, check=False)
    outcomes = batch_outcomes(report / args.execution_mode / "performance.summary.json", "performance", result.returncode)
    successful = {row["op"] for row in outcomes if row.get("status") == "success" and row.get("mode") == "performance"}
    if args.execution_mode == "cuda_graph":
        perf_dir = out / scope / "perf" / "npu" / args.dtype / args.execution_mode
        for op in successful:
            performance = json.loads((perf_dir / f"{op}.json").read_text(encoding="utf-8"))
            fixed = args.fixed_cases[op]
            if (performance.get("graph_repeats"), performance.get("fixed_graph_case_id")) != (
                    fixed["graph_repeats"], fixed["case_id"]):
                raise RuntimeError(f"NPU Graph result for {op} does not match the fixed K table")
    print(f"[npu {device}] {len(successful)}/{len(selected)} performance successes", flush=True)
    return len(successful)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-root", type=Path, default=Path("/workspace/ai4s"))
    parser.add_argument("--golden-baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPE_META, default="fp32")
    parser.add_argument("--with-backward", action="store_true")
    parser.add_argument("--accept-grade", default="B")
    parser.add_argument("--operators", default=os.environ.get("AI4S_OPERATORS", "all"))
    parser.add_argument("--execution-mode", choices=EXECUTION_MODES, default=os.environ.get("AI4S_EXECUTION_MODE", "eager"))
    parser.add_argument("--accuracy-probe", type=int, default=10)
    parser.add_argument("--accuracy-repeat", type=int)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=21600)
    args = parser.parse_args()
    configured_mode = os.environ.get("AI4S_EXECUTION_MODE")
    if args.execution_mode not in EXECUTION_MODES or (configured_mode is not None and configured_mode != args.execution_mode):
        parser.error("AI4S_EXECUTION_MODE must be eager or cuda_graph and agree with --execution-mode")
    args.accuracy_repeat = args.iterations if args.accuracy_repeat is None else args.accuracy_repeat
    if min(args.iterations, args.accuracy_probe, args.accuracy_repeat, args.timeout) <= 0 or args.warmup < 0:
        parser.error("iterations, accuracy repeats/probe and timeout must be positive; warmup must be nonnegative")
    devices = [value.strip() for value in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",") if value.strip()]
    if not devices or any(not device.isdigit() for device in devices) or len(set(devices)) != len(devices):
        parser.error("ASCEND_RT_VISIBLE_DEVICES must contain the allocated physical NPU IDs")
    args.tool_root = args.tool_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.golden_baseline = args.golden_baseline.resolve()
    operators = select_operators(args.tool_root, args.operators)
    if not operators:
        parser.error("no PyTorch operators selected")
    args.fixed_cases = {}
    if args.execution_mode == "cuda_graph":
        table = json.loads((args.tool_root / "pytorch" / "fixed_graph_repeats.json").read_text(encoding="utf-8"))
        profile = table["profile"]
        if (args.dtype, args.with_backward, args.warmup, args.iterations) != (
                profile["dtype"], profile["with_backward"], profile["warmup"], profile["iterations"]):
            parser.error("Graph execution requires the fixed Graph table profile: fp32, --with-backward, --warmup 20, --iterations 100")
        args.fixed_cases = table["cases"]
        if not args.fixed_cases:
            parser.error("fixed Graph table contains no calibrated operators")
    missing = {}
    missing_fixed = []
    selected = []
    for op in operators:
        reason = golden_reason(args.golden_baseline, op, args.dtype, args.with_backward)
        if reason:
            missing[op.stem] = reason
        elif args.execution_mode == "cuda_graph" and op.stem not in args.fixed_cases:
            missing_fixed.append(op.stem)
        else:
            selected.append(op)
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)
    if missing:
        scope = "forward_backward" if args.with_backward else "forward"
        (args.output_dir / "missing_golden.json").write_text(
            json.dumps({"dtype": args.dtype, "scope": scope, "missing": missing}, indent=2), encoding="utf-8")
    if missing_fixed:
        (args.output_dir / "missing_fixed_graph.json").write_text(
            json.dumps({"operators": missing_fixed}, indent=2), encoding="utf-8")
    print(f"[select] {len(selected)} eligible, {len(missing)} without compatible golden, {len(missing_fixed)} without fixed Graph K", flush=True)
    if not selected:
        parser.error("no operators with compatible canonical golden and required execution profile")
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="ai4s-npu-") as workspace:
        tool = prepare_npu_tool(args.tool_root, Path(workspace), args.execution_mode)
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(run_shard, args, tool,
                                   args.output_dir if len(devices) == 1 else args.output_dir / f"npu_{device}",
                                   device, selected[index::len(devices)])
                       for index, device in enumerate(devices) if selected[index::len(devices)]]
            successful = sum(future.result() for future in futures)
    duration = time.time() - started
    token = os.environ.get("AIBENCH_WORKLOAD_FINGERPRINT", "")
    (args.output_dir / "aibench_run_token.txt").write_text(
        f"{token} {started:.6f} {duration:.6f} {successful}/{len(operators)}\n", encoding="utf-8")
    print(f"AI4S Ascend: {successful} operators produced performance results ({len(missing)} without compatible golden)", flush=True)
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
