#!/usr/bin/env python3
"""Deterministically convert ai4s_operator accuracy/perf JSON into Result Contract 2.0.

Reads the tool's per-op accuracy JSON (validate) and perf JSON (performance),
joins them by (op, dtype, scope), and emits one case per operator measurement.
Grade strings are carried in case metadata; a policy-aware numeric grade_score
and objective error/timing metrics are the case metrics. Identity comes from the
AIBENCH_* environment injected by AIBenchAgent.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from typing import Dict, List, Optional

DTYPE_NORMALIZE = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16", "float64": "fp64"}
# Timing execution mode -> orthogonal (compile, graph) case dimensions.
# execution_mode is a timing-semantics difference, so it must be part of case
# identity: a graph-replayed measurement is not comparable to a direct-launch one.
EXECUTION_DIMS = {
    "cuda_graph": ("none", "on"),
    "eager": ("none", "off"),
    "compile": ("inductor", "off"),
    "compile_cudagraph": ("inductor", "on"),
}
DEFAULT_GRADE_ORDER = ["S", "A", "B", "C", "F"]
DEFAULT_ACCEPT = "B"


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"missing required environment variable: {name}")
    return value


def _finite(value) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _grade_order(policy_path: Optional[Path]) -> List[str]:
    if policy_path and policy_path.is_file():
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        order = (data.get("grades") or {}).get("order")
        if isinstance(order, list) and order:
            return order
    return DEFAULT_GRADE_ORDER


def _grade_score(grade: Optional[str], order: List[str]) -> Optional[float]:
    if grade is None or grade not in order:
        return None
    # Best grade gets the highest score; fatal/unknown lowest.
    return float(len(order) - 1 - order.index(grade))


def _accept_grade(policy_path: Optional[Path]) -> str:
    if policy_path and policy_path.is_file():
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        accept = (data.get("grades") or {}).get("accept_grade")
        if isinstance(accept, str) and accept:
            return accept
    return DEFAULT_ACCEPT


def _scope_dir(scope: str) -> str:
    return "forward_backward" if scope == "forward_backward" else "forward"


def _load_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _worst_pass_fraction(accuracy: dict, grade: str) -> Optional[float]:
    """Worst pass-fraction at the accept grade across forward and gradient outputs."""
    sides = [accuracy.get("outputs", [])]
    grad = accuracy.get("gradient_evaluation")
    if isinstance(grad, dict):
        sides.append(grad.get("outputs", []))
    values = []
    for side in sides:
        for out in side or []:
            pf = out.get("pass_fractions") or {}
            if grade in pf:
                values.append(float(pf[grade]))
    return min(values) if values else None


def _agreement(dist, grade, repeat):
    """Share of repeats landing on the reported grade; None when not repeated."""
    if not isinstance(dist, dict) or not repeat or repeat <= 1 or grade is None:
        return None
    return _finite(dist.get(grade, 0) / repeat)


def _case_from_json(accuracy: Optional[dict], perf: Optional[dict],
                    order: List[str], accept: str) -> Optional[dict]:
    """Build one Contract 2.0 case from a per-op accuracy+perf JSON pair.

    Layout-independent: the tool emits the same per-op JSON fields in single-op
    and batch modes, so this parser is shared by both discovery paths.
    """
    if not accuracy or accuracy.get("status") != "success":
        return None
    op = accuracy.get("op") or accuracy.get("operator")
    dtype = DTYPE_NORMALIZE.get(accuracy.get("dtype"), accuracy.get("dtype"))
    framework = accuracy.get("framework", "pytorch")
    scope = "forward_backward" if accuracy.get("with_backward") else "forward"
    if not op or dtype not in ("fp32", "fp16", "bf16"):
        return None
    if not perf or perf.get("status") != "success":
        return None
    mode = perf.get("execution_mode")
    if mode not in ("eager", "cuda_graph") or perf.get("timing_method") != "npu_event":
        return None
    if not str(accuracy.get("device", "")).startswith("npu") or not str(perf.get("device", "")).startswith("npu"):
        return None
    if perf.get("requested_execution_mode", mode) != mode:
        return None
    if mode == "cuda_graph" and (
            perf.get("requested_execution_mode") != mode
            or not accuracy.get("case_id") or accuracy.get("case_id") != perf.get("case_id")
            or (accuracy.get("timing") or {}).get("execution_mode") != mode
            or (perf.get("graph_check") or {}).get("status") != "passed"
            or not perf.get("fixed_graph_case_id") or not perf.get("graph_repeats")
            or perf.get("graph_fallback") != "error"):
        return None
    pm = perf.get("metrics", {})
    kernel = _finite(pm.get("kernel_time_us"))
    if kernel is None or kernel <= 0:
        return None
    am = accuracy.get("metrics", {})
    grade = accuracy.get("accuracy_grade")
    metrics = {"kernel_time_us": kernel}
    iters = perf.get("iterations")
    if isinstance(iters, (int, float)) and iters > 0:
        metrics["iterations"] = float(iters)
    for key in ("mean_time_us", "p95_time_us", "wall_time_us", "peak_memory_mib", "cv_pct"):
        val = _finite(pm.get(key))
        if val is not None:
            metrics[key] = val
    for key in ("max_atol", "mean_atol", "max_rtol", "mean_rtol", "cosine_similarity"):
        val = _finite(am.get(key))
        if val is not None:
            metrics[key] = val
    pfb = _worst_pass_fraction(accuracy, accept)
    if pfb is not None:
        metrics["pass_fraction_b"] = pfb
    gs = _grade_score(grade, order)
    if gs is not None:
        metrics["grade_score"] = gs
    repeat = accuracy.get("accuracy_repeat")
    if repeat and repeat > 1:
        metrics["accuracy_repeat"] = float(repeat)
        grad_all = accuracy.get("gradient_evaluation") or {}
        for key, dist, g in (
            ("grade_agreement", accuracy.get("grade_distribution"), grade),
            ("forward_grade_agreement", accuracy.get("forward_grade_distribution"),
             accuracy.get("forward_grade")),
            ("gradient_grade_agreement", accuracy.get("gradient_grade_distribution"),
             grad_all.get("accuracy_grade")),
        ):
            val = _agreement(dist, g, repeat)
            if val is not None:
                metrics[key] = val
    grad = accuracy.get("gradient_evaluation") or {}
    metadata = {
        "accuracy_grade": grade,
        "forward_grade": accuracy.get("forward_grade"),
        "gradient_grade": grad.get("accuracy_grade"),
        "policy_version": accuracy.get("policy_version"),
        "accept_grade": accept,
        "timing_scope": perf.get("timing_scope"),
        "execution_mode": perf.get("execution_mode"),
        "timing_method": perf.get("timing_method"),
        "warmup": perf.get("warmup"),
        "graph_fallback": perf.get("graph_fallback"),
        "requested_execution_mode": perf.get("requested_execution_mode"),
        "fallback_reason": perf.get("fallback_reason"),
        "case_id": accuracy.get("case_id"),
        "accuracy_repeat": accuracy.get("accuracy_repeat"),
        "grade_distribution": accuracy.get("grade_distribution"),
        "forward_grade_distribution": accuracy.get("forward_grade_distribution"),
        "gradient_grade_distribution": accuracy.get("gradient_grade_distribution"),
        "grade_stable": accuracy.get("grade_stable"),
        "undetermined": accuracy.get("undetermined"),
        "undetermined_reason": accuracy.get("undetermined_reason"),
    }
    if mode == "cuda_graph":
        metadata.update(graph_backend="npu", graph_repeats=perf["graph_repeats"],
                        fixed_graph_case_id=perf["fixed_graph_case_id"])
    compile_dim, graph_dim = EXECUTION_DIMS.get(mode, ("none", "off"))
    return {
        "dimensions": {"op": op, "dtype": dtype, "scope": scope, "framework": framework,
                       "compile": compile_dim, "graph": graph_dim},
        "metrics": metrics,
        "metadata": metadata,
    }


def _collect_single(input_dir: Path, order: List[str], accept: str):
    """Single-operator flat layout: <input>/accuracy/<Op>.json + perf/<Op>.json."""
    cases = []
    sources = set()
    acc_root = input_dir / "accuracy"
    perf_root = input_dir / "perf"
    if not acc_root.is_dir():
        return cases, sources
    for acc_path in sorted(acc_root.glob("*.json")):
        case = _case_from_json(_load_json(acc_path), _load_json(perf_root / acc_path.name),
                               order, accept)
        if case:
            cases.append(case)
            sources.add(acc_path.name)
    return cases, sorted(sources)


def _collect_batch(input_dir: Path, order: List[str], accept: str):
    """Batch nested layout (single- or multi-NPU), auto-spanning npu_N / runs levels.

    accuracy: <...>/accuracy/npu/<dtype>/<Op>.json
    perf:     <...>/perf/npu/<dtype>/<exec-mode>/<Op>.json  (current tool adds an
              execution-mode layer; legacy runs without it are also handled).
    Each op lives in exactly one npu_N shard; dedupe by (op,dtype,scope,framework)
    keeps the last in sorted order for same-dtype reruns.
    """
    by_key = {}
    sources = set()
    for acc_path in sorted(input_dir.glob("**/accuracy/npu/*/*.json")):
        perf_base = Path(str(acc_path.parent).replace("/accuracy/", "/perf/"))
        perf_candidates = sorted(perf_base.glob(f"*/{acc_path.name}"))
        if not perf_candidates and (perf_base / acc_path.name).is_file():
            perf_candidates = [perf_base / acc_path.name]
        perf = _load_json(perf_candidates[-1]) if perf_candidates else None
        case = _case_from_json(_load_json(acc_path), perf, order, accept)
        if case:
            d = case["dimensions"]
            by_key[(d["op"], d["dtype"], d["scope"], d["framework"],
                    d["compile"], d["graph"])] = case
            sources.add(acc_path.name)
    return list(by_key.values()), sorted(sources)


def _collect(input_dir: Path, order: List[str], accept: str):
    """Auto-detect layout: flat accuracy/ dir -> single-op; otherwise batch nested."""
    if (input_dir / "accuracy").is_dir():
        return _collect_single(input_dir, order, accept)
    return _collect_batch(input_dir, order, accept)


def _percentile(values: List[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(0, math.ceil(len(ordered) * pct) - 1)
    return ordered[idx]


def build_result(input_dir: Path, duration_seconds: float, policy_path: Optional[Path]) -> dict:
    order = _grade_order(policy_path)
    accept = _accept_grade(policy_path)
    cases, sources = _collect(input_dir, order, accept)
    if not cases:
        raise ValueError(f"no successful ai4s cases found under {input_dir}")
    kernels = [c["metrics"]["kernel_time_us"] for c in cases]
    accept_score = _grade_score(accept, order)
    passed = sum(
        1 for c in cases
        if accept_score is not None and c["metrics"].get("grade_score", -1) >= accept_score
    )
    total = len(cases)
    metrics = {
        "ai4s_total_cases": float(total),
        "ai4s_success_cases": float(total),
        "ai4s_failed_cases": 0.0,
        "ai4s_kernel_avg_us": statistics.mean(kernels),
        "ai4s_kernel_p50_us": statistics.median(kernels),
        "ai4s_kernel_p95_us": _percentile(kernels, 0.95),
        "ai4s_kernel_min_us": min(kernels),
        "ai4s_kernel_max_us": max(kernels),
        "ai4s_accuracy_pass_rate": passed / total,
        "ai4s_grade_stable_rate": (
            sum(1 for c in cases if c["metadata"].get("grade_stable") is True) / total
        ),
    }
    return {
        "schema_version": "2.0",
        "task_id": _required_env("AIBENCH_TASK_ID"),
        "status": "success",
        "benchmark": {
            "spec_id": _required_env("AIBENCH_BENCHMARK_SPEC_ID"),
            "spec_version": _required_env("AIBENCH_BENCHMARK_SPEC_VERSION"),
            "case_schema_version": _required_env("AIBENCH_BENCHMARK_CASE_SCHEMA_VERSION"),
            "spec_sha256": _required_env("AIBENCH_BENCHMARK_SPEC_SHA256"),
        },
        "metrics": metrics,
        "cases": cases,
        "metadata": {
            "workload_fingerprint": _required_env("AIBENCH_WORKLOAD_FINGERPRINT"),
            "measurement_count": total,
            "duration_seconds": duration_seconds,
            "source": "ai4s_operator accuracy/perf JSON: " + ", ".join(sources[:8]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("/workspace/results/ai4s"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/results/result.json"))
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--duration-seconds", type=float, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.duration_seconds) or args.duration_seconds <= 0:
        parser.error("--duration-seconds must be a positive finite number")
    result = build_result(args.input_dir, args.duration_seconds, args.policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    temporary.write_text(encoded, encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    os.replace(temporary, args.output)
    print(f"result.json: {encoded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
