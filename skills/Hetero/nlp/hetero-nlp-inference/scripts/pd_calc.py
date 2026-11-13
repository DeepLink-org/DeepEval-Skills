#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 pd_bench.py 的产物换算成 AIBenchAgent result.json（schema 1.2）。

指标命名与 benchmark_specs/pd_serving.yaml 的声明一致：
  pd_*   —— PD 混推路径（经 proxy，KV 跨机）
  metax_*/ascend_* —— 单机基线（可选，仅在 bench 覆盖该 mode 时输出）

用法:
  WORKLOAD_FINGERPRINT=<fp> python pd_calc.py --bench <pd_bench.json> \
      [--task-id Hetero_nlp_inference]
"""
import argparse
import json
import os
import sys

SCHEMA_VERSION = "1.2"


def fmt(name, value, unit="ms"):
    return f"{name}:{value}{unit}" if value is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="pd_bench.py 输出的 JSON")
    ap.add_argument("--task-id", default="Hetero_nlp_inference")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    fingerprint = os.environ.get("WORKLOAD_FINGERPRINT", "ad-hoc-pd-run")

    with open(args.bench, encoding="utf-8") as fh:
        bench = json.load(fh)

    # 取并发=1 的行作为主 case（与 spec 声明的单请求口径一致）；
    # 更高并发档保留在 bench 产物里，供人工分析。
    def pick(mode, conc):
        for r in bench.get("rows", []):
            if r.get("mode") == mode and r.get("concurrency") == conc:
                return r
        return None

    pd_row = pick("pd", 1)
    if pd_row is None or not pd_row.get("n_ok"):
        print("bench 产物中没有成功的 pd/并发1 结果，无法生成 success result.json",
              file=sys.stderr)
        result = {
            "schema_version": SCHEMA_VERSION,
            "task_id": args.task_id,
            "status": "failed",
            "metrics": {},
            "metadata": {
                "workload_fingerprint": fingerprint,
                "measurement_count": 0,
                "duration_seconds": 0.0,
                "source": args.bench,
            },
        }
    else:
        metrics = {
            "pd_ttft_ms": pd_row["ttft_ms"],
            "pd_tpot_ms": pd_row["tpot_ms"],
            "pd_e2e_ms": pd_row["e2e_ms"],
            "pd_output_tok_per_s": pd_row["tok_per_s"],
            "pd_ok_requests": pd_row["n_ok"],
            "pd_failed_requests": pd_row["n_fail"],
        }
        # 单机基线（若 bench 一并测了）
        for base in ("metax", "ascend"):
            row = pick(base, 1)
            if row and row.get("n_ok"):
                metrics[f"{base}_ttft_ms"] = row["ttft_ms"]
                metrics[f"{base}_tpot_ms"] = row["tpot_ms"]
                metrics[f"{base}_e2e_ms"] = row["e2e_ms"]
                metrics[f"{base}_output_tok_per_s"] = row["tok_per_s"]
        # PD 相对最优基线的 TTFT 开销（解读关键指标）
        bases = [metrics.get(f"{b}_ttft_ms") for b in ("metax", "ascend")]
        bases = [b for b in bases if b is not None]
        if bases:
            metrics["pd_ttft_over_best_baseline_ms"] = round(
                metrics["pd_ttft_ms"] - min(bases), 1)

        ok_rows = [r for r in bench.get("rows", []) if r.get("n_ok")]
        measurement_count = sum(r["n_ok"] for r in ok_rows)
        duration_seconds = round(sum(r["wall_s"] for r in ok_rows), 3)
        result = {
            "schema_version": SCHEMA_VERSION,
            "task_id": args.task_id,
            "status": "success",
            "metrics": metrics,
            "metadata": {
                "workload_fingerprint": fingerprint,
                "measurement_count": measurement_count,
                "duration_seconds": duration_seconds,
                "source": args.bench,
                "prompt_tokens": bench.get("prompt_tokens"),
                "max_tokens": bench.get("max_tokens"),
            },
        }

    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.bench)), "result.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, out_path)
    print("result.json:", json.dumps(result, ensure_ascii=False,
                                     separators=(",", ":")))
    print(f"已写入: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
