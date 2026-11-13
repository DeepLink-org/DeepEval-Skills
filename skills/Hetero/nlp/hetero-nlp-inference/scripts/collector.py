#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hetero-nlp-inference 的确定性 collector（AIBenchAgent Result Contract 的 metric_source）。

接口（由 Generator 生成的 eval 脚本调用）:
  python3 collector.py --spec <benchmark_spec.yaml> --output <collector_output.json>

行为（确定性、无 LLM）: 执行完整 PD 闭环 sync→serve→bench→stop，把 pd_bench 产物
换算成 BenchmarkSpec(inference.pd_serving) 声明的 cases + summary_metrics：
  cases:           每个 mode(pd/metax/ascend) 一行
  summary_metrics: pd_* 主指标 + 单机基线 TTFT + PD 相对最优基线开销

引擎拉起依赖双机空闲；若 benchmark 已有本 run 的 pd_bench.json（PD_REUSE_BENCH=1），
直接复用不再起引擎。
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

PROMPT_TOKENS = int(os.environ.get("PD_PROMPT_TOKENS", "128"))
MAX_TOKENS = int(os.environ.get("PD_MAX_TOKENS", "64"))
CONCURRENCY = 1  # v1 connector 单请求同步，固定 1
MODES = os.environ.get("PD_BENCH_MODES", "pd,metax,ascend").split(",")


def run(cmd, env=None):
    print(f"[collector] $ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=HERE, env=env)
    if r.returncode != 0:
        raise SystemExit(f"[collector] 步骤失败({r.returncode}): {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="/workspace/benchmark_spec.yaml")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    results_dir = os.environ.get("PD_RESULTS_DIR", "/workspace/results")
    os.makedirs(results_dir, exist_ok=True)
    bench_json = os.path.join(results_dir, "pd_bench.json")

    if not (os.environ.get("PD_REUSE_BENCH") == "1" and os.path.exists(bench_json)):
        run("python3 pd_sync.py")
        run("python3 pd_serve.py --start")
        try:
            run("python3 pd_serve.py --request --max-tokens 16")
            run("python3 pd_bench.py --mode {} --prompt-len {} --max-tokens {} "
                "--concurrency 1".format(",".join(MODES), PROMPT_TOKENS, MAX_TOKENS))
        finally:
            run("python3 pd_serve.py --stop")

    with open(bench_json, encoding="utf-8") as fh:
        bench = json.load(fh)

    rows = {(r["mode"], r["concurrency"]): r for r in bench.get("rows", [])}
    cases = []
    summary = {}
    for mode in MODES:
        r = rows.get((mode, CONCURRENCY))
        if not r or not r.get("n_ok"):
            continue
        cases.append({
            "dimensions": {
                "mode": mode,
                "prompt_tokens": bench.get("prompt_tokens", PROMPT_TOKENS),
                "max_tokens": bench.get("max_tokens", MAX_TOKENS),
                "concurrency": CONCURRENCY,
            },
            "metrics": {
                "ttft_ms": r["ttft_ms"],
                "tpot_ms": r["tpot_ms"],
                "e2e_ms": r["e2e_ms"],
                "output_tok_per_s": r["tok_per_s"],
                "ok_requests": r["n_ok"],
                "failed_requests": r["n_fail"],
            },
        })
        if mode == "pd":
            summary.update({
                "pd_ttft_ms": r["ttft_ms"],
                "pd_tpot_ms": r["tpot_ms"],
                "pd_e2e_ms": r["e2e_ms"],
                "pd_output_tok_per_s": r["tok_per_s"],
                "pd_ok_requests": r["n_ok"],
                "pd_failed_requests": r["n_fail"],
            })
        else:
            summary[f"{mode}_ttft_ms"] = r["ttft_ms"]

    bases = [v for k, v in summary.items()
             if k in ("metax_ttft_ms", "ascend_ttft_ms") and v is not None]
    if "pd_ttft_ms" in summary and bases:
        summary["pd_ttft_over_best_baseline_ms"] = round(
            summary["pd_ttft_ms"] - min(bases), 1)

    if "pd_ttft_ms" not in summary:
        raise SystemExit("[collector] pd 路径无有效结果，无法产出 summary_metrics")

    out = {
        "cases": cases,
        "summary_metrics": summary,
        "metadata": {
            "source": "scripts/collector.py (pd_sync→pd_serve→pd_bench→pd_serve --stop)",
            "spec": args.spec,
            "bench_artifact": bench_json,
        },
    }
    tmp = args.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, args.output)
    print(f"[collector] OK -> {args.output} "
          f"(cases={len(cases)}, pd_ttft_ms={summary.get('pd_ttft_ms')})")


if __name__ == "__main__":
    sys.exit(main())
