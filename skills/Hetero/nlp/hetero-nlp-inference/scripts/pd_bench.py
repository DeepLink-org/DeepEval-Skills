#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PD 混推推理评测：三路径对比（流式测量，指标口径与已验证 pd_bench.py 一致）。

  * pd      —— 经 Proxy（MetaX Prefill + Ascend Decode，KV 走 DLSlime RDMA）
  * metax   —— MetaX 单机基线（直连 Prefill 引擎）
  * ascend  —— Ascend 单机基线（直连 Decode 引擎）

指标：
  * TTFT  首 token 延迟
  * TPOT  每输出 token 时间 = (总时长 - TTFT) / (输出 token 数 - 1)
  * tok/s 并发总吞吐；E2E 端到端延迟

用法（在控制节点执行；引擎需已由 pd_serve.py --start 拉起）:
  python pd_bench.py --mode pd,metax,ascend --prompt-len 512 \
      --max-tokens 64 --concurrency 1 --repeats 3
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pd_common as C   # noqa: E402


def endpoints():
    return {
        "pd": f"http://{C.MUX_IP}:{C.X_PORT}/v1/completions",
        "metax": f"http://{C.MUX_IP}:{C.P_PORT}/v1/completions",
        "ascend": f"http://{C.ASC_IP}:{C.D_PORT}/v1/completions",
    }


# 用重复短语构造指定 token 量级的 prompt（约 1 token ≈ 4 字符英文）
FILLER = ("The history of science is a long and winding road through human "
          "curiosity and error. ")


def make_prompt(target_tokens: int) -> str:
    base = "The capital of France is"
    if target_tokens <= 8:
        return base
    reps = max(1, (target_tokens * 4) // len(FILLER))
    return (FILLER * reps) + "\n\nQuestion: " + base


def one_request(url: str, prompt: str, max_tokens: int, timeout: float):
    """发一条流式请求，返回 (ttft, tpot, e2e, n_tokens, text_head)。"""
    payload = {"model": "dsv2lite", "prompt": prompt,
               "max_tokens": max_tokens, "temperature": 0, "stream": True}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    n = 0
    head = ""
    buf = b""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            while True:
                chunk = resp.read(1)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        continue
                    try:
                        obj = json.loads(body)
                    except Exception:
                        continue
                    ch = (obj.get("choices") or [{}])[0]
                    piece = ch.get("text") or ""
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n += 1
                    if len(head) < 80:
                        head += piece
    except urllib.error.HTTPError as exc:
        return None, None, None, 0, f"HTTP {exc.code}: {exc.read().decode()[:200]}"
    except Exception as exc:
        return None, None, None, 0, f"{type(exc).__name__}: {exc}"

    e2e = time.perf_counter() - t0
    if ttft is None or n == 0:
        return None, None, e2e, 0, head
    tpot = (e2e - ttft) / (n - 1) if n > 1 else float("nan")
    return ttft, tpot, e2e, n, head


def run_case(mode: str, url: str, prompt: str, max_tokens: int,
             concurrency: int, timeout: float):
    results = [None] * concurrency

    def worker(i):
        results[i] = one_request(url, prompt, max_tokens, timeout)

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0

    ok = [r for r in results if r[0] is not None]
    n_tok = sum(r[3] for r in ok)
    return {
        "mode": mode,
        "concurrency": concurrency,
        "n_ok": len(ok),
        "n_fail": concurrency - len(ok),
        "ttft_ms": round(statistics.fmean([r[0] for r in ok]) * 1000, 1) if ok else None,
        "tpot_ms": round(statistics.fmean([r[1] for r in ok]) * 1000, 2) if ok else None,
        "e2e_ms": round(statistics.fmean([r[2] for r in ok]) * 1000, 1) if ok else None,
        "tok_per_s": round(n_tok / wall, 1) if wall > 0 else None,
        "wall_s": round(wall, 3),
        "sample": (ok[0][4][:60] if ok else (results[0][4][:120] if results[0] else "")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pd,metax,ascend")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--concurrency", default="1",
                    help="逗号分隔多个并发档，如 1,4,8（v1 connector 仅保证 1 稳定）")
    ap.add_argument("--repeats", type=int, default=1,
                    help="每档重复次数，取 TTFT 最优一轮（与已验证口径一致）")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out", default=None, help="结果 JSON 路径（默认 results 目录）")
    args = ap.parse_args()

    root, results, logs = C.run_dirs()
    out_path = args.out or os.path.join(results, "pd_bench.json")

    prompt = make_prompt(args.prompt_len)
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    eps = endpoints()
    unknown = [m for m in modes if m not in eps]
    if unknown:
        print(f"未知 mode: {unknown}（可选: {sorted(eps)}）")
        return 2
    concs = [int(c) for c in args.concurrency.split(",")]

    print("=" * 92)
    print(f"PD benchmark  prompt~{args.prompt_len} tokens ({len(prompt)} chars)  "
          f"max_tokens={args.max_tokens}")
    print("=" * 92)
    hdr = (f"{'mode':8s} {'conc':>4s} {'TTFT(ms)':>9s} {'TPOT(ms)':>9s} "
           f"{'E2E(ms)':>9s} {'tok/s':>8s} {'ok':>3s}  sample")
    print(hdr)
    print("-" * 92)

    rows = []
    for mode in modes:
        url = eps[mode]
        for c in concs:
            best = None
            for _ in range(max(1, args.repeats)):
                r = run_case(mode, url, prompt, args.max_tokens, c, args.timeout)
                if best is None or (r["ttft_ms"] or 9e9) < (best["ttft_ms"] or 9e9):
                    best = r
            rows.append(best)
            print(f"{mode:8s} {c:>4d} "
                  f"{(best['ttft_ms'] if best['ttft_ms'] is not None else -1):>9.1f} "
                  f"{(best['tpot_ms'] if best['tpot_ms'] is not None else -1):>9.2f} "
                  f"{(best['e2e_ms'] if best['e2e_ms'] is not None else -1):>9.1f} "
                  f"{(best['tok_per_s'] or -1):>8.1f} "
                  f"{best['n_ok']:>3d}  {best['sample']!r}", flush=True)

    print("-" * 92)
    artifact = {
        "prompt_tokens": args.prompt_len,
        "max_tokens": args.max_tokens,
        "model": "dsv2lite",
        "endpoints": {m: eps[m] for m in modes},
        "rows": rows,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, ensure_ascii=False)
    print(f"已保存: {out_path}")
    print(f"下一步: python pd_calc.py --bench {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
