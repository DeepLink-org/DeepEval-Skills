#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PD 混推部署编排：起两端 vLLM 引擎（MetaX Prefill / Ascend Decode）+ Proxy，
支持单请求冒烟、状态查看、停止。

复刻自已实机验证的 tools/pd_e2e.py（R16/R17，三路输出逐字一致），
仅把主机/端口/路径参数化到环境变量（见 pd_common.py）。

用法（在控制节点执行）:
  python pd_serve.py --start            # 清理旧实例并起两端引擎 + proxy
  python pd_serve.py --start --swap     # 对照实验：角色互换（Ascend=Prefill）
  python pd_serve.py --request          # 经 proxy 发一条 PD 请求
  python pd_serve.py --status           # 查看两端引擎与 proxy 日志摘要
  python pd_serve.py --proxy-only       # 只重启 proxy
  python pd_serve.py --stop             # 停止两端引擎与 proxy
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pd_common as C   # noqa: E402

# vLLM 会把 EngineCore 子进程改名为 "VLLM::EngineCore"（大写），
# pkill -f vllm 匹配不到它；残留进程会一直占显存（每失败一次多占 ~38GB）。
# 必须用 -i 且额外扫 EngineCore。（不要用 mx-smi --kill-all-process，会波及其他用户。）
CLEANUP = """#!/bin/bash
pkill -9 -i -f 'vllm' 2>/dev/null
pkill -9 -f 'VLLM::EngineCore' 2>/dev/null
for p in $(pgrep -f 'EngineCore'); do kill -9 $p 2>/dev/null; done
pkill -9 -f 'api_server' 2>/dev/null
pkill -9 -f 'proxy_pd' 2>/dev/null
sleep 5
echo cleaned
"""


def engine_start_script(lib, py, kv, port, extra_env, log):
    # 参数组合与 R16 验证通过的一致；改动前先读 references/verified_flow.md
    return f"""#!/bin/bash
export SLIME_LIB_DIR={lib}
export LD_LIBRARY_PATH={lib}:$LD_LIBRARY_PATH
export PYTHONPATH={lib}:{C.DIR}:$PYTHONPATH
export SLIME_GID_INDEX=3
export DLSLIME_KV_DEBUG=1
export VLLM_LOGGING_LEVEL=INFO
{extra_env}
# Ascend 容器需 source CANN(必须在 PYTHONPATH export 之后, 否则 acl 不在路径)
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
nohup {py} -m vllm.entrypoints.openai.api_server \\
  --model {C.MODEL} --served-model-name dsv2lite --port {port} \\
  --tensor-parallel-size 1 --max-model-len 4096 --block-size 128 \\
  --enforce-eager --disable-hybrid-kv-cache-manager --trust-remote-code \\
  --gpu-memory-utilization 0.55 \\
  --max-num-batched-tokens 8192 --long-prefill-token-threshold 4096 \\
  --kv-transfer-config '{kv}' \\
  > {log} 2>&1 &
echo "STARTED pid=$!"
"""


def proxy_script(prefill_host, decode_host):
    return (f"#!/bin/bash\npkill -f proxy_pd 2>/dev/null; sleep 1\ncd {C.DIR}\n"
            f"nohup {C.MUX_PY} proxy_pd.py "
            f"--prefill-url http://{prefill_host} "
            f"--decode-url http://{decode_host} "
            f"--port {C.X_PORT} > /tmp/pd_proxy.log 2>&1 &\nsleep 6\n"
            f"cat /tmp/pd_proxy.log\n")


def wait_ready(cm, ca, log):
    print("\n等待两端就绪（容器内无 curl，从控制节点探测）…", flush=True)
    targets = [("MUX", f"http://{C.MUX_IP}:{C.P_PORT}/health"),
               ("ASC", f"http://{C.ASC_IP}:{C.D_PORT}/health")]
    deadline = time.time() + C.READY_TIMEOUT
    i = 0
    while time.time() < deadline:
        time.sleep(10)
        i += 1
        st = [f"{t}={C.health(u)}" for t, u in targets]
        print(f"  [{i * 10}s] " + "  ".join(st), flush=True)
        if all(s.endswith("200") for s in st):
            print("两端 /health 均 200 OK", flush=True)
            return True
    print(f"超时（{C.READY_TIMEOUT}s）未就绪，查看 --status 日志", flush=True)
    return False


def do_status(cm, ca):
    print("\n=== 状态 ===", flush=True)
    for tag, cli, cont, lg in (
            ("MUX/PREFILL", cm, C.MUX_CONT, "/tmp/pd_prefill.log"),
            ("ASC/DECODE", ca, C.ASC_CONT, "/tmp/pd_decode.log"),
            ("PROXY", cm, C.MUX_CONT, "/tmp/pd_proxy.log")):
        out, _ = C.dexec(cli, cont, (
            f"#!/bin/bash\necho '--- {lg} ---'\n"
            f"grep -a -E 'DLSLIME-KV|KVDEBUG|ERROR|Traceback|ValueError' "
            f"{lg} 2>/dev/null | tail -10\n"
            f"echo '(tail)'\ntail -3 {lg} 2>/dev/null\n"), 120)
        print(f"----- {tag} -----")
        print(out.strip() or "(empty)")


def do_request(prompt, max_tokens):
    print("\n=== 通过 Proxy 发一条 PD 请求 ===", flush=True)
    url = f"http://{C.MUX_IP}:{C.X_PORT}/v1/completions"
    payload = {"model": "dsv2lite", "prompt": prompt,
               "max_tokens": max_tokens, "temperature": 0}
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=900) as resp:
            body = json.loads(resp.read().decode() or "{}")
        dt = time.perf_counter() - t0
        ch = (body.get("choices") or [{}])[0]
        print(f"HTTP 200  端到端 {dt:.3f}s")
        print("生成文本:", repr((ch.get("text") or "")[:300]))
        print("usage:", body.get("usage"))
        return 0
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:600]}")
    except Exception as exc:
        print(f"请求失败: {type(exc).__name__}: {exc}")
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--swap", action="store_true",
                    help="对照实验：Ascend=producer(Prefill), MetaX=consumer(Decode)")
    ap.add_argument("--proxy-only", action="store_true")
    ap.add_argument("--request", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-tokens", type=int, default=16)
    args = ap.parse_args()
    if not any([args.start, args.status, args.request, args.stop,
                args.proxy_only]):
        args.start = args.status = args.request = True

    # MetaX 引擎固定听 P_PORT；Ascend 引擎固定听 D_PORT。
    if args.swap:
        kv_mux = C.kv_config("kv_consumer", C.MUX_NIC, False, C.ASC_IP, False)
        kv_asc = C.kv_config("kv_producer", C.ASC_NIC, True, "", True)
        prefill_host = f"{C.ASC_IP}:{C.D_PORT}"
        decode_host = f"127.0.0.1:{C.P_PORT}"
    else:
        kv_mux = C.kv_config("kv_producer", C.MUX_NIC, True, "", False)
        kv_asc = C.kv_config("kv_consumer", C.ASC_NIC, False, C.MUX_IP, True)
        prefill_host = f"127.0.0.1:{C.P_PORT}"
        decode_host = f"{C.ASC_IP}:{C.D_PORT}"

    ca, cm = C.connect(C.ASC), C.connect(C.MUX)
    rc = 0
    try:
        if args.stop:
            for cli, cont in ((ca, C.ASC_CONT), (cm, C.MUX_CONT)):
                out, _ = C.dexec(cli, cont, CLEANUP, 300)
                print(f"--- {cont} ---\n{out.strip()}")
            print("已停止")
            return 0

        if args.proxy_only:
            out, _ = C.dexec(cm, C.MUX_CONT,
                             proxy_script(prefill_host, decode_host), 200)
            print(out.strip())
            return 0

        if args.start:
            print("=== 清理旧实例 ===", flush=True)
            for cli, cont in ((cm, C.MUX_CONT), (ca, C.ASC_CONT)):
                out, _ = C.dexec(cli, cont, CLEANUP, 300)
                print(f"  {cont}: "
                      f"{out.strip().splitlines()[-1] if out.strip() else '?'}")
            time.sleep(20)

            print(f"=== 启动 MetaX 引擎 (port {C.P_PORT}) ===", flush=True)
            out, err = C.dexec(cm, C.MUX_CONT, engine_start_script(
                C.MUX_LIB, C.MUX_PY, kv_mux, C.P_PORT,
                f"export CUDA_VISIBLE_DEVICES={C.MUX_GPU}\n",
                "/tmp/pd_prefill.log"), 300)
            print(out.strip() or "(empty)")
            if err.strip():
                print(f"[stderr] {err.strip()[:300]}")

            print(f"=== 启动 Ascend 引擎 (port {C.D_PORT}) ===", flush=True)
            asc_extra = f"export ASCEND_RT_VISIBLE_DEVICES={C.ASC_NPU}\n"
            out, err = C.dexec(ca, C.ASC_CONT, engine_start_script(
                C.ASC_LIB, C.ASC_PY, kv_asc, C.D_PORT,
                asc_extra, "/tmp/pd_decode.log"), 300)
            print(out.strip() or "(empty)")
            if err.strip():
                print(f"[stderr] {err.strip()[:300]}")

            if not wait_ready(cm, ca, None):
                rc = 1
            out, _ = C.dexec(cm, C.MUX_CONT,
                             proxy_script(prefill_host, decode_host), 200)
            print("\n=== Proxy ===")
            print(out.strip())

        if args.request:
            rc = do_request(args.prompt, args.max_tokens) or rc

        if args.status:
            do_status(cm, ca)
    finally:
        ca.close()
        cm.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
