#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hetero-nlp-inference skill 离线自测（不接触双机）。

在控制节点运行:
  python tests/test_pd_skill.py

覆盖：
  1. pd_common 环境变量覆盖与默认值
  2. kv_config 生成的 JSON 结构（R16 验证参数）
  3. engine 启动脚本包含全部必.flags
  4. benchmark spec / serving profile 能被 AIBenchAgent 加载器解析
  5. pd_calc 从合成 bench 产物生成合法 result.json
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
SKILL_DIR = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def test_common():
    print("[1] pd_common 默认值与环境变量覆盖")
    import pd_common as C
    check("mux 默认主机", C.MUX["hostname"] == "10.201.6.5")
    check("asc 默认主机", C.ASC["hostname"] == "10.201.20.24")
    check("metax 用 build-cpu", C.MUX_LIB.endswith("build-cpu/lib"))
    kv = json.loads(C.kv_config("kv_producer", "mlx5_bond_0", True, "", False))
    check("kv_connector 类名", kv["kv_connector"] == "DLSlimeConnector")
    check("module_path", kv["kv_connector_module_path"] == "vllm_dlslime_connector")
    check("role", kv["kv_role"] == "kv_producer")
    extra = kv["kv_connector_extra_config"]
    check("gid_index=3", extra["gid_index"] == 3)
    check("page_size_bytes", extra["page_size_bytes"] == 147456)
    check("listen=true(producer)", extra["listen"] is True)

    os.environ["PD_MUX_HOST"] = "1.2.3.4"
    os.environ["PD_P_PORT"] = "9100"
    C2 = importlib.reload(C)
    check("env 覆盖 host", C2.MUX["hostname"] == "1.2.3.4")
    check("env 覆盖 port", C2.P_PORT == 9100)
    del os.environ["PD_MUX_HOST"], os.environ["PD_P_PORT"]
    importlib.reload(C)


def test_serve_script():
    print("[2] engine 启动脚本包含已验证 flags")
    import pd_common as C
    sys.path.insert(0, SCRIPTS)
    import pd_serve
    s = pd_serve.engine_start_script(C.MUX_LIB, C.MUX_PY, "{}",
                                     C.P_PORT, "", "/tmp/x.log")
    for flag in ("--enforce-eager", "--disable-hybrid-kv-cache-manager",
                 "--block-size 128", "--max-model-len 4096",
                 "--gpu-memory-utilization 0.55", "--trust-remote-code",
                 "SLIME_GID_INDEX=3", "SLIME_LIB_DIR",
                 "vllm.entrypoints.openai.api_server",
                 "--served-model-name dsv2lite"):
        check(f"含 {flag}", flag in s)
    s2 = pd_serve.CLEANUP
    check("清理用大小写不敏感 pkill", "pkill -9 -i -f 'vllm'" in s2)
    check("清理扫 EngineCore", "VLLM::EngineCore" in s2)


def test_specs():
    print("[3] spec / profile 加载")
    try:
        repo = os.path.abspath(os.environ.get(
            "AIBENCHAGENT_ROOT",
            "/mnt/shared-storage-user/ailab-sys/jinglu/deepeval/AIBenchAgent"))
        sys.path.insert(0, repo)
        from agent.benchmark_spec import load_benchmark_spec
        from agent.inference_spec import load_serving_profile
        spec = load_benchmark_spec(
            os.path.join(SKILL_DIR, "benchmark_specs", "pd_serving.yaml"))
        check("spec_id", spec.identity.spec_id == "inference.pd_serving")
        names = {m.name for m in spec.case_metrics}
        check("case 指标含 ttft_ms", "ttft_ms" in names)
        check("case 指标含 output_tok_per_s", "output_tok_per_s" in names)
        dim_names = {d.name for d in spec.dimensions}
        check("维度含 mode", "mode" in dim_names)
        profile = load_serving_profile(
            os.path.join(SKILL_DIR, "serving_profiles", "pd_dsv2lite.yaml"))
        check("profile kind", profile.get("kind") == "inference_service")
        check("profile 有双机 resources",
              set(profile.get("resources", {})) >= {"prefill", "decode"})
    except ImportError as exc:
        print(f"  skip （AIBenchAgent 不可导入: {exc}）")


def test_calc():
    print("[4] pd_calc 合成产物")
    bench = {
        "prompt_tokens": 512, "max_tokens": 64,
        "rows": [
            {"mode": "pd", "concurrency": 1, "n_ok": 3, "n_fail": 0,
             "ttft_ms": 1211.1, "tpot_ms": 77.25, "e2e_ms": 3528.4,
             "tok_per_s": 8.8, "wall_s": 10.6, "sample": " Paris"},
            {"mode": "metax", "concurrency": 1, "n_ok": 3, "n_fail": 0,
             "ttft_ms": 79.0, "tpot_ms": 47.19, "e2e_ms": 3051.7,
             "tok_per_s": 21.0, "wall_s": 9.2, "sample": " Paris"},
            {"mode": "ascend", "concurrency": 1, "n_ok": 3, "n_fail": 0,
             "ttft_ms": 262.0, "tpot_ms": 100.33, "e2e_ms": 1566.3,
             "tok_per_s": 8.9, "wall_s": 5.3, "sample": " Paris"},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        bp = os.path.join(td, "pd_bench.json")
        with open(bp, "w", encoding="utf-8") as fh:
            json.dump(bench, fh)
        env = dict(os.environ, WORKLOAD_FINGERPRINT="test-fp")
        r = subprocess.run(
            [sys.executable, os.path.join(SCRIPTS, "pd_calc.py"),
             "--bench", bp], capture_output=True, text=True, env=env)
        check("calc 退出码 0", r.returncode == 0, r.stderr[:200])
        out = os.path.join(td, "result.json")
        check("result.json 生成", os.path.exists(out))
        data = json.load(open(out, encoding="utf-8"))
        check("schema 1.2", data["schema_version"] == "1.2")
        check("status success", data["status"] == "success")
        check("fingerprint", data["metadata"]["workload_fingerprint"] == "test-fp")
        m = data["metrics"]
        check("pd_ttft_ms", m.get("pd_ttft_ms") == 1211.1)
        check("TTFT 开销 = 1211.1-79", m.get("pd_ttft_over_best_baseline_ms") == 1132.1)
        check("measurement_count=9", data["metadata"]["measurement_count"] == 9)


def main():
    for t in (test_common, test_serve_script, test_specs, test_calc):
        try:
            t()
        except Exception as exc:
            global FAIL
            FAIL += 1
            print(f"  EXC  {t.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
