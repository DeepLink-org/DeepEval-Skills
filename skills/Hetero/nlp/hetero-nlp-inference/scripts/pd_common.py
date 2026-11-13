#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PD 异构混推（MetaX Prefill + Ascend Decode）公共配置与 SSH 工具。

所有参数均可通过环境变量覆盖；默认值即 R16/R17 已实机验证通过的组合：
  MetaX C500  10.201.6.5   容器 vllm-pd-metax   vllm-metax 0.20.0   Prefill :8100
  Ascend 910B 10.201.20.24 容器 vllm-pd-ascend  vllm-ascend v0.23.0  Decode :8200
  Proxy 运行在 MetaX 容器 :8300，KV 控制通道 :29880（RDMA 数据面走 DLSlime）

本模块在控制节点（可同时 SSH 两台目标机的机器，如 jinglu_root）上运行，
不在 benchmark 容器内执行。
"""
import json
import os
import time
import urllib.request

import paramiko


def _env(key, default):
    v = os.environ.get(key)
    return v if v not in (None, "") else default


# ── 权威源码（connector + proxy）与产物目录 ────────────────────────────
SOURCE_DIR = _env("PD_SOURCE_DIR",
                  "/mnt/shared-storage-user/ailab-sys/jinglu/tmp/"
                  "vllm_dlslime_pd/vllm_dlslime_pd")
ARTIFACT_ROOT = _env("PD_ARTIFACT_ROOT",
                     "/mnt/shared-storage-user/ailab-sys/jinglu/tmp/"
                     "Heterogeneous-PD/Heterogeneous-PD/artifacts/pd_skill_runs")
RESULTS_DIR = _env("PD_RESULTS_DIR", "")   # 留空则用 ARTIFACT_ROOT/<run_id>/results
LOGS_DIR = _env("PD_LOGS_DIR", "")         # 留空则用 ARTIFACT_ROOT/<run_id>/logs


def run_dirs(run_id=None):
    """返回本次运行的 (root, results, logs) 目录，并创建。"""
    rid = run_id or time.strftime("%Y%m%d-%H%M%S")
    root = os.path.join(ARTIFACT_ROOT, rid)
    results = RESULTS_DIR or os.path.join(root, "results")
    logs = LOGS_DIR or os.path.join(root, "logs")
    for d in (results, logs):
        os.makedirs(d, exist_ok=True)
    return root, results, logs


# ── 双机连接与容器（默认 = 已验证拓扑）─────────────────────────────────
MUX = {
    "hostname": _env("PD_MUX_HOST", "10.201.6.2"),
    "port": int(_env("PD_MUX_PORT", "22")),
    "username": _env("PD_MUX_USER", "ailab"),
    "password": _env("PD_MUX_PASSWORD", "ailab@888"),
}
ASC = {
    "hostname": _env("PD_ASC_HOST", "10.201.21.35"),
    "port": int(_env("PD_ASC_PORT", "22")),
    "username": _env("PD_ASC_USER", "root"),
    "password": _env("PD_ASC_PASSWORD", "ailab@2026"),
}
MUX_CONT = _env("PD_MUX_CONTAINER", "vllm-pd-metax")
ASC_CONT = _env("PD_ASC_CONTAINER", "vllm-pd-ascend")

# 容器内路径 / 解释器 / DLSlime 库（两端容器把宿主 hetero-pd 目录挂为 /work）
DIR = _env("PD_DIR", "/work/vllm-dlslime-pd")             # 容器内项目路径
MODEL = _env("PD_MODEL", "/work/DeepSeek-V2-Lite-Chat")    # 容器内模型路径
MUX_LIB = _env("PD_MUX_LIB", "/work/dlslime-pd/build-cpu/lib")  # MetaX 必须 pure-CPU DLSlime
ASC_LIB = _env("PD_ASC_LIB", "/work/dlslime-pd/build-ascend/lib")
MUX_PY = _env("PD_MUX_PY", "/opt/conda/bin/python3")
ASC_PY = _env("PD_ASC_PY", "/usr/local/python3.12.13/bin/python3")

# 端口：MetaX 引擎固定 P_PORT，Ascend 引擎固定 D_PORT（swap 对照时角色互换但端口不变）
P_PORT = int(_env("PD_P_PORT", "8100"))
D_PORT = int(_env("PD_D_PORT", "8200"))
X_PORT = int(_env("PD_X_PORT", "8300"))      # proxy（MetaX 容器）
KV_PORT = int(_env("PD_KV_PORT", "29880"))   # KV 控制通道监听端口
MUX_IP = MUX["hostname"]
ASC_IP = ASC["hostname"]

# 加速卡选择（已验证：MetaX 用 2 号卡，Ascend 用 5 号 NPU）
MUX_GPU = _env("PD_MUX_GPU", "0")
ASC_NPU = _env("PD_ASC_NPU", "0")
# RDMA 网卡（已验证：MetaX mlx5_bond_0，Ascend mlx5_0）
MUX_NIC = _env("PD_MUX_NIC", "mlx5_bond_0")
ASC_NIC = _env("PD_ASC_NIC", "mlx5_0")

READY_TIMEOUT = int(_env("PD_READY_TIMEOUT", "540"))   # 引擎加载等待秒数

# ── KV 传输配置（R16 端到端验证过的参数，勿随意改动）──────────────────
COMMON_EXTRA = {
    "port": KV_PORT,
    "gid_index": 3,            # M3 硬经验：跨子网必须用 IPv4-mapped RoCEv2 GID
    "max_blocks": 32,
    "block_size": 128,
    "page_size_bytes": 147456,  # Gate2 实测：DeepSeek-V2-Lite 每层每 block 字节数
    "timeout": 1800.0,
    "transport": _env("PD_TRANSPORT", "tcp"),
}


def kv_config(role, nic, listen, peer, is_ascend):
    """生成 vllm --kv-transfer-config JSON（与 pd_e2e.py 已验证实现一致）。"""
    extra = dict(COMMON_EXTRA)
    extra.update({"nic": nic, "listen": listen, "peer_host": peer,
                  "is_ascend": is_ascend, "npu": 0})
    return json.dumps({
        "kv_connector": "DLSlimeConnector",
        "kv_connector_module_path": "vllm_dlslime_connector",
        "kv_role": role,
        "kv_connector_extra_config": extra,
    }, ensure_ascii=False)


# ── paramiko 封装 ──────────────────────────────────────────────────────
def connect(host):
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(**host, timeout=20, banner_timeout=30, auth_timeout=30,
                look_for_keys=False, allow_agent=False)
    return cli


def dexec(cli, cont, script, timeout=600):
    """把 bash 脚本 base64 后送进容器执行，避免多层引号嵌套。"""
    import base64
    s = base64.b64encode(script.encode()).decode()
    _i, o, e = cli.exec_command(
        f"docker exec {cont} bash -lc "
        f"\"echo {s} | base64 -d > /tmp/_pd_skill.sh && bash /tmp/_pd_skill.sh\"",
        timeout=timeout)
    return (o.read().decode("utf-8", "replace"),
            e.read().decode("utf-8", "replace"))


def sh(cli, cmd, timeout=600):
    _i, o, e = cli.exec_command(cmd, timeout=timeout)
    return (o.read().decode("utf-8", "replace").strip(),
            e.read().decode("utf-8", "replace").strip())


def health(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except Exception:
        return 0
