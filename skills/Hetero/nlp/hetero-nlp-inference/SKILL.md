---
name: hetero-nlp-inference
description: >
  异构 PD 混推（Prefill/Decode 分离）部署与推理评测技能：MetaX C500 做 Prefill、
  Ascend 910B 做 Decode，KV cache 经 DLSlime RDMA 跨机传输，proxy 提供统一
  OpenAI 兼容入口。用于指导 executor 完成双机容器引导、代码同步、两端 vLLM
  引擎与 proxy 拉起、健康检查、冒烟请求与 TTFT/TPOT/吞吐评测的完整流程。
compatibility: "MetaX C500 (Prefill) + Ascend 910B (Decode)，需控制节点可 SSH 双机"
metadata:
  version: "1.1.0"
  category: inference
  scenario: nlp
  tags: [benchmark, inference, pd-disagg, heterogeneous, dlslime, rdma]
  execution_mode: control_node
  benchmark_specs:
    pd_serving: benchmark_specs/pd_serving.yaml
  serving_profile: serving_profiles/pd_dsv2lite.yaml
---

# hetero-nlp-inference：PD 异构混推部署 + 推理评测

## 概述

把"已在 c500 与 910b 上实机验证通过"的 PD 混推链路固化为可重复执行的技能：

- **Prefill 端**：MetaX C500，容器 `vllm-pd-metax`，`vllm-metax 0.20.0`，
  `kv_role=kv_producer`，引擎端口 8100
- **Decode 端**：Ascend 910B，容器 `vllm-pd-ascend`，`vllm-ascend v0.23.0`，
  `kv_role=kv_consumer`，引擎端口 8200（容器须 `--privileged`）
- **KV 传输**：DLSlime RDMA（MetaX 侧用 **pure-CPU 版** DLSlime），
  控制通道 29880，`SLIME_GID_INDEX=3`
- **统一入口**：`proxy_pd.py` 跑在 MetaX 容器，端口 8300，OpenAI completions 兼容
- **模型**：DeepSeek-V2-Lite-Chat（两端容器内 `/work/DeepSeek-V2-Lite-Chat`，
  served-name `dsv2lite`）

触发条件：

- 用户要求"部署/拉起 PD 混推（异构混推/PD 分离）推理服务"
- 用户要求评测 PD 混推的 TTFT / TPOT / 吞吐，或与 MetaX / Ascend 单机基线对比
- 用户要求对 PD 链路做冒烟验证（发请求出词）

**执行位置（重要）**：本 skill 的脚本在**控制节点**上运行（可同时 SSH 两台目标机、
装有 `python3 + paramiko` 的机器，如 jinglu_root），由脚本经 paramiko 驱动双机容器。
脚本不在 benchmark 容器内执行，也不假设容器里有 curl。

## 硬件要求

| 角色 | 机器 | 加速卡 | 说明 |
|---|---|---|---|
| Prefill | MetaX C500（默认 10.201.6.5） | 1 张（默认 2 号卡） | 需 `/dev/mxcd`、`/dev/dri`、`/dev/infiniband` |
| Decode | Ascend 910B（默认 10.201.20.24） | 1 张（默认 5 号 NPU） | 需 davinci 设备 + `--privileged`（否则看不到 NPU） |
| 网络 | 双机间 RDMA RoCEv2 可达 | — | MetaX `mlx5_bond_0` ↔ Ascend `mlx5_0`，GID index 3 |

## 依赖要求

- 控制节点：python3 + paramiko；能 SSH 到双机（账号密码见环境变量）
- 双机宿主：docker；`<hostdir>` 已就位（MetaX `/data/hetero-pd`、Ascend
  `/mnt/data01/hetero-pd`，均挂载为容器内 `/work`），`/work` 下需有
  `dlslime-pd/`（DLSlime 源码）与 `DeepSeek-V2-Lite-Chat/`（模型权重）
- 权威源码（connector + proxy）：默认取
  `/mnt/shared-storage-user/ailab-sys/jinglu/tmp/vllm_dlslime_pd/vllm_dlslime_pd`
  （用 `PD_SOURCE_DIR` 覆盖）

## 环境变量

所有变量都有已验证默认值；仅当机器/路径变化时才需要覆盖。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `PD_MUX_HOST/PORT/USER/PASSWORD` | 10.201.6.5:22 ailab/**** | MetaX SSH |
| `PD_ASC_HOST/PORT/USER/PASSWORD` | 10.201.20.24:22 root/**** | Ascend SSH |
| `PD_MUX_CONTAINER` / `PD_ASC_CONTAINER` | vllm-pd-metax / vllm-pd-ascend | 容器名 |
| `PD_MUX_LIB` / `PD_ASC_LIB` | /work/dlslime-pd/build-cpu/lib / build-ascend/lib | DLSlime 库 |
| `PD_MUX_PY` / `PD_ASC_PY` | /opt/conda/bin/python3 / /usr/local/python3.12.13/bin/python3 | 容器内解释器 |
| `PD_MUX_GPU` / `PD_ASC_NPU` | 2 / 5 | 加速卡选择 |
| `PD_P_PORT` / `PD_D_PORT` / `PD_X_PORT` | 8100 / 8200 / 8300 | Prefill / Decode / Proxy 端口 |
| `PD_KV_PORT` | 29880 | KV 控制通道 |
| `PD_MODEL` | /work/DeepSeek-V2-Lite-Chat | 容器内模型路径 |
| `PD_SOURCE_DIR` | …/tmp/vllm_dlslime_pd/vllm_dlslime_pd | 权威源码目录 |
| `PD_RESULTS_DIR` / `PD_LOGS_DIR` | Heterogeneous-PD/artifacts/pd_skill_runs/<ts>/… | 评测产物目录 |
| `PD_READY_TIMEOUT` | 540 | 引擎就绪等待秒数 |

## 执行环境与容器（Executor 必读）

本 skill 为 **control_node 执行模式**（frontmatter `execution_mode: control_node`）：
编排脚本必须**在执行宿主直接运行**（要驱动本机 docker 与跨机 SSH），框架会跳过
benchmark 容器创建，skill 资产被预置到宿主 `/workspace/scripts/`
（框架自动把 /workspace/ 路径映射到该目录）。生成的评测脚本应 `cd` 到脚本目录
并直接调用 `pd_*.py`，宿主需 python3 + paramiko（MetaX 宿主已就绪）。

环境已**预置**：

- 本机 `vllm-pd-metax` 容器已存在。完整镜像 tag：
  `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.20.0-maca.ai3.7.0.107-torch2.8-py312-ubuntu22.04-amd64`
  （host 网络、`/data/hetero-pd:/work` 挂载、含 DLSlime build-cpu 与模型；本机**没有**
  `vllm-metax:0.20.0` 之类缩写 tag，不要尝试从 docker.io 拉取）
- 远端 Ascend 机器预置 `vllm-pd-ascend` 容器
  （`quay.nju.edu.cn/ascend/vllm-ascend:v0.23.0`，--privileged）

**容器创建步骤的正确做法**：环境已预置，生成命令只需确保容器在运行：

```
docker start vllm-pd-metax
```

**严禁 `docker rm` / `docker run` 重建容器**——完整重建参数由 `scripts/pd_bootstrap.py`
统一管理，含设备映射 `--device=/dev/dri --device=/dev/mxcd --device=/dev/infiniband
--ulimit memlock=-1 --group-add video --security-opt seccomp=unconfined`（MetaX 侧）与
`--privileged`（Ascend 侧），手工重建极易出错且会丢失现场。

评测全流程由 `scripts/pd_*.py` 驱动（脚本自行经 SSH + docker exec 编排双机，
**不需要在容器里跑任何东西**），Executor 按"执行流程"一节逐步生成命令即可。

## 评测脚本生成规范（Generator 必读，硬约定）

本 skill 的 **确定性 collector 是 `scripts/collector.py`**（Result Contract 的
metric_source，内部执行完整闭环 sync→serve→冒烟→bench→stop，产出规范声明的
cases 与 summary_metrics）。生成的 eval 脚本调用它，不要自行实现部署/校验/采集：

```bash
python3 collector.py --spec "${AIBENCH_BENCHMARK_SPEC:-/workspace/benchmark_spec.yaml}" --output /workspace/results/collector_output.json
```

其他硬约定：

- 不要发明其他 collector/采集机制；`scripts/` 下只有 `pd_*.py` 与 `collector.py`。
- BenchmarkSpec 校验由框架完成（`AIBENCH_BENCHMARK_SPEC*` 环境变量），脚本不需要比对 spec 文件。
- `WORKLOAD_FINGERPRINT` 透传框架注入的同名环境变量；产物唯一 `result.json`（schema 2.0）。
- 脚本在执行宿主直接运行，`/workspace` 在宿主真实存在（可写），按普通路径使用即可。
- 退出码 0=成功；失败打印原因退出 1。评测并发档固定 1（v1 connector 限制）。

**模板（照此生成）**：

```bash
#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
RESULTS_DIR=/workspace/results
SPEC_PATH="${AIBENCH_BENCHMARK_SPEC:-/workspace/benchmark_spec.yaml}"
mkdir -p "$RESULTS_DIR"
python3 collector.py --spec "$SPEC_PATH" --output "$RESULTS_DIR/collector_output.json"
python3 - "$RESULTS_DIR" <<'PY'
import json, os, sys
rd = sys.argv[1]
data = json.load(open(os.path.join(rd, "collector_output.json")))
result = {
    "schema_version": "2.0",
    "task_id": os.environ.get("AIBENCH_TASK_ID", "Hetero_nlp_inference"),
    "status": "success",
    "benchmark": {
        "spec_id": os.environ["AIBENCH_BENCHMARK_SPEC_ID"],
        "spec_version": os.environ["AIBENCH_BENCHMARK_SPEC_VERSION"],
        "case_schema_version": os.environ["AIBENCH_BENCHMARK_CASE_SCHEMA_VERSION"],
        "spec_sha256": os.environ["AIBENCH_BENCHMARK_SPEC_SHA256"],
    },
    "metrics": data["summary_metrics"],
    "cases": data["cases"],
    "metadata": {
        "workload_fingerprint": os.environ["AIBENCH_WORKLOAD_FINGERPRINT"],
        "measurement_count": len(data["cases"]),
        "duration_seconds": max(1, len(data["cases"])),
        "source": "collector.py",
    },
}
json.dump(result, open(os.path.join(rd, "result.json"), "w"),
          ensure_ascii=False, indent=2)
print("result.json:", json.dumps(result, ensure_ascii=False,
                                 separators=(",", ":")))
PY
test -f "$RESULTS_DIR/result.json" && echo PD_EVAL_DONE
```

（collector 默认 prompt 128 token：v1 connector 在 prompt 跨多 block 时输出退化是
已知限制，128 token 以内的指标才是有效基线，见"常见问题"。）

## 执行流程

标准顺序：**bootstrap（仅首次/重建）→ sync → serve → request → bench → calc**。
每步在控制节点 skill 的 `scripts/` 目录下执行。

### 步骤 0：容器引导（仅当容器缺失或需要重建）

```bash
python pd_bootstrap.py both            # 或 muxi / huawei 单独引导
python pd_bootstrap.py huawei --recreate   # 重建时必须（--privileged 由脚本保证）
```

做四件事：建容器（MetaX 映射 mxcd/dri/infiniband；Ascend `--privileged`）、
Gate 0 栈验证（vLLM 版本 / NPU 可见性 / KVConnector 注册表）、容器内编译
DLSlime（MetaX 固定 `build-cpu` 纯 CPU 版）、模型存在性检查。

### 步骤 1：同步权威源码到两端容器

```bash
python pd_sync.py [--with-tests]
```

推 `vllm_dlslime_connector/` + `proxy_pd.py`（base64 直写 + 逐文件 md5 校验）。
**不要用 docker cp**——它在 Ascend 容器上曾静默失效（R14 教训）。

### 步骤 2：拉起两端引擎 + proxy

```bash
python pd_serve.py --start          # 清旧实例 → 起两端 vLLM → 等 /health 200 → 起 proxy
python pd_serve.py --status         # 查看引擎/connector/proxy 日志摘要
```

启动参数与 R16/R17 实测通过的组合一致（`--enforce-eager
--disable-hybrid-kv-cache-manager --max-model-len 4096 --block-size 128
--gpu-memory-utilization 0.55` 等）；改动前先读 `references/verified_flow.md`。

### 步骤 3：冒烟请求（可选但推荐）

```bash
python pd_serve.py --request --prompt "The capital of France is" --max-tokens 16
```

预期：HTTP 200，生成文本以 " Paris" 开头（与两端单机输出逐字一致）。

### 步骤 4：推理评测（TTFT / TPOT / 吞吐，三路径对比）

```bash
python pd_bench.py --mode pd,metax,ascend --prompt-len 512 --max-tokens 64 \
    --concurrency 1 --repeats 3
```

产物写入 `PD_RESULTS_DIR`/`pd_bench.json`。

### 步骤 5：生成 result.json（平台协议）

```bash
WORKLOAD_FINGERPRINT=<fp> python pd_calc.py --bench <pd_bench.json 路径>
```

输出 schema 1.2 `result.json`（`pd_*` 主指标 + 可选单机基线 + TTFT 开销）。

### 停止与清理

```bash
python pd_serve.py --stop
```

## 关键性能指标

| 类型 | 指标 | 说明 |
|---|---|---|
| 性能（必采） | `pd_ttft_ms` | PD 路径首 token 延迟（含 Prefill + KV 跨机 + Decode 首 token） |
| 性能（必采） | `pd_tpot_ms` | PD 路径逐 token 解码延迟 |
| 性能（必采） | `pd_output_tok_per_s` | PD 路径输出吞吐 |
| 性能（辅助） | `pd_e2e_ms` | 端到端延迟 |
| 对比（辅助） | `pd_ttft_over_best_baseline_ms` | PD 相对最优单机基线的 TTFT 开销 |
| 正确性 | 冒烟输出 | PD 输出与两端单机一致（temperature=0 逐字对比） |

参考基线（R16 实测，prompt~512 tok，max_tokens=64，并发 1）：
pd TTFT 1211ms / TPOT 77ms；metax 79/47；ascend 262/100。

## 示例

**示例 1：完整部署 + 评测（Executor 按此生成命令组）**
```
用户："在 c500 和 910b 上把 PD 混推服务拉起来并跑一轮评测"
命令组（顺序执行，均在执行宿主的 skill scripts 目录）：
  0. docker start vllm-pd-metax
  1. python3 pd_sync.py --with-tests
  2. python3 pd_serve.py --start          # 内含清理、双端引擎、proxy、就绪等待
  3. python3 pd_serve.py --request --max-tokens 16
  4. python3 pd_bench.py --mode pd,metax,ascend --prompt-len 512 --max-tokens 64
  5. WORKLOAD_FINGERPRINT=<run 指纹> python3 pd_calc.py --bench <上一步输出的 pd_bench.json 路径>
结果：pd_ttft_ms / pd_tpot_ms / pd_output_tok_per_s 等指标 + result.json
```

**示例 2：只做冒烟验证**
```
用户："验证一下 PD 链路还通不通"
执行：
  1. python pd_serve.py --status     # 若引擎已起，直接下一步
  2. python pd_serve.py --request --max-tokens 16
结果：HTTP 200 + 生成文本（应与单机一致）
```

## 常见问题

| 现象 | 原因 | 解决方案 |
|---|---|---|
| 显存/HBM 越占越多，引擎起不来 | vLLM EngineCore 子进程名是 `VLLM::EngineCore`（大写），`pkill -f vllm` 杀不掉 | `pd_serve.py --stop` 已内置 `pkill -9 -i -f vllm` + EngineCore 扫描；勿用 `mx-smi --kill-all-process`（波及他人） |
| MetaX 上 DLSlime 构建失败/ioctl 超时 | 用了 MACA 版 DLSlime（`USE_MACA=ON`） | 必须 pure-CPU 版：`build-cpu`，`USE_MACA/CUDA/ASCEND=OFF`（bootstrap 已固化） |
| RDMA 建链失败/完成事件不触发 | GID 用错或接收端未先 arm | 固定 `SLIME_GID_INDEX=3`（跨子网 IPv4-mapped RoCEv2）；引擎代码已处理 connect 重试 |
| Ascend 容器看不到 NPU | 容器没加 `--privileged` | 重建：`pd_bootstrap.py huawei --recreate` |
| Ascend 上 staging 注册 MR 报 EFAULT | torch `pin_memory=True` 返回 NPU 虚拟地址 | connector 已内置 DLSlime `pinned_alloc`；勿改回 torch pin |
| 同步"成功"但 Ascend 跑的是旧代码 | docker cp 静默失效 | 只用 `pd_sync.py`（base64 直写 + md5）；跑前 `--status` 看 connector 日志时间戳 |
| 请求卡死 / 调度器空转 | 旧实例残留占 KV 控制端口 | `pd_serve.py --stop` 后重新 `--start` |
| 并发 > 1 行为异常 | v1 connector 单请求同步实现（已知限制） | 评测并发档保持 1；并发压测属后续版本范围 |
| 双机 SSH 不通 | 10.201 网段隔离/机器下电 | 先 `ping`/`traceroute` 判层；网络恢复前无法实机操作 |
| Creator 报"包含危险选项 --device=/dev" | 试图 docker run 重建 PD 容器 | 不要重建；用 `docker start vllm-pd-metax`，重建只走 `pd_bootstrap.py` |
| docker 拉取 vllm-metax:0.20.0 失败 | 用了缩写镜像 tag | 用 SKILL.md 中的完整 tag；本机已有该镜像，无需拉取 |

更多细节（含四坑修复史、调试开关 `DLSLIME_KV_DEBUG` / `DLSLIME_SKIP_LOAD`
等）见 `references/verified_flow.md`；机器与凭据说明见 `references/hosts.md`。
