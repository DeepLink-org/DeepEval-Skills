---
name: hygon-science-ai4s
description: 海光 Hygon DCU 上 AI4S 融合算子精度与性能评测技能。把外部 ai4s_operator 工具的逐算子精度/性能 JSON 确定性转换为 Result Contract 2.0，用于指导 executor 完成容器启动、工具运行、结果采集的完整流程。默认 batch 引擎，按可见 GPU 数自动选单卡 batch 或多卡分片。
metadata:
  benchmark_specs:
    ai4s_fusion: benchmark_specs/ai4s_fusion.yaml
---

### 触发条件

当评测设备为海光 Hygon DCU，且用户说以下任意内容时启动：
- "跑一下 AI4S 融合算子评测"
- "AI4S 算子精度性能基线"
- "ai4s operator benchmark"
- "测一下融合算子"

---

## 1. 环境变量与目录映射

| 环境变量 | 映射目录 | 是否必需 | 说明 |
|---------|----------|----------|------|
| `AI4S_PROJECT_ROOT` | `/workspace/ai4s` | 是 | ai4s_operator 工具根目录，需外部提供，含 `pytorch/`（benchmark_batch.py / benchmark_operator.py 等）、`operators/`（算子源码）、`accuracy_policy.json` |
| `AI4S_RESULTS_DIR` | `/workspace/results` | 是 | 评测结果输出目录，存放工具逐算子 JSON 与最终 result.json |
| `AI4S_LOGS_DIR` | `/workspace/logs` | 是 | 日志输出目录 |
| `AI4S_GOLDEN_BASELINE` | `/workspace/accuracy_baseline` | 是 | CPU FP64 canonical golden 基准（`<dtype>/<scope>/<Op>/`）。必填：runner 只复用、预检对齐、绝不在被测机自生成（见 §3）；缺失/未对齐的算子跳过并记 missing_golden.json |
| `AI4S_OPERATORS` | —（容器 `-e`，非挂载） | 否 | 算子选择：`all`（默认，全量）或逗号分隔算子名（文件名去 `.py`，如 `AFNO3DLayer,GraphTransformerConv`）只跑子集 |
| `AI4S_EXECUTION_MODE` | —（容器 `-e`，非挂载） | 否 | 执行路径：`eager`（runner 默认）/ `cuda_graph` / `compile` / `compile_cudagraph`。每轮选择一种模式 |

**说明**：
- `AI4S_PROJECT_ROOT` 由外部提供，是 ai4s_operator 工具仓库的 `ai4s_operator/` 目录。
- 全部算子纯 torch+stdlib（基础镜像含 torch+numpy 即可）；GraphTransformerConv 已上游改写为纯 torch，不再需要 torch_geometric / 额外 pylibs。
- 工具、golden 和 HAL 挂载为只读，结果和日志目录可写。Agent 从 `config/skills/Hygon/science/ai4s.json` 读取海光宿主机路径。

**目录结构说明**：

`AI4S_PROJECT_ROOT` 映射到容器内 `/workspace/ai4s`，默认结构如下：
```
/workspace/ai4s/
├── pytorch/                    # 评测工具
│   ├── benchmark_batch.py      # 批量 supervisor（默认引擎），逐算子 spawn benchmark_operator.py
│   ├── run_multi_gpu_batch.sh  # 多卡 round-robin 分片（每 GPU 一个 batch 进程）
│   ├── benchmark_operator.py   # 单算子（smoke/golden/validate/performance）
│   ├── cuda_graph_runner.py    # CUDA Graph 捕获/重放（performance 默认）
│   ├── accuracy_grading.py     # S/A/B/C/F 分级判定
│   ├── discover_operators.py
│   └── summarize_results.py
├── operators/                  # 算子源码（308：303 PyTorch + 5 JAX），每算子一个 .py
├── accuracy_policy.json        # 分级阈值（per-dtype，S/A/B/C/F + fraction）
├── accuracy_policy_passfail.json
├── ACCURACY_POLICY.md
├── accuracy_baseline/          # canonical golden 索引（manifest.json + README；.pt 不入 git）
├── metadata/                   # 补充算子测例索引.csv
├── jax/                        # JAX 算子（不在本 skill 范围）
└── README.md
```

**注意**：
- 实际 canonical golden（含 `.pt`）经 `AI4S_GOLDEN_BASELINE` 单独挂载到 `/workspace/accuracy_baseline`，与工具仓内 `/workspace/ai4s/accuracy_baseline/`（仅索引）是不同路径。
- 算子契约：每个 `.py` 提供 `Model` + `get_init_inputs()` + `get_inputs()`；第一版只跑默认 profile。
- 容器内工作目录为 `/workspace/ai4s/pytorch`。

## 2. 镜像与启动命令

镜像为 `harbor.baai.ac.cn/flaggems/hygon-flaggems-test-bw1000-flagtree3.6-pujiang:202608181520`。

```bash
docker run -d --rm \
  --name hygon-ai4s-test \
  --network=bridge \
  --shm-size=16g \
  --device=/dev/kfd \
  --device=/dev/mkfd \
  --device=/dev/dri \
  --group-add video \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e AI4S_OPERATORS="$AI4S_OPERATORS" \
  -e AI4S_EXECUTION_MODE="$AI4S_EXECUTION_MODE" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$AI4S_PROJECT_ROOT:/workspace/ai4s:ro" \
  -v "$AI4S_RESULTS_DIR:/workspace/results:rw" \
  -v "$AI4S_LOGS_DIR:/workspace/logs:rw" \
  -v "$AI4S_GOLDEN_BASELINE:/workspace/accuracy_baseline:ro" \
  -w /workspace/ai4s/pytorch \
  --entrypoint /bin/bash \
  harbor.baai.ac.cn/flaggems/hygon-flaggems-test-bw1000-flagtree3.6-pujiang:202608181520 \
  -c 'exec tail -f /dev/null'
```

- `HIP_VISIBLE_DEVICES=0` 是手工运行的单卡值。JobAgent 运行评测时会注入实际分配的 DCU ID。PyTorch 在 HIP 上沿用 `torch.cuda` 与 `--device cuda`。
- Agent 使用容器内 HTTP 传输脚本和产物，所以模板使用 `bridge`。手工通过 Docker 挂载或 `docker cp` 传文件时可用 `--network=none`。
- 在评测进程中将 `/opt/hyhal/lib` 加到 `LD_LIBRARY_PATH` 前面，保留镜像原有库路径（见 §4）。启动验证时也先设置该变量，再运行 `python3 -c "import torch; print(torch.cuda.device_count())"`。
- 省略未配置的 `AI4S_OPERATORS` 或 `AI4S_EXECUTION_MODE` 的 `-e` 参数，以使用 runner 默认值。

## 3. 评测工作流

精度参考（golden）是预先在参考 CPU（H200 host x86）上一次性构建的对齐基准（输入/权重量化到被测 dtype → CPU FP64 计算 → 输出窄化回被测 dtype），存放于 `accuracy_baseline` 资源。评测时**只复用、绝不在被测机上自行生成**，保证所有芯片（含国产）对齐同一参考。

runner（`run_ai4s.py`）先清理输出目录保证新鲜度再跑工具，collector（`collect_cases.py`）采集为 Contract 2.0。**可执行脚本只在 §4 给出一份，本节只说明口径，不重复命令。**

**引擎与卡数自动选择**（`--engine batch` 默认）：runner 读 `CUDA_VISIBLE_DEVICES` 决定方式。海光按 §4 将调度器分配的多卡 ID 传给通用分片脚本，单卡沿用 `HIP_VISIBLE_DEVICES`。
- **单卡**（1 个可见 GPU）：`benchmark_batch.py` 先 `--mode validate` 再 `--mode performance`，精度通过 `--golden-dir <baseline>/<dtype>/<scope>` 复用 canonical golden。常规性能只测通过精度门槛的用例，`cuda_graph` 性能按工具附带的固定 K 表独立执行。
- **多卡**（>1 可见 GPU）：`run_multi_gpu_batch.sh` 按算子 round-robin 分片，每 GPU 一个 batch 进程（`SKIP_GOLDEN=1 GOLDEN_DIR=... SKIP_ACCURACY_GATE=1`）。当前工具版本的多卡分片在 `cuda_graph` 模式产出性能 JSON，其他模式仅启动精度阶段。
- `--engine single` 可切回 `benchmark_operator.py` 逐算子扁平布局，用于 eager 性能调试。

**只复用 golden**：精度阶段复用 canonical golden。外部多卡脚本设置 `SKIP_GOLDEN=1`，确保评测过程只读取已有基准。runner 先逐算子预检 canonical golden（`meta.json` 的 `reference_device=cpu`、`reference_dtype=float64`、`aligned=true`、`target_dtype` 一致、`status=success`、`case.pt`/`outputs.pt`/`gradients.pt` 齐全），缺失或未对齐时跳过精度并记入 `missing_golden.json`。`--golden-baseline` 必填。单卡固定 K Graph 性能可以独立执行，collector 仍要求精度和性能结果均成功。参考基准的构建是独立离线步骤（参考 CPU 上 `--mode golden --device cpu`），不属于本 skill。

**算子选择**：默认全量（除 JAX）。子集设容器环境变量 `AI4S_OPERATORS`（逗号分隔算子名，经 docker `-e` 注入）或 runner `--operators`（优先）。batch 引擎据此生成 `--operator-list`（单卡）或选择算子目录（多卡）。`all`/留空＝全量，未知名告警跳过。

**输出布局**（batch nested，collector 自动识别）：
- 单卡：`<out>/<scope>/accuracy/cuda/<dtype>/<Op>.json` + `<out>/<scope>/perf/cuda/<dtype>/<exec-mode>/<Op>.json`。
- 多卡：每卡多一层 `<out>/gpu_<card>/<scope>/...`。
- perf 比 accuracy 多一层 `<exec-mode>`（`eager`/`cuda_graph`/`compile`/`compile_cudagraph`），与 JSON 内 `execution_mode` 一致；无回退，故目录即实际路径。
- single 引擎为扁平 `<out>/accuracy/<Op>.json` + `<out>/perf/<Op>.json`。

**评测参数**：默认 FP32 前向及反向、B 级阈值、20 次预热、100 次性能迭代。`--accuracy-repeat` 默认与 `--iterations` 相同，精度结果记录 `grade_distribution`、`grade_stable` 和 `grade_agreement`。

**默认 eager，不做自动切换**：默认选 eager 是因为它覆盖面最广，且捕获/编译成功与否因芯片而异，统一 eager 才能让全部算子跨芯片同键可比——不是因为它精度更准。要测 graph 或 compile 路径，显式设 `AI4S_EXECUTION_MODE` 单独跑一轮，其结果由 `graph`/`compile` 维度隔离，不与 eager 混比。**执行失败即记为失败，不做任何静默回退**——否则会把一条路径的结果冒充成另一条。batch 退出码非 0 不代表失败（below-grade 也 exit 1），runner 按产物判定成功数，并写 `aibench_run_token.txt` 新鲜度标记。

## 4. 指标采集（Result Contract 2.0）

请严格使用下列脚本模板进行指标采集（确定性 runner + collector）：

```bash
#!/bin/bash
set -euo pipefail

export LD_LIBRARY_PATH="/opt/hyhal/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
case "${HIP_VISIBLE_DEVICES:-}" in
  *,*)
    # 上游分片脚本为每个 HIP worker 单独设置 CUDA_VISIBLE_DEVICES。
    export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"
    unset HIP_VISIBLE_DEVICES
    ;;
  ?*) unset CUDA_VISIBLE_DEVICES ;;
esac

BENCHMARK_STARTED_AT=$(date +%s)

# 跑工具：batch 引擎按可见 GPU 数自动选单卡 batch / 多卡分片，只复用 canonical golden（口径见 §3）
python3 /workspace/scripts/run_ai4s.py \
  --tool-root /workspace/ai4s \
  --dtype fp32 --with-backward --accept-grade B \
  --golden-baseline /workspace/accuracy_baseline \
  --output-dir /workspace/results/ai4s

BENCHMARK_FINISHED_AT=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_FINISHED_AT - BENCHMARK_STARTED_AT))
if [ "$BENCHMARK_DURATION" -le 0 ]; then BENCHMARK_DURATION=1; fi

# 采集：确定性 collector → Result Contract 2.0（自动识别 single 扁平 / batch nested 布局）
python3 /workspace/scripts/collect_cases.py \
  --input-dir /workspace/results/ai4s \
  --policy /workspace/ai4s/accuracy_policy.json \
  --output /workspace/results/result.json \
  --duration-seconds "$BENCHMARK_DURATION"
```

**可比性维度**：case 身份含 `framework`（实现路径 pytorch/triton/tilelang/native）、`compile`（framework 之上的额外编译层，none/inductor/inductor_autotune）、`graph`（CUDA Graph 重放计时 off/on）三个正交口径维度。`graph` 是 CUDA 层机制，四种 framework 都适用；`compile=none` 读作「framework 自身之外无额外编译层」，故 triton/tilelang/native 恒为 none（其编译已由 framework 表达）。collector 由 perf 的 `execution_mode` 映射：`cuda_graph→(none,on)`、`eager→(none,off)`；旧 JSON 无该字段时按 `timing_scope` 是否含 `.graph_replay` 回落。**graph 与 eager 因维度不同而是不同 case_key，不会被 leaderboard 当作同口径互比。**

**执行路径由环境决定，脚本不得覆盖**：`AI4S_EXECUTION_MODE` 由 skill 环境配置注入容器，生成的脚本**禁止** `export AI4S_EXECUTION_MODE=...` 或以任何方式改写它，也不得因某次运行失败就自行改口径重试。口径变更只能由配置发起；脚本若认为参数不合法，应如实失败退出，不得静默降级——否则会把一条执行路径的结果冒充成另一条。

必须直接调用该 collector；禁止临时生成的脚本自行解析工具 JSON、统计分位数、拼接 case_key 或自定义 result 字段，也不要另加 Contract 自检（collector 与后端已校验）。collector 自动识别布局：`<input>/accuracy/` 存在→single 扁平；否则 batch nested（递归 `**/accuracy/cuda/<dtype>/*.json`，perf 经 exec-mode 层 join，跨 gpu_N 分片按 `(op,dtype,scope,framework)` 去重）。case 维度/指标/summary、`AIBENCH_*` 身份注入、原子写（`.tmp`→`os.replace`）与单行 `result.json:` 输出全部由 collector 定死；schema 以 `benchmark_specs/ai4s_fusion.yaml` 为准，本文件不复述。**布局只影响 collector 的文件发现，Contract 2.0 输出与后端入库逐字段一致、不受影响。** 任一步失败由 `set -e` 立即退出，禁止调用 collector。
