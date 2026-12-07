---
name: nvidia-science-ai4s-operator
description: NVIDIA GPU 上 AI4S 融合算子精度与性能评测技能。把外部 ai4s_operator 工具（core_v1 融合算子集）的逐算子精度/性能 JSON 确定性转换为 Result Contract 2.0，用于指导 executor 完成容器启动、工具运行、结果采集的完整流程。
metadata:
  benchmark_specs:
    ai4s_fusion: benchmark_specs/ai4s_fusion.yaml
---

### 触发条件

当用户说以下任意内容时启动：
- "跑一下 AI4S 融合算子评测"
- "AI4S 算子精度性能基线"
- "ai4s operator benchmark"
- "测一下融合算子"

---

## 1. 环境变量与目录映射

| 环境变量 | 映射目录 | 是否必需 | 说明 |
|---------|----------|----------|------|
| `AI4S_PROJECT_ROOT` | `/workspace/ai4s` | 是 | ai4s_operator 工具根目录，需外部提供，含 `pytorch/`（benchmark_batch.py 等）、`operators/`（算子源码）、`accuracy_policy.json` |
| `AI4S_RESULTS_DIR` | `/workspace/results` | 是 | 评测结果输出目录，存放工具逐算子 JSON 与最终 result.json |
| `AI4S_LOGS_DIR` | `/workspace/logs` | 是 | 日志输出目录 |
| `AI4S_PYLIBS` | `/workspace/pylibs` | 否 | 额外 Python 依赖，加入 PYTHONPATH。实测仅 GraphTransformerConv 硬依赖 torch_geometric，其余算子纯 torch+stdlib；缺失则仅该算子 import 失败跳过，不影响其余。跑全量建议提供 |
| `AI4S_GOLDEN_BASELINE` | `/workspace/accuracy_baseline` | 是 | CPU FP64 canonical golden 基准（`<dtype>/<scope>/<Op>/`）。必填：runner 只复用、预检对齐、绝不在被测机自生成（见 §3 阶段 1）；缺失/未对齐的算子跳过并记 missing_golden.json |
| `AI4S_OPERATORS` | —（容器 `-e`，非挂载） | 否 | 算子选择：`all`（默认，全量）或逗号分隔算子名（文件名去 `.py`，如 `AFNO3DLayer,GraphTransformerConv`）只跑子集 |

**说明**：
- `AI4S_PROJECT_ROOT` 由外部提供，是 ai4s_operator 工具仓库的 `ai4s_operator/` 目录。
- `AI4S_PYLIBS` 提供 torch_geometric（基础镜像只含 torch+numpy）。实测仅 GraphTransformerConv 硬依赖；MHGGINGraphEmbedding / DipoleMomentPreReduce / ScalarPlusWeightedCoulomb / SumAggregation 虽注释提及 torch_geometric 但已改写为纯 torch，不依赖。fft 的 cupy 是 lazy 可选 backend，torch 评测路径不用。
- 所有挂载使用 `:rw`，工具会写回结果与 golden。

**目录结构说明**：

`AI4S_PROJECT_ROOT` 映射到容器内 `/workspace/ai4s`，默认结构如下：
```
/workspace/ai4s/
├── pytorch/                    # 评测工具
│   ├── benchmark_operator.py   # 单算子 runner（smoke/golden/validate/performance），本 skill 用
│   ├── cuda_graph_runner.py    # CUDA Graph 捕获/重放（performance 默认）
│   ├── accuracy_grading.py     # S/A/B/C/F 分级判定
│   ├── benchmark_batch.py      # 批量/多卡分片（本 skill 不用）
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
- 容器内工作目录为 `/workspace`。

## 2. 镜像与启动命令

镜像：`swr.cn-north-1.myhuaweicloud.com/deeplink/nvidia-nlp-operator:latest`（含 torch/CUDA/nvcc）。

**基础启动命令**：

```bash
docker run -dit \
  --name nvidia-ai4s-test \
  --gpus all \
  --shm-size=16G \
  --ipc=host \
  -e LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/nvidia/lib \
  -e PATH=/usr/local/cuda/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin \
  -e PYTHONPATH=/workspace/pylibs \
  -e AI4S_OPERATORS=$AI4S_OPERATORS \
  -w /workspace \
  -v $AI4S_PROJECT_ROOT:/workspace/ai4s:rw \
  -v $AI4S_RESULTS_DIR:/workspace/results:rw \
  -v $AI4S_LOGS_DIR:/workspace/logs:rw \
  -v $AI4S_PYLIBS:/workspace/pylibs:rw \
  -v $AI4S_GOLDEN_BASELINE:/workspace/accuracy_baseline:rw \
  swr.cn-north-1.myhuaweicloud.com/deeplink/nvidia-nlp-operator:latest \
  tail -f /dev/null
```

**注意**：
- 若已存在同名容器，先执行 `docker rm -f nvidia-ai4s-test`。
- `LD_LIBRARY_PATH`/`PATH` 前置真实驱动库与工具路径：镜像 `/usr/local/nvidia` 下可能含 0 字节 stub（nvidia-smi/libcuda），须让 `/lib/x86_64-linux-gnu`、`/usr/bin`、`/usr/local/cuda/bin`、`/opt/conda/bin` 优先，否则容器内 nvidia-smi/torch/nvcc 不可用。
- `PYTHONPATH=/workspace/pylibs` 引入 torch_geometric 等依赖。
- 启动后验证：`nvidia-smi -L`、`python -c "import torch; print(torch.cuda.is_available())"`、`python -c "import torch_geometric"`。

## 3. 评测工作流

精度参考（golden）是预先在参考 CPU（H200 host x86）上一次性构建的对齐基准（输入/权重量化到被测 dtype → CPU FP64 计算 → 输出窄化回被测 dtype），存放于 `accuracy_baseline` 资源。评测时**只复用、绝不在被测机上自行生成**，保证所有芯片（含国产）对齐同一参考。runner 逐算子产出精度 JSON（validate，设备输出 vs 该参考）与性能 JSON（performance）。

**第一步：运行工具**（确定性 runner，先清理输出目录保证新鲜度）：

```bash
python3 /workspace/scripts/run_ai4s.py \
  --tool-root /workspace/ai4s \
  --dtype fp32 \
  --with-backward \
  --accept-grade B \
  --golden-baseline /workspace/accuracy_baseline \
  --output-dir /workspace/results/ai4s
```

**算子选择**：runner 默认跑 `operators/` 全量（除 JAX）。要只跑子集，设容器环境变量 `AI4S_OPERATORS`（逗号分隔算子名，如 `AFNO3DLayer,GraphTransformerConv`）——由 skill 环境配置提供、经 docker `-e` 注入；runner 据此过滤。也可直接给 runner 传 `--operators "名1,名2"`（优先于环境变量）。`all` 或留空＝全量。未知算子名告警跳过。选择只影响跑哪些算子，Contract 身份/采集口径不变。

runner 用 `benchmark_operator.py` 单算子模式（**不使用 benchmark_batch.py / 多卡分片**），分两阶段执行：
- **阶段 1（解析 canonical golden，只复用不生成）**：逐算子在 `--golden-baseline/<dtype>/<scope>/<Op>/` 预检对齐基准——校验 `meta.json` 的 `reference_device=cpu`、`reference_dtype=float64`、`aligned=true`、`target_dtype` 与被测 dtype 一致、`status=success`，且 `case.pt`/`outputs.pt`（backward 另需 `gradients.pt`）齐全。命中则复用；缺失或未对齐则**跳过并记入 `missing_golden.json`，绝不在被测机自跑 CPU golden**（防止国产芯片自建未对齐参考）。`--golden-baseline` 为必填；若所选算子无一命中则报错退出。
- **阶段 2（GPU）**：对命中 canonical golden 的算子跑 `--mode validate --device cuda`（精度，设备输出 vs 同一参考）与 `--mode performance --device cuda`（性能），写入 `accuracy/<Op>.json` 与 `perf/<Op>.json`。

参考基准的构建是独立的离线步骤（在参考 CPU 上用工具 `--mode golden --device cpu` 跑一次，产物入 `accuracy_baseline` 资源），不属于本评测 skill。runner 写 `aibench_run_token.txt` 新鲜度标记。dtype/scope 由算子 JSON 的 `dtype`/`with_backward` 字段携带。第三步由 collector 采集（见下）。

**性能默认 CUDA Graph**：performance 阶段以 `--execution-mode cuda_graph --graph-fallback eager` 运行——把算子前向（含 backward，若 scope=forward_backward）捕获为 CUDA Graph 后重放计时，消除逐 kernel launch 开销，`timing_scope` 记为 `.graph_replay`。动态 shape / 不可捕获算子自动回退 eager（`execution_mode=eager`），不报错。精度（validate）与计时模式无关，eager/graph 精度结果一致。perf JSON 的 `execution_mode`/`timing_scope` 由 collector 写入 case metadata，供口径追溯。

**第二步：采集结果**——强制使用确定性 collector，禁止自行解析 JSON 拼装 result。完整脚本模板（timing 外壳 + runner + collector）见 §4 指标采集。

## 4. 指标采集（Result Contract 2.0）

请严格使用下列脚本模板进行指标采集（确定性 runner + collector）：

```bash
#!/bin/bash
set -euo pipefail
BENCHMARK_STARTED_AT=$(date +%s)

# 第一步：单算子 runner（复用 canonical golden → GPU validate + CUDA Graph perf）。
# 算子选择经 AI4S_OPERATORS 环境变量（见 §3），不改本模板结构。
python3 /workspace/scripts/run_ai4s.py \
  --tool-root /workspace/ai4s \
  --dtype fp32 --with-backward --accept-grade B \
  --golden-baseline /workspace/accuracy_baseline \
  --output-dir /workspace/results/ai4s

BENCHMARK_FINISHED_AT=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_FINISHED_AT - BENCHMARK_STARTED_AT))
if [ "$BENCHMARK_DURATION" -le 0 ]; then BENCHMARK_DURATION=1; fi

# 第二步：确定性 collector → Result Contract 2.0
python3 /workspace/scripts/collect_cases.py \
  --input-dir /workspace/results/ai4s \
  --policy /workspace/ai4s/accuracy_policy.json \
  --output /workspace/results/result.json \
  --duration-seconds "$BENCHMARK_DURATION"
```

必须直接调用该 collector；禁止临时生成的脚本自行解析工具 JSON、统计分位数、拼接 case_key 或自定义 result 字段，也不要另加 Contract 自检（collector 与后端已校验）。case 维度/指标/summary、`AIBENCH_*` 身份注入、原子写（`.tmp`→`os.replace`）与单行 `result.json:` 输出全部由 collector 定死；schema 以 `benchmark_specs/ai4s_fusion.yaml` 为准，本文件不复述。任一步失败由 `set -e` 立即退出，禁止调用 collector。

## 5. 故障排查

- `nvidia-smi`/torch/nvcc 不可用：检查 `LD_LIBRARY_PATH`/`PATH` 是否前置真实路径（见 §2）。
- `torch_geometric` 缺失：检查 `AI4S_PYLIBS` 挂载与 `PYTHONPATH`。
- 路径不存在：确认 `AI4S_PROJECT_ROOT` 含 `pytorch/benchmark_operator.py` 与 `operators/`。
- collector 报 no cases：确认 runner 产出单算子扁平布局 `accuracy/<Op>.json` + `perf/<Op>.json` 且两者 status=success。
- 性能 graph 捕获失败：动态 shape 算子会回退 eager（`execution_mode=eager`）；若需强制 graph 报错排查，临时改 `--graph-fallback error`。
