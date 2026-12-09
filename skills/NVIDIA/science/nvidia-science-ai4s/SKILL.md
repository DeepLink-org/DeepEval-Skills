---
name: nvidia-science-ai4s-operator
description: NVIDIA GPU 上 AI4S 融合算子精度与性能评测技能。把外部 ai4s_operator 工具的逐算子精度/性能 JSON 确定性转换为 Result Contract 2.0，用于指导 executor 完成容器启动、工具运行、结果采集的完整流程。默认 batch 引擎，按可见 GPU 数自动选单卡 batch 或多卡分片。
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
| `AI4S_PROJECT_ROOT` | `/workspace/ai4s` | 是 | ai4s_operator 工具根目录，需外部提供，含 `pytorch/`（benchmark_batch.py / benchmark_operator.py 等）、`operators/`（算子源码）、`accuracy_policy.json` |
| `AI4S_RESULTS_DIR` | `/workspace/results` | 是 | 评测结果输出目录，存放工具逐算子 JSON 与最终 result.json |
| `AI4S_LOGS_DIR` | `/workspace/logs` | 是 | 日志输出目录 |
| `AI4S_GOLDEN_BASELINE` | `/workspace/accuracy_baseline` | 是 | CPU FP64 canonical golden 基准（`<dtype>/<scope>/<Op>/`）。必填：runner 只复用、预检对齐、绝不在被测机自生成（见 §3）；缺失/未对齐的算子跳过并记 missing_golden.json |
| `AI4S_OPERATORS` | —（容器 `-e`，非挂载） | 否 | 算子选择：`all`（默认，全量）或逗号分隔算子名（文件名去 `.py`，如 `AFNO3DLayer,GraphTransformerConv`）只跑子集 |
| `AI4S_EXECUTION_MODE` | —（容器 `-e`，非挂载） | 否 | 执行路径：`eager`（默认）/ `cuda_graph` / `compile` / `compile_cudagraph`。每种单独跑一轮，失败即失败不回退，三者可横向对比 |

**说明**：
- `AI4S_PROJECT_ROOT` 由外部提供，是 ai4s_operator 工具仓库的 `ai4s_operator/` 目录。
- 全部算子纯 torch+stdlib（基础镜像含 torch+numpy 即可）；GraphTransformerConv 已上游改写为纯 torch，不再需要 torch_geometric / 额外 pylibs。
- 所有挂载使用 `:rw`，工具会写回结果。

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
  -e AI4S_OPERATORS=$AI4S_OPERATORS \
  -e AI4S_EXECUTION_MODE=$AI4S_EXECUTION_MODE \
  -w /workspace \
  -v $AI4S_PROJECT_ROOT:/workspace/ai4s:rw \
  -v $AI4S_RESULTS_DIR:/workspace/results:rw \
  -v $AI4S_LOGS_DIR:/workspace/logs:rw \
  -v $AI4S_GOLDEN_BASELINE:/workspace/accuracy_baseline:rw \
  swr.cn-north-1.myhuaweicloud.com/deeplink/nvidia-nlp-operator:latest \
  tail -f /dev/null
```

**注意**：
- 若已存在同名容器，先执行 `docker rm -f nvidia-ai4s-test`。
- `LD_LIBRARY_PATH`/`PATH` 前置真实驱动库与工具路径：镜像 `/usr/local/nvidia` 下可能含 0 字节 stub（nvidia-smi/libcuda），须让 `/lib/x86_64-linux-gnu`、`/usr/bin`、`/usr/local/cuda/bin`、`/opt/conda/bin` 优先，否则容器内 nvidia-smi/torch/nvcc 不可用。
- 启动后验证：`nvidia-smi -L`、`python -c "import torch; print(torch.cuda.is_available())"`。

## 3. 评测工作流

精度参考（golden）是预先在参考 CPU（H200 host x86）上一次性构建的对齐基准（输入/权重量化到被测 dtype → CPU FP64 计算 → 输出窄化回被测 dtype），存放于 `accuracy_baseline` 资源。评测时**只复用、绝不在被测机上自行生成**，保证所有芯片（含国产）对齐同一参考。

runner（`run_ai4s.py`）先清理输出目录保证新鲜度再跑工具，collector（`collect_cases.py`）采集为 Contract 2.0。**可执行脚本只在 §4 给出一份，本节只说明口径，不重复命令。**

**引擎与卡数自动选择**（`--engine batch` 默认）：runner 读 `CUDA_VISIBLE_DEVICES`（调度器按 card_count 注入）决定方式——
- **单卡**（1 个可见 GPU）：`benchmark_batch.py` 先 `--mode validate` 再 `--mode performance`，`--golden-dir <baseline>/<dtype>/<scope>` 复用 canonical golden，perf 加 `--skip-accuracy-gate`。
- **多卡**（>1 可见 GPU）：`run_multi_gpu_batch.sh` 按算子 round-robin 分片，每 GPU 一个 batch 进程（`SKIP_GOLDEN=1 GOLDEN_DIR=... SKIP_ACCURACY_GATE=1`），各卡独立测不同算子（不是单算子分布式）。
- `--engine single` 可切回 `benchmark_operator.py` 逐算子扁平布局（调试用）。

**只复用 golden**：batch 只用 validate/performance 阶段 + `--golden-dir`，**绝不用 `--mode all`**（它会自生成缺失 golden，违反只复用原则）。runner 先逐算子预检 canonical golden（`meta.json` 的 `reference_device=cpu`、`reference_dtype=float64`、`aligned=true`、`target_dtype` 一致、`status=success`、`case.pt`/`outputs.pt`/`gradients.pt` 齐全），命中才纳入运行；缺失/未对齐跳过并记 `missing_golden.json`。`--golden-baseline` 必填；无一命中则报错退出。参考基准的构建是独立离线步骤（参考 CPU 上 `--mode golden --device cpu`），不属于本 skill。

**算子选择**：默认全量（除 JAX）。子集设容器环境变量 `AI4S_OPERATORS`（逗号分隔算子名，经 docker `-e` 注入）或 runner `--operators`（优先）。batch 引擎据此生成 `--operator-list`（单卡）或选择算子目录（多卡）。`all`/留空＝全量，未知名告警跳过。

**输出布局**（batch nested，collector 自动识别）：
- 单卡：`<out>/<scope>/accuracy/cuda/<dtype>/<Op>.json` + `<out>/<scope>/perf/cuda/<dtype>/<exec-mode>/<Op>.json`。
- 多卡：每卡多一层 `<out>/gpu_<card>/<scope>/...`。
- perf 比 accuracy 多一层 `<exec-mode>`（`eager`/`cuda_graph`/`compile`/`compile_cudagraph`），与 JSON 内 `execution_mode` 一致；无回退，故目录即实际路径。
- single 引擎为扁平 `<out>/accuracy/<Op>.json` + `<out>/perf/<Op>.json`。

**单遍执行，精度与计时同源**：评测只跑一遍——同一批执行既判精度也记时间，不再 validate/performance 各跑一次。`--accuracy-repeat` 默认等于 `--iterations`（100），`--warmup 20` 不计入统计。batch 把该批执行的计时块拆写成 perf JSON，一遍产出 accuracy + perf 两份结果。判级取**中位迭代**（按档位排序第 50 百分位那次的完整真实结果），不用众数（可能以 40% 支持率胜出）也不用取最好（系统性偏乐观且不收敛）。记录 `grade_distribution` / `grade_stable` / `grade_agreement`。

精度与计时来自同一批执行，执行路径由 `AI4S_EXECUTION_MODE` 决定，该路径下的输出就是该路径的精度结论——不存在「精度必须走某条路径」。

**默认 eager，不做自动切换**：默认选 eager 是因为它覆盖面最广，且捕获/编译成功与否因芯片而异，统一 eager 才能让全部算子跨芯片同键可比——不是因为它精度更准。要测 graph 或 compile 路径，显式设 `AI4S_EXECUTION_MODE` 单独跑一轮，其结果由 `graph`/`compile` 维度隔离，不与 eager 混比。**执行失败即记为失败，不做任何静默回退**——否则会把一条路径的结果冒充成另一条。batch 退出码非 0 不代表失败（below-grade 也 exit 1），runner 按产物判定成功数，并写 `aibench_run_token.txt` 新鲜度标记。

## 4. 指标采集（Result Contract 2.0）

请严格使用下列脚本模板进行指标采集（确定性 runner + collector）：

```bash
#!/bin/bash
set -euo pipefail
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

## 5. 故障排查

- `nvidia-smi`/torch/nvcc 不可用：检查 `LD_LIBRARY_PATH`/`PATH` 是否前置真实路径（见 §2）。
- 路径不存在：确认 `AI4S_PROJECT_ROOT` 含 `pytorch/benchmark_batch.py`、`pytorch/benchmark_operator.py` 与 `operators/`。
- collector 报 no cases：确认 runner 产出 batch nested（`<scope>/accuracy/cuda/<dtype>/<Op>.json` + 对应 perf）或 single 扁平（`accuracy/<Op>.json` + `perf/<Op>.json`），且 accuracy/perf 均 status=success。
- 某算子被跳过：查 `missing_golden.json`（无对齐 canonical golden）；算子源码改动会使 golden 的 source_sha256 失效，需在参考 CPU 重建该算子 golden。
- graph/compile 路径下算子失败：即记为失败并跳过，不回退不降级。该路径的成功算子数少于 eager 属预期（覆盖面差异），不是缺陷。
