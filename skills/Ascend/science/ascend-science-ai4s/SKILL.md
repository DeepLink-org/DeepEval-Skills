---
name: ascend-science-ai4s-operator
description: Ascend 910B2 NPU 上 AI4S 融合算子精度与性能评测技能。把外部 ai4s_operator 工具的逐算子精度/性能 JSON 确定性转换为 Result Contract 2.0，用于指导 executor 完成容器启动、工具运行、结果采集的完整流程。支持原生 torch_npu eager 和 NPU Graph 捕获/重放，按可见 NPU 数自动选单卡 batch 或多卡分片。
metadata:
  benchmark_specs:
    ai4s_fusion: benchmark_specs/ai4s_fusion.yaml
---

### 触发条件

当用户说以下任意内容且评测设备为 Ascend NPU 时启动：
- "跑一下华为 AI4S 融合算子评测"
- "Ascend AI4S 算子精度性能基线"
- "ai4s operator benchmark"
- "测一下融合算子"

对应任务配置为 `application_scenario=science`、`task_type=ai4s`、`chip_type=Ascend`、`test_case=ai4s_fusion`。

---

## 1. 环境变量与目录映射

| 环境变量 | 映射目录 | 是否必需 | 说明 |
|---------|----------|----------|------|
| `AI4S_PROJECT_ROOT` | `/workspace/ai4s` | 是 | AIChipBenchmark 的 `ai4s_operator/` 工具根目录，含 `pytorch/`、`operators/` 和 `accuracy_policy.json`，只读挂载 |
| `AI4S_RESULTS_DIR` | `/workspace/results` | 是 | 原始精度/性能 JSON 和最终 `result.json`，读写挂载 |
| `AI4S_LOGS_DIR` | `/workspace/logs` | 是 | 评测日志，读写挂载 |
| `AI4S_GOLDEN_BASELINE` | `/workspace/accuracy_baseline` | 是 | 与 NVIDIA 共用的 canonical CPU FP64 golden（`<dtype>/<scope>/<Op>/`），只读挂载 |
| `AI4S_OPERATORS` | 容器 `-e`（非挂载） | 否 | 算子选择，默认 `all`，或逗号分隔的算子名（文件名去 `.py`，如 `AFNO3DLayer,BatchNorm`） |
| `AI4S_EXECUTION_MODE` | 容器 `-e`（非挂载） | 否 | 执行路径 `eager`（默认）/ `cuda_graph`（Ascend 实际使用原生 NPU Graph），每种单独运行并由 skill 环境配置决定 |
| `ASCEND_RT_VISIBLE_DEVICES` | 容器 `-e`（非挂载） | 是 | 调度器根据 `card_count` 注入已分配的物理 NPU ID，逗号分隔 |

**说明**

- `AI4S_PROJECT_ROOT` 由外部提供，指向 AIChipBenchmark 工程内的 `ai4s_operator/` 目录。
- AI4S 使用 PyTorch 算子和镜像内的 torch_npu、CANN 运行时。JAX 算子不属于本 skill 的评测范围。
- 工具和 golden 采用 `ro` 挂载，results 和 logs 采用 `rw` 挂载。runner 在任务临时目录中进行 NPU 接口适配。

**目录结构说明**

`AI4S_PROJECT_ROOT` 映射到容器内 `/workspace/ai4s`，默认结构如下。

```text
/workspace/ai4s/
├── pytorch/                    # 评测工具
│   ├── benchmark_batch.py      # 批量 supervisor，逐算子执行 benchmark_operator.py
│   ├── benchmark_operator.py   # 单算子（smoke/golden/validate/performance）
│   ├── accuracy_grading.py     # S/A/B/C/F 分级判定
│   ├── cuda_graph_runner.py    # Graph 捕获/重放，runner 适配为 NPUGraph
│   ├── fixed_graph.py          # 固定 Graph 输入和计时协议检查
│   ├── fixed_graph_repeats.json # canonical fixed K 表
│   ├── discover_operators.py
│   └── summarize_results.py
├── operators/                  # 算子源码，每个算子一个 .py 文件
├── accuracy_policy.json        # 分级阈值（per-dtype，S/A/B/C/F + fraction）
├── accuracy_policy_passfail.json
├── ACCURACY_POLICY.md
├── accuracy_baseline/          # canonical golden 索引（manifest.json + README）
├── metadata/                   # 补充算子测例索引
├── jax/                        # JAX 算子
└── README.md
```

实际参考张量通过 `AI4S_GOLDEN_BASELINE` 挂载，目录结构如下。

```text
/workspace/accuracy_baseline/
└── fp32/
    └── forward_backward/
        └── <Op>/
            ├── meta.json
            ├── case.pt
            ├── outputs.pt
            └── gradients.pt
```

**注意**

- Git 仓库内的 `accuracy_baseline/` 保存索引，实际 `.pt` 文件保存在独立资源目录。目前华为配置已同步并校验 2999 上的 287 个 FP32 前后向 canonical golden。
- 算子契约为 `Model`、`get_init_inputs()` 和 `get_inputs()`，评测使用默认 profile。
- 容器内工作目录为 `/workspace/ai4s/pytorch`。

## 2. 镜像与启动命令

镜像为 `harbor.baai.ac.cn/flaggems/huawei-flaggems-test-910b-flagtree0.6.0-ascend3.5-pujiang:202608191554`（含 PyTorch、torch_npu 和 CANN）。

**基础启动命令**

```bash
mkdir -p "$AI4S_RESULTS_DIR" "$AI4S_LOGS_DIR"
docker run -dit \
  --name ascend-ai4s-test \
  --privileged=true \
  --ipc=host \
  --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -e ASCEND_RT_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES" \
  -e AI4S_OPERATORS="$AI4S_OPERATORS" \
  -e AI4S_EXECUTION_MODE="$AI4S_EXECUTION_MODE" \
  -w /workspace/ai4s/pytorch \
  -v "$AI4S_PROJECT_ROOT:/workspace/ai4s:ro" \
  -v "$AI4S_RESULTS_DIR:/workspace/results:rw" \
  -v "$AI4S_LOGS_DIR:/workspace/logs:rw" \
  -v "$AI4S_GOLDEN_BASELINE:/workspace/accuracy_baseline:ro" \
  harbor.baai.ac.cn/flaggems/huawei-flaggems-test-910b-flagtree0.6.0-ascend3.5-pujiang:202608191554 \
  sleep infinity
```

**注意**

- 容器名由任务决定。同名容器存在时先确认任务归属，避免影响其他正在运行的任务。
- Job Scheduler 会按 `card_count` 注入 `ASCEND_RT_VISIBLE_DEVICES`，生成启动命令时须保留 Ascend 设备适配器生成的设备映射和已分配卡号。手动启动时在宿主终端设置 `ASCEND_RT_VISIBLE_DEVICES` 为已分配的物理卡号。
- 容器挂载完整 davinci 设备节点、Ascend driver、add-ons 和 `/usr/local/sbin`，评测进程受 `ASCEND_RT_VISIBLE_DEVICES` 约束。当前 qianfan02 上普通设备映射的新容器曾出现 torch_npu 初始化错误 `507899`，已验证 `--privileged=true` 可以正常使用 NPU。
- 启动后验证已分配的 NPU 可执行 PyTorch 张量操作。

```bash
npu-smi info
python3 -c 'import os, torch, torch_npu; assert torch.npu.is_available(); assert torch.npu.device_count() == len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")); x=torch.ones(1, device="npu"); torch.npu.synchronize(); print(torch.__version__, torch_npu.__version__, x)'
```

## 3. 评测工作流

精度参考（golden）是预先在参考 CPU（H200 host x86）上一次性构建的对齐基准（输入/权重量化到被测 dtype → CPU FP64 计算 → 输出窄化回被测 dtype），存放于 `accuracy_baseline` 资源。各芯片评测统一复用该参考。

runner（`run_ai4s.py`）负责预检 golden、清理本轮输出目录、运行外部工具。collector（`collect_cases.py`）采集为 Contract 2.0。可执行评测脚本见 §4。

**引擎与卡数自动选择**（batch 引擎）

- **单卡**（1 个可见 NPU），runner 调用 `benchmark_batch.py` 先 `--mode validate` 再 `--mode performance`，使用 `--golden-dir <baseline>/<dtype>/<scope>` 复用 canonical golden。
- **多卡**（>1 个可见 NPU），runner 读取 `ASCEND_RT_VISIBLE_DEVICES`，按算子 round-robin 分片，每个 NPU 启动一个独立 batch 进程并设置该卡的可见设备。
- 现有外部工具的设备接口采用 CPU/CUDA，runner 在任务临时目录中适配 `benchmark_batch.py`、`benchmark_operator.py`、`cuda_graph_runner.py` 的设备判断、原生 `torch.npu` Event/stream/同步/显存和 `NPUGraph` 捕获/重放接口，保留原始算子、输入复现逻辑、精度 policy 和计时统计。

**只复用 golden**

runner 只调用 validate/performance 阶段，并提供 `--golden-dir`。逐算子预检 `meta.json` 的 `schema_version=2`、`reference_device=cpu`、`reference_dtype=float64`、`aligned=true`、`target_dtype`、`with_backward`、`seed=42`、`status=success`、`source_sha256`，以及 `case.pt`、`outputs.pt` 和前后向所需的 `gradients.pt`。缺失或未对齐的算子跳过并记录 `missing_golden.json`。`--golden-baseline` 必填，无一命中时任务退出报错。新增参考基准由参考 CPU 的独立离线流程构建并同步。

**算子选择**

默认全量 PyTorch 算子。子集通过容器环境变量 `AI4S_OPERATORS`（逗号分隔算子名，经 Docker `-e` 注入）或 runner `--operators`（优先）设置。`all` 或留空表示全量，未知名告警跳过。runner 为每个分片生成 `--operator-list`。

**输出布局**（batch nested，collector 自动识别）

- 单卡：`<out>/<scope>/accuracy/npu/<dtype>/<Op>.json` + `<out>/<scope>/perf/npu/<dtype>/<exec-mode>/<Op>.json`。`<exec-mode>` 为 `eager` 或 `cuda_graph`，与 JSON 内实际执行模式一致。
- 多卡：每卡多一层 `<out>/npu_<物理卡号>/<scope>/...`。
- batch 报告和逐算子日志在对应 scope 下的 `reports/` 和 `logs/` 目录。
- collector 同时兼容已有的单算子扁平布局 `<out>/accuracy/<Op>.json` 和 `<out>/perf/<Op>.json`。

**精度与计时口径**

默认 FP32 forward+backward，`--accept-grade B`、`--warmup 20`、`--iterations 100`，`--accuracy-repeat` 默认等于 iterations（100）。精度阶段按外部工具的重复评测和分级策略记录中位迭代的精度结论、`grade_distribution`、`grade_stable` 和 `grade_agreement`。性能阶段通过原生 NPU Event 获取 `kernel_time_us`、平均和分位数时间、计时稳定性及显存等指标，warmup 不计入统计。runner 对产生有效精度结论的算子运行 performance，设置 `--skip-accuracy-gate`，保留低于 B 的真实精度等级及性能。Ascend runner 采用 validate/performance 两阶段执行，二者使用相同的 canonical golden、dtype、scope 和配置的执行路径。

**默认 eager，不做自动切换**

- `AI4S_EXECUTION_MODE=eager` 使用原生 torch_npu 直接执行。
- `AI4S_EXECUTION_MODE=cuda_graph` 沿用 AI4S 工具的跨芯片配置名，华为实际使用 `torch.npu.NPUGraph` 与 `torch.npu.graph` 捕获、重放，两个模式均使用 `timing_method=npu_event`。
- Graph 性能阶段复用 `fixed_graph_repeats.json` 中的 fixed K、输入指纹和 case identity，固定 FP32 forward+backward、seed 42、warmup 20 和 iterations 100。每次重放包含 K 个独立副本，按重放时间 / K 得到单次执行延迟，捕获、初始化和状态恢复均在计时区间外。没有 fixed K 的算子记录到 `missing_fixed_graph.json` 并跳过，输入指纹不匹配或捕获失败的算子保留失败产物。
- Eager 和 Graph 分别运行一轮，按 case 的 `graph` 维度隔离。执行失败保留原始失败信息，禁止自动切换模式。batch 退出码 1 可能包含低于 B 的有效精度结论，runner 按 summary 实际结果判定成功数，并写 `aibench_run_token.txt` 新鲜度标记。

## 4. 指标采集（Result Contract 2.0）

请严格使用下列脚本模板进行指标采集（确定性 runner + collector）。AIBenchAgent 将 skill 脚本上传到 `/workspace/scripts`，并注入 `AIBENCH_TASK_ID`、`AIBENCH_WORKLOAD_FINGERPRINT` 及四个 `AIBENCH_BENCHMARK_*` 身份变量。

```bash
#!/bin/bash
set -euo pipefail
mkdir -p /workspace/results /workspace/logs
rm -f /workspace/results/result.json /workspace/results/result.json.tmp
BENCHMARK_STARTED_AT=$(date +%s)

# 跑工具：按可见 NPU 数自动选单卡 batch / 多卡分片，只复用 canonical golden（口径见 §3）
python3 /workspace/scripts/run_ai4s.py \
  --tool-root /workspace/ai4s \
  --dtype fp32 --with-backward --accept-grade B \
  --golden-baseline /workspace/accuracy_baseline \
  --output-dir /workspace/results/ai4s 2>&1 | tee /workspace/logs/ai4s.log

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

**可比性维度**

case 身份含 `op`、`dtype`、`scope` 以及 `framework`（实现路径）、`compile`（额外编译层）、`graph`（Graph 重放计时）维度。Ascend 评测使用 `framework=pytorch`、`compile=none`。`eager` 映射到 `graph=off`，`cuda_graph`（NPU Graph）映射到 `graph=on`，与 NVIDIA 的 BenchmarkSpec 一致。collector 只接受实际 NPU 设备的 `timing_method=npu_event` 精度/性能 JSON 对，Graph 结果额外记录 `graph_backend=npu`、`graph_repeats` 和 `fixed_graph_case_id`，并要求真实 Graph 捕获和重放检查通过。

**执行路径由环境决定，脚本不得覆盖**

`AI4S_EXECUTION_MODE` 由 skill 环境配置注入容器，生成的脚本须遵循该值。执行模式变更通过配置发起。当前 runner 对不支持的模式如实报错退出，禁止静默降级或自行改口径重试。

必须直接调用该 collector。collector 自动识别扁平或 batch nested 布局，跨 `npu_<卡号>` 分片按 `(op,dtype,scope,framework,compile,graph)` 去重。case 维度、指标、summary、`AIBENCH_*` 身份注入、原子写入（`.tmp` → `os.replace`）和单行 `result.json:` 输出由 collector 定义，schema 以与 NVIDIA 一致的 `benchmark_specs/ai4s_fusion.yaml` 为准。生成脚本无需另行解析工具 JSON、统计分位数、拼接 case_key 或自定义 result 字段。任一步失败由 `set -euo pipefail` 立即退出，禁止使用旧产物采集结果。

## 5. 故障排查

- `npu-smi` 或 torch_npu 不可用，检查 `ASCEND_RT_VISIBLE_DEVICES`、设备适配器注入的物理卡号，以及完整 davinci 设备节点、Ascend driver 和 add-ons 挂载。
- 新建容器出现 `507899` 或 `Resource_Busy`，核对 `--privileged=true` 和镜像版本，执行 §2 的张量操作验证。
- 工具路径不存在，检查 `AI4S_PROJECT_ROOT` 下的 `pytorch/benchmark_batch.py`、`pytorch/benchmark_operator.py`、`operators/` 与 `accuracy_policy.json`。
- 某算子被跳过，检查 `missing_golden.json`。算子源码变更后需要在参考 CPU 侧更新对应 golden 并同步。
- collector 报 no cases，检查 `<scope>/accuracy/npu/<dtype>/<Op>.json` 及对应 `perf/npu/<dtype>/<exec-mode>/<Op>.json`，确认 accuracy/perf 均存在有效 NPU 结果，并检查逐算子日志与 summary。
- Graph 算子跳过或捕获失败，检查 `missing_fixed_graph.json`、fixed K 表、canonical golden 输入指纹和 torch_npu Graph 日志。支持 Graph 的算子覆盖范围由实际捕获和重放结果决定。
- 工具接口版本不兼容，检查 runner 报告的缺失接口。更新 NPU 适配时保持外部工具源代码和 accuracy policy 的一致性。
- 执行模式不支持或 NPU 执行失败，按实际配置和日志排查，禁止切换执行口径后将产物写入原任务。
