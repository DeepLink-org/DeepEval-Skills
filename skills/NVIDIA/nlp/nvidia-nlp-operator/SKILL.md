---
name: nvidia-nlp-operator
description: NVIDIA GPU 上 CUDA 算子性能评测技能。支持 GEMM、Conv2d（FP16/FP32）、长尾算子、Transformer Block、通信算子等基准值生成与性能测试，用于指导 executor 完成容器启动、编译、基准值生成、测试验证与性能指标采集的完整流程。
metadata:
  benchmark_specs:
    gemm: benchmark_specs/gemm.yaml
    conv: benchmark_specs/conv.yaml
    longtail: benchmark_specs/longtail.yaml
    transformer_block: benchmark_specs/transformer_block.yaml
---

### 触发条件

当用户说以下任意内容时启动：
- "帮我生成 GEMM 算子基准值"
- "在 NVIDIA 上生成 GEMM 算子基准值"
- "跑一下 Conv2d 算子基准"
- "生成 CUDA 算子 baseline"
- "帮我跑长尾算子基准测试"
- "测试 NVIDIA GPU 算子性能"
- "运行 operator benchmark"

---


### 环境变量定义

| 环境变量 | 映射目录 | 是否必需 | 说明 |
|---------|----------|----------|------|
| `OPERATOR_PROJECT_ROOT` | `/workspace/operators` | 是 | 算子项目根目录，需外部提供，包含所有算子测试代码、CSV 测试参数文件和测试脚本 |
| `OPERATOR_RESULTS_DIR` | `/workspace/results` | 是 | 评测结果输出目录，存放基准值和测试结果 CSV 文件 |
| `OPERATOR_LOGS_DIR` | `/workspace/logs` | 是 | 日志输出目录 |

**说明**：
- **OPERATOR_PROJECT_ROOT** 需要外部提供，包含 GEMM/Conv2d 源码（cuda_ops/）、长尾算子代码（LongTail-Bench/）、Transformer Block 代码（transformer_block/）、通信算子脚本（communication_bench/），以及 CSV 测试参数文件（gemm_f16.csv、conv_f16.csv、longtail_perf.csv 等）和批量测试脚本（test_gemm.py、test_conv.py）
- **OPERATOR_RESULTS_DIR** 存放评测过程中生成的基准值、测试结果 CSV 文件
- **OPERATOR_LOGS_DIR** 存放编译日志、测试日志

**目录结构说明**：

`OPERATOR_PROJECT_ROOT` 映射到容器内 `/workspace/operators`，默认结构如下：
```
/workspace/operators/
├── cuda_ops/                  # GEMM/Conv2d CUDA 源码
│   ├── CMakeLists.txt
│   ├── cuda_gemm.cpp
│   ├── cudnn_convforward.cpp
│   └── build/                 # 编译产物目录
├── LongTail-Bench/            # 长尾算子（GPU 版本）
│   └── long_tail_bench/
│       ├── api/
│       ├── common/
│       ├── core/
│       └── samples/
├── LongTail-Bench-fp16/       # 长尾算子（仅 FP16 版本，特殊芯片使用）
├── transformer_block/         # Transformer Block 测试
│   ├── blocks/
│   ├── layers/
│   └── test.py
├── communication_bench/       # 通信算子测试脚本
│   ├── test_all.sh
│   ├── test_nccl.sh
│   ├── comm_sbatch.sh
│   └── parse_comm_result.py
├── gemm_f16.csv               # GEMM FP16 测试参数与基准值
├── gemm_f32.csv               # GEMM FP32 测试参数与基准值
├── conv_f16.csv               # Conv2d FP16 测试参数与基准值
├── conv_f32.csv               # Conv2d FP32 测试参数与基准值
├── longtail_perf.csv          # 长尾算子测试参数与基准值
├── longtail_perf_gpu.csv      # 长尾算子 GPU 测试参数与基准值
├── longtail_perf_cpu.csv      # 长尾算子 CPU 测试参数与基准值
├── longtail_perf_gpu_fp16.csv # 长尾算子 FP16 测试参数与基准值
├── test_gemm.py               # GEMM 批量测试脚本
├── test_conv.py               # Conv2d 批量测试脚本
└── readme.md
```

**注意**：
- CSV 文件（gemm_f16.csv 等）包含测试参数定义和 baseline/time/score 列，需以读写方式挂载，因为基准值生成和测试结果会写回 CSV
- 容器内工作目录为 `/workspace`


---


### 支持的算子配置

**当前支持算子**（共 5 类）：
- **GEMM**: 矩阵乘法算子，支持 FP16（使用 tensor core）和 FP32，涵盖多种矩阵维度（M/N/K）和转置组合
- **Conv2d**: 二维卷积算子，支持 FP16 和 FP32，涵盖多种输入尺寸、卷积核大小、padding、stride 组合
- **长尾算子**: 基于 LongTail-Bench 的 PyTorch 实现，支持 GPU 和 CPU 模式，涵盖 bbox2delta、nms、l2_loss、roi_align 等 100+ 长尾算子
- **Transformer Block**: 基于 PyTorch 的 Encoder/Decoder Layer 性能测试
- **通信算子**: 基于 OSU Micro-Benchmarks 或 NCCL-Tests 的 All-Reduce、All-Gather 等集合通信算子带宽与延迟测试（需多节点环境）

**当前支持任务**：
- 基准值生成（baseline）：在参考 GPU（如 A100）上生成算子性能基准值
- 性能测试（test）：在目标 GPU 上运行算子并计算相对于基准值的得分

**硬件要求**：
- 至少 1 张 NVIDIA GPU（GEMM、Conv2d、长尾算子、Transformer Block）
- 通信算子测试需要多节点多卡环境

---


### 依赖要求

**Docker 镜像**：
```bash
swr.cn-north-1.myhuaweicloud.com/deeplink/nvidia-nlp-operator:latest
```

容器内已预装：
- PyTorch（Transformer Block、长尾算子依赖）
- CUDA Toolkit（GEMM/Conv2d 编译依赖）
- cuDNN（Conv2d 依赖）
- CMake、make、g++（编译依赖）
- pandas（批量测试脚本依赖）
- Python 3.x


---


## 第一阶段：容器启动

### 选择算子类型

启动容器前，先确定要测试的算子类型：

```bash
# 选择要测试的算子类型
export OP_TYPE="gemm"  # 可选: gemm, conv, longtail, transformer_block, communication, all
```

### 容器创建命令

**挂载权限约定**：
- `:ro` — 只读，用于输入数据，防止误修改
- `:rw` — 读写，用于需要写入的目录

**公共参数**：

| 参数 | 说明 |
|------|------|
| `--gpus all` | 挂载所有 NVIDIA GPU |
| `--shm-size=16G` | 共享内存大小，避免大数据加载时内存不足 |
| `--ipc=host` | 使用主机 IPC，优化进程间通信 |
| `-w /workspace` | 容器内工作目录 |

**公共卷挂载**：
```bash
-v $OPERATOR_PROJECT_ROOT:/workspace/operators:rw \
-v $OPERATOR_RESULTS_DIR:/workspace/results:rw \
-v $OPERATOR_LOGS_DIR:/workspace/logs:rw
```

**基础启动命令**：

```bash
docker run -dit \
  --name nvidia-ops-test \
  --gpus all \
  --shm-size=16G \
  --ipc=host \
  -e LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/nvidia/lib \
  -e PATH=/usr/local/cuda/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin \
  -w /workspace \
  -v $OPERATOR_PROJECT_ROOT:/workspace/operators:rw \
  -v $OPERATOR_RESULTS_DIR:/workspace/results:rw \
  -v $OPERATOR_LOGS_DIR:/workspace/logs:rw \
  swr.cn-north-1.myhuaweicloud.com/deeplink/nvidia-nlp-operator:latest \
  /bin/bash
```

**注意**：
- 若已存在同名容器，先执行 `docker rm -f nvidia-ops-test`
- `OPERATOR_PROJECT_ROOT` 使用 `:rw` 挂载，因为基准值生成和测试结果会写回 CSV 文件
- 如需限制可见 GPU，添加 `-e NVIDIA_VISIBLE_DEVICES=0,1` 等环境变量

### 容器管理命令

**进入已创建的容器**：
```bash
# 如果容器已在运行
docker exec -it nvidia-ops-test /bin/bash

# 如果容器已停止，先启动再进入
docker start nvidia-ops-test
docker exec -it nvidia-ops-test /bin/bash
```

**验证容器环境**：
```bash
# 检查 GPU 设备
nvidia-smi

# 检查 CUDA 编译器
nvcc --version

# 检查挂载的目录
ls -lh /workspace/
ls -lh /workspace/operators/
ls -lh /workspace/results/
ls -lh /workspace/logs/
```


---


## 第二阶段：容器中执行评测

### GEMM、Conv2d 算子

#### 步骤 1：编译

GEMM 必须直接使用 `nvcc` 编译。不要运行本项目的顶层 CMake：该 CMake 同时配置
Conv2d 并强制查找 cuDNN，而 GEMM 镜像不保证包含 cuDNN，CMake 失败后继续使用旧
CSV 会产生“评测成功但没有执行 kernel”的假阳性。

```bash
set -euo pipefail

cd /workspace/operators/cuda_ops
mkdir -p build
rm -f build/gemm
nvcc -O3 -lcublas -o build/gemm cuda_gemm.cpp \
  2>&1 | tee /workspace/logs/compile_gemm.log
test -x build/gemm
```

Conv2d 同样必须直接使用 `nvcc` 重新编译，不得复用旧的 `build/conv`。当前镜像的
cuDNN 可能来自 `nvidia.cudnn` Python 包，只有带版本号的 `libcudnn.so.*` 而没有
`libcudnn.so` 链接；因此必须解析实际头文件和动态库文件，并使用
`-l:<实际文件名>` 链接。禁止仅使用 `-lcudnn` 后在链接失败时继续执行旧二进制。

```bash
set -euo pipefail

cd /workspace/operators/cuda_ops
mkdir -p build
rm -f build/conv

CUDNN_PACKAGE_ROOT=$(python3 - <<'PY'
from pathlib import Path
import nvidia.cudnn

print(Path(nvidia.cudnn.__file__).resolve().parent)
PY
)
CUDNN_INCLUDE_DIR="$CUDNN_PACKAGE_ROOT/include"
CUDNN_LIB_DIR="$CUDNN_PACKAGE_ROOT/lib"
CUDNN_LIB_FILE=$(python3 - "$CUDNN_LIB_DIR" <<'PY'
from pathlib import Path
import sys

library_dir = Path(sys.argv[1])
candidates = sorted(library_dir.glob("libcudnn.so*"))
if not candidates:
    raise SystemExit(f"libcudnn.so* not found in {library_dir}")
print(candidates[0])
PY
)

test -f "$CUDNN_INCLUDE_DIR/cudnn.h"
test -f "$CUDNN_LIB_FILE"
nvcc -O3 \
  -I"$CUDNN_INCLUDE_DIR" \
  -L"$CUDNN_LIB_DIR" \
  -l:"$(basename "$CUDNN_LIB_FILE")" \
  -Xlinker -rpath -Xlinker "$CUDNN_LIB_DIR" \
  -o build/conv cudnn_convforward.cpp \
  2>&1 | tee /workspace/logs/compile_conv.log
test -x build/conv
```

**验证编译产物**：
```bash
ls -lh /workspace/operators/cuda_ops/build/gemm
ls -lh /workspace/operators/cuda_ops/build/conv
```

#### 步骤 2：生成基准值

基准值生成使用模式 `0`（第三个参数），从 CSV 文件读取测试参数并将结果写入 `baseline` 列。如已有基准值则跳过。

**单独运行**（调试单个用例）：

```bash
cd /workspace/operators/cuda_ops

# GEMM 算子：m k n trans1 trans2 datatype
./build/gemm 2048 1024 4096 0 0 16     # FP16 示例

# Conv2d 算子：n c h w c_out k_w k_h pad_w pad_h stride_w stride_h datatype
./build/conv 8 3 224 224 64 3 3 1 1 1 1 16   # FP16 示例
```

参数说明：
- `datatype`：`16` 表示 FP16（使用 tensor core），`32` 表示 FP32
- `trans1`、`trans2`：`0` 表示不转置，`1` 表示转置

**批量运行**（推荐）：

```bash
set -euo pipefail
cd /workspace/operators

# 生成 GEMM 基准值
GEMM_F16_BEFORE=$(stat -c %Y /workspace/operators/gemm_f16.csv)
python test_gemm.py /workspace/operators/gemm_f16.csv 16 0 2>&1 | tee /workspace/logs/gemm_f16_baseline.log
GEMM_F16_AFTER=$(stat -c %Y /workspace/operators/gemm_f16.csv)
test "$GEMM_F16_AFTER" -gt "$GEMM_F16_BEFORE"

GEMM_F32_BEFORE=$(stat -c %Y /workspace/operators/gemm_f32.csv)
python test_gemm.py /workspace/operators/gemm_f32.csv 32 0 2>&1 | tee /workspace/logs/gemm_f32_baseline.log
GEMM_F32_AFTER=$(stat -c %Y /workspace/operators/gemm_f32.csv)
test "$GEMM_F32_AFTER" -gt "$GEMM_F32_BEFORE"

# 生成 Conv2d 基准值，并证明两次 kernel 批量执行都刷新了 CSV
CONV_F16_BEFORE=$(stat -c %Y /workspace/operators/conv_f16.csv)
python test_conv.py /workspace/operators/conv_f16.csv 16 0 2>&1 | tee /workspace/logs/conv_f16_baseline.log
CONV_F16_AFTER=$(stat -c %Y /workspace/operators/conv_f16.csv)
test "$CONV_F16_AFTER" -gt "$CONV_F16_BEFORE"

CONV_F32_BEFORE=$(stat -c %Y /workspace/operators/conv_f32.csv)
python test_conv.py /workspace/operators/conv_f32.csv 32 0 2>&1 | tee /workspace/logs/conv_f32_baseline.log
CONV_F32_AFTER=$(stat -c %Y /workspace/operators/conv_f32.csv)
test "$CONV_F32_AFTER" -gt "$CONV_F32_BEFORE"
```

参数说明：
- 第一个参数：CSV 文件路径（包含测试参数定义）
- 第二个参数：`16` 表示 FP16，`32` 表示 FP32
- 第三个参数：`0` 表示生成基准值模式

**GEMM CSV 示例**（`gemm_f16.csv`，dtype 由文件名和 `test_gemm.py` 的参数确定）：

| NO | M | N | K | transA | transB | baseline | time | score |
|---|---|---|---|---|---|---|---|---|
| 0 | 2048 | 4096 | 1024 | 0 | 0 | 0.123 | | |
| 1 | 4096 | 8192 | 2048 | 0 | 0 | 0.456 | | |
| 2 | 8192 | 16384 | 4096 | 0 | 0 | 1.234 | | |
| 3 | 1024 | 1024 | 1024 | 1 | 0 | 0.089 | | |

**Conv2d CSV 示例**（`conv_f16.csv`）：

| n | c | h | w | c_out | k_w | k_h | pad_w | pad_h | stride_w | stride_h | datatype | baseline | time | score |
|---|---|---|---|---|------|-------|-----|-----|-------|-------|----------|----------|----------|------|-------|
| 8 | 3 | 224 | 224 | 64 | 3 | 3 | 1 | 1 | 1 | 1 | 16 | 0.234 | | |
| 16 | 64 | 112 | 112 | 128 | 3 | 3 | 1 | 1 | 1 | 1 | 16 | 0.567 | | |
| 32 | 128 | 56 | 56 | 256 | 3 | 3 | 1 | 1 | 2 | 2 | 16 | 1.012 | | |

**验证基准值生成结果**：
```bash
head -5 /workspace/operators/gemm_f16.csv
# 应看到 baseline 列已填充数值
```

---

### 长尾算子

#### 步骤 1：准备本轮输入

```bash
set -euo pipefail

python3 /workspace/scripts/prepare_longtail_input.py \
  --source /workspace/operators/longtail_perf.csv \
  --output /workspace/results/longtail_cases_input.csv
test -s /workspace/results/longtail_cases_input.csv
```

#### 步骤 2：生成基准值

**GPU 基准**：

```bash
python3 /workspace/scripts/run_longtail.py \
  --manifest /workspace/results/longtail_cases_input.csv \
  --f32-project-root /workspace/operators/LongTail-Bench \
  --f16-project-root /workspace/operators/LongTail-Bench-fp16 \
  --output-dir /workspace/results \
  --log-dir /workspace/logs
```

**长尾算子 CSV 实际格式**（`longtail_perf_gpu.csv`）：

| NO | op | baseline | time | score | aibench_run_token |
|----|----|----------|------|-------|-------------------|
| 0 | bbox2delta | 0.256 | | | 本轮随机 token |
| 1 | bbox_overlaps | 0.227 | | | 本轮随机 token |
| 2 | delta2bbox | 0.545 | | | 本轮随机 token |
| 3 | l2_loss | 0.031 | | | 本轮随机 token |

---

### Transformer Block

Transformer Block 测试基于项目中的 PyTorch EncoderLayer/DecoderLayer 实现，评估
FP32 inference 延迟。必须使用 Skill 预置的确定性 runner；不要直接执行项目原有的
`test.py`，因为该文件使用 `.train()` 且没有在计时边界执行 CUDA synchronize，不符合本
BenchmarkSpec 的 inference 和 GPU 延迟语义。

```bash
set -euo pipefail
BENCHMARK_STARTED_AT=$(date +%s)

rm -f /workspace/results/transformer_block_cases.csv \
  /workspace/results/transformer_block_cases.csv.tmp
python3 /workspace/scripts/run_transformer_block.py \
  --project-root /workspace/operators/transformer_block \
  --output /workspace/results/transformer_block_cases.csv \
  --d-model 512 \
  --num-heads 8 \
  --ffn-hidden-size 2048 \
  --batch-size 32 \
  --sequence-length 512 \
  --warmup-iterations 20 \
  --measurement-iterations 1000 \
  2>&1 | tee /workspace/logs/transformer_block.log
test -s /workspace/results/transformer_block_cases.csv
```

**测试内容**：
- Encoder Layer：self-attention + FFN inference 延迟
- Decoder Layer：self-attention + cross-attention + FFN inference 延迟
- FP32、`eval()`、`torch.inference_mode()`
- warmup 后在 CUDA synchronize 边界内测量 1000 次迭代的平均延迟
- 默认参数：d_model=512、num_heads=8、ffn_hidden_size=2048、batch_size=32、
  query/key-value sequence length=512

runner 会原子写入 `/workspace/results/transformer_block_cases.csv`，包含 encoder 和 decoder
各一条测量，并携带本次 `AIBENCH_WORKLOAD_FINGERPRINT`。不要修改项目 `test.py` 的末尾参数
来生成另一套未进入 case identity 的结果；如需改变参数，必须通过 runner 的显式 CLI 参数，
实际参数会进入 CSV、case dimensions 和 `case_key`。

---

### 通信算子（多节点环境）

通信算子测试需要多节点多卡环境，采用 OSU Micro-Benchmarks 或 NCCL-Tests 工具。

**前置条件**：
- 多节点间已配置 SSH 免密登录
- 节点间通过 InfiniBand 或高速网络互联
- 已安装 OpenMPI / UCX

**工具选择**：

| 工具 | 说明 |
|------|------|
| OSU Micro-Benchmarks | 测试 All-Reduce、All-Gather 等集合通信算子带宽和延迟 |
| NCCL-Tests | NVIDIA 官方 NCCL 性能测试工具集 |

详细的多节点通信测试配置和运行步骤请参考 `communication_bench/readme.md`。

---

### 关键性能指标

#### GEMM、Conv2d 算子

| 类型 | 指标 | 说明 |
|------|------|------|
| 性能（必采） | `baseline` | 算子执行耗时（ms），数值越低越好 |

#### 长尾算子

| 类型 | 指标 | 说明 |
|------|------|------|
| 性能（必采） | `baseline` | 算子执行耗时，数值越低越好 |

#### Transformer Block

| 类型 | 指标 | 说明 |
|------|------|------|
| 性能（必采） | `latency_ms` | Encoder/Decoder Layer 单次 inference 平均耗时（毫秒），越低越好 |

#### 通信算子

| 类型 | 指标 | 说明 |
|------|------|------|
| 性能（必采） | `bandwidth` | 通信带宽（GB/s），数值越高越好 |
| 性能（必采） | `latency` | 通信延迟（us），数值越低越好 |

---

### 指标采集

请严格使用下列代码进行指标采集

**GEMM — 使用 Skill 的确定性 collector 生成 Result Contract 2.0**：

```bash
set -euo pipefail
BENCHMARK_STARTED_AT=$(date +%s)

# 在这里完成前文的直接 nvcc 编译和两条 test_gemm.py 命令，并确认两份 CSV
# 的 mtime 都晚于各自运行前的值。任一步失败时必须立即退出，禁止调用 collector。

BENCHMARK_FINISHED_AT=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_FINISHED_AT - BENCHMARK_STARTED_AT))
if [ "$BENCHMARK_DURATION" -le 0 ]; then BENCHMARK_DURATION=1; fi

python3 /workspace/scripts/collect_cases.py \
  --input-dir /workspace/operators \
  --output /workspace/results/result.json \
  --duration-seconds "$BENCHMARK_DURATION"
```

GEMM 任务已绑定 `/workspace/benchmark_spec.yaml`。AIBenchAgent 会注入
`AIBENCH_TASK_ID`、`AIBENCH_WORKLOAD_FINGERPRINT` 和 `AIBENCH_BENCHMARK_*` 身份变量。
必须直接调用上述 collector；不要让临时生成的脚本自行解析 CSV、统计分位数、拼接
`case_key` 或定义 JSON 字段。collector 会从同一批 cases 计算八个 summary metrics，先写
`result.json.tmp` 再原子替换，并输出符合 Result Contract 2.0 的完整结果。

生成的 shell 脚本必须以 `set -euo pipefail` 开头。所有经过 `tee` 的编译和执行命令
必须受 `pipefail` 保护；不得用普通 `set -e` 掩盖管道左侧失败。只有直接 `nvcc` 编译
成功、`build/gemm` 为可执行文件、FP16/FP32 两次 `test_gemm.py` 均成功且对应 CSV
时间戳已更新后，才允许调用 collector 并报告 `status=success`。

**Conv2d — 使用 Skill 的确定性 collector 生成 Result Contract 2.0**：

```bash
set -euo pipefail
BENCHMARK_STARTED_AT=$(date +%s)

# 在这里完成前文的直接 nvcc + cuDNN 编译和两条 test_conv.py 命令，并确认
# 两份 CSV 的 mtime 都晚于各自运行前的值。任一步失败时必须立即退出，禁止调用 collector。

BENCHMARK_FINISHED_AT=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_FINISHED_AT - BENCHMARK_STARTED_AT))
if [ "$BENCHMARK_DURATION" -le 0 ]; then BENCHMARK_DURATION=1; fi

python3 /workspace/scripts/collect_cases.py \
  --benchmark conv \
  --input-dir /workspace/operators \
  --output /workspace/results/result.json \
  --duration-seconds "$BENCHMARK_DURATION"
```

Conv2d 任务已绑定独立的 `/workspace/benchmark_spec.yaml`，其 case identity 包含
dtype、batch、输入 H/W/C、输出通道、kernel、padding 和水平/垂直 stride。必须调用
上述 collector 从本轮刚刷新的 `conv_f16.csv`、`conv_f32.csv` 生成 126 条 case；禁止
自行汇总后只写 `metrics`，也禁止自行生成 `case_key`。只有新编译的 `build/conv` 为
可执行文件、两次 `test_conv.py` 都成功且 CSV 时间戳均更新后，才允许报告
`status=success`。

**长尾算子 — 使用 Skill 的确定性 collector 生成 Result Contract 2.0**：

```bash
set -euo pipefail
BENCHMARK_STARTED_AT=$(date +%s)

# 在这里执行前文的 LongTail-Bench f32/f16 GPU 基准命令；两条命令必须成功生成
# 对应的两份 CSV，任一失败时必须立即退出，禁止调用 collector。
test -s /workspace/results/longtail_cases_input.csv
test -s /workspace/results/longtail_perf_gpu.csv
test -s /workspace/results/longtail_perf_gpu_fp16.csv

BENCHMARK_FINISHED_AT=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_FINISHED_AT - BENCHMARK_STARTED_AT))
if [ "$BENCHMARK_DURATION" -le 0 ]; then BENCHMARK_DURATION=1; fi

python3 /workspace/scripts/collect_cases.py \
  --benchmark longtail \
  --input-dir /workspace/results \
  --output /workspace/results/result.json \
  --duration-seconds "$BENCHMARK_DURATION"
```

长尾任务已绑定独立的 `/workspace/benchmark_spec.yaml`。必须调用上述 collector，禁止使用
临时 Python/pandas 脚本自行生成 JSON。collector 严格读取实际产物的
`NO,op,baseline,time,score,aibench_run_token` 六列，以 `op` 作为稳定 case identity、以
`baseline` 生成
`latency_ms`，并由文件名把两组 cases 规范化为 `f32`/`f16`。完整 case identity 是
`operator + dtype`，所以同一算子跨 dtype 合法；每份文件内部仍拒绝缺列、空算子名、
重复 `NO`、重复 `op` 以及非有限或负延迟。运行前必须先用
`prepare_longtail_input.py` 从源 case 清单生成测量列为空且带随机 run token 的 run-scoped
manifest；LongTail runner 会把 token 原样带入输出，collector 会逐行核对 token，并要求
f32/f16 产物与 manifest 的算子集合和顺序完全一致，从而拒绝缺失算子或沿用旧 baseline。
LongTail-Bench 的 Engine 把原始 JSON 写入项目根目录的 `results/torch.json`，而 `api.py`
也按当前工作目录读取该相对路径。必须直接调用上述 `run_longtail.py`：runner 会把 f32/f16
进程的工作目录分别固定为 `/workspace/operators/LongTail-Bench` 和
`/workspace/operators/LongTail-Bench-fp16`，并在每次运行前删除对应项目中的旧
`results/torch.json`，防止失败 case 复用历史结果。禁止让临时生成的脚本从
`/workspace/operators` 直接调用两份 `api.py`，也不能只创建
`/workspace/operators/results` 规避错误。
只有本轮两条 LongTail-Bench 命令都成功且
`longtail_perf_gpu.csv`、`longtail_perf_gpu_fp16.csv` 均非空后，才允许调用 collector，
生成 80 条 cases 并报告 `status=success`。

**Transformer Block — 使用 Skill 的确定性 runner 和 collector 生成 Result Contract 2.0**：

```bash
set -euo pipefail

# 在这里完成前文的 run_transformer_block.py 命令。runner 失败时必须立即退出，
# 禁止从旧日志或旧 CSV 调用 collector。
test -s /workspace/results/transformer_block_cases.csv

BENCHMARK_FINISHED_AT=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_FINISHED_AT - BENCHMARK_STARTED_AT))
if [ "$BENCHMARK_DURATION" -le 0 ]; then BENCHMARK_DURATION=1; fi

python3 /workspace/scripts/collect_cases.py \
  --benchmark transformer_block \
  --input-dir /workspace/results \
  --output /workspace/results/result.json \
  --duration-seconds "$BENCHMARK_DURATION"
```

Transformer Block 任务已绑定独立的 `/workspace/benchmark_spec.yaml`，必须直接调用上述
runner 和 collector。AIBenchAgent 会注入 `AIBENCH_TASK_ID`、
`AIBENCH_WORKLOAD_FINGERPRINT` 和 `AIBENCH_BENCHMARK_*` 身份变量。runner 负责正确的
inference 模式、CUDA 同步计时和原子 CSV 输出；collector 负责核对本轮 workload
fingerprint、encoder/decoder 完整性、参数和有限延迟，再生成 2 条 cases、八个 summary
metrics 以及符合 Result Contract 2.0 的 `result.json`。禁止由临时生成脚本解析日志、拼接
`case_key` 或自定义 JSON 字段。

---

## 常见问题

1. **容器启动失败**
   - **镜像不存在**：确认镜像 `swr.cn-north-1.myhuaweicloud.com/deeplink/nvidia-nlp-operator:latest` 已拉取
   - **GPU 不可用**：检查 `nvidia-smi` 是否能正常显示 GPU，确认 NVIDIA 驱动和 nvidia-docker 已安装
   - **路径不存在**：确认 `OPERATOR_PROJECT_ROOT`、`OPERATOR_RESULTS_DIR`、`OPERATOR_LOGS_DIR` 路径在宿主机上存在

2. **编译失败**
   - **CUDA 工具链缺失**：确认容器内 `nvcc --version` 可用，检查 CUDA Toolkit 版本
   - **cuDNN 未安装**：确认 `/usr/include/cudnn.h` 或类似路径存在，检查 cuDNN 版本
   - **CMake/make 缺失**：确认 `cmake --version` 和 `make --version` 可用

3. **基准值生成异常**
   - **CSV 文件不存在**：确认 `/workspace/operators/` 下 CSV 文件存在且格式正确（需包含 `baseline`、`time`、`score` 列）
   - **GPU 显存不足**：通过 `nvidia-smi` 检查显存占用，必要时减少 batch 或输入尺寸
   - **已有基准值跳过**：如需重新生成，先清空 CSV 中的 baseline 列

4. **Transformer Block 运行失败**
   - **PyTorch 未安装**：确认 `python -c "import torch; print(torch.__version__)"` 可用
   - **GPU 不可用**：确认 `torch.cuda.is_available()` 返回 True

5. **GPU 显存不足**
   - **现象**：推理或测试过程中报错 `CUDA out of memory`
   - **解决方案**：
     step 1. **查看 GPU 使用情况**：
        ```bash
        nvidia-smi
        ```
     step 2. **指定空闲 GPU**：
        ```bash
        export CUDA_VISIBLE_DEVICES=0  # 指定使用卡 0
        ```
     step 3. **重新执行测试**

6. **通信算子测试失败**
   - **多节点环境未配置**：确认 SSH 免密登录已配置，所有节点间可互通
   - **MPI 未安装**：确认 OpenMPI 已安装且 `mpirun` 可用
   - **InfiniBand 未配置**：检查 RDMA/InfiniBand 设备是否可用
