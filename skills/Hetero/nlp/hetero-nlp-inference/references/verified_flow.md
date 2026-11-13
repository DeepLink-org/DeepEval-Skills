# 已验证流程与硬经验（skill 的依据）

本 skill 的每一步都对应 Heterogeneous-PD 工作区里**已实机跑通**的脚本
（tools/pd_e2e.py、tools/s5_push_connector.py、tools/bootstrap_vllm.py、
tools/pd_bench.py）。里程碑状态（截至 R17）：

- 三路输出逐字一致（Prefill 单机 / Decode 单机 / PD 经 proxy）
- 27 层 KV md5 逐层一致（传输 + S2 反交织适配器正确）
- Benchmark：pd TTFT 1211ms / TPOT 77.25ms；metax 79/47.19；ascend 262/100.33
  （prompt~512 tok，max_tokens=64，并发 1）
- 根因修复史：k_rope 交错序 vs 半拆分(neox)序 → kv_adapter 反交织

## 部署参数为什么是这些值（不要"优化"它们）

| 参数 | 值 | 依据 |
|---|---|---|
| `--enforce-eager --disable-hybrid-kv-cache-manager` | 必加 | connector 不声明 SupportsHMA；不穿 graph |
| `--block-size 128` | 固定 | KV 布局按 block 对齐，page_size_bytes=147456 由它反推 |
| `--max-model-len 4096 --gpu-memory-utilization 0.55` | 实测 | 双引擎同卡共存时的稳妥档 |
| `SLIME_GID_INDEX=3` | 固定 | 跨子网必须 IPv4-mapped RoCEv2 GID（M3） |
| MetaX DLSlime = build-cpu | 固定 | MACA 版 `mxkwCreateQueueBlock` ioctl 超时（M3） |
| Ascend `--privileged` | 必须 | 否则 vllm-ascend v0.23.0 看不到 NPU（Gate 0） |
| Ascend python | /usr/local/python3.12.13/bin/python3 | 镜像内解释器路径 |
| MetaX 卡 / Ascend NPU | 2 / 5 | 避开常驻占用；换卡时同步改 kv 配置无涉，仅设备号 |

## 端到端链路（一次 PD 请求发生什么）

1. 客户端 POST proxy（MetaX:8300）`/v1/completions`
2. proxy 并发地把 prompt 发给 Prefill（MetaX:8100）与 Decode（Ascend:8200）
   ——decode 先发只占住 HTTP 连接，它必须等 KV 到齐才能出首 token
3. Prefill 引擎算完 27 层，`save_kv_layer` → staging → RDMA WRITE（单边），
   TCP 控制通道发 `req_done`
4. Decode 引擎 `start_load_kv` 把 27 层从 host staging 反交织写入 NPU
   KV cache，`get_finished` 回报 `finished_recving`，请求回到调度
5. Decode 逐 token 生成，流式经 proxy 透传给客户端

## 调试开关（引擎侧环境变量）

| 变量 | 作用 |
|---|---|
| `DLSLIME_KV_DEBUG=1` | 打印每层 KV md5（P 源 / D staged / D 回读） |
| `DLSLIME_HASH_SELF=1` | 打印本引擎自算 KV 指纹（对照两引擎等价性） |
| `DLSLIME_SKIP_LOAD=1` | Decode 跳过 H2D 对照（判断注意力是否真用了传来的 KV） |

## 打通过程中修掉的坑（防止回归）

1. **`_slime_c` 找不到**：EngineCore 是子进程，`SLIME_LIB_DIR` 未必在 sys.path
   → 启动脚本显式 export `SLIME_LIB_DIR` + `PYTHONPATH`。
2. **Decode ConnectionRefused**：两端都在模型加载完才建链路，先后不定
   → connect 带超时重试（engine 内置）。
3. **第二次 `start_load_kv` 超时**：它每个 decode step 都被调用
   → `_loaded_transfers` / `_sent_transfers` 去重（connector 内置）。
4. **调度器空转、请求卡死**：vLLM 等 worker 的 `get_finished()` 上报
   `finished_recving`；必须一次性落盘并记 `_recv_done`（connector 内置）。
5. **`VLLM::EngineCore` 杀不掉**：进程名大写，`pkill -f vllm` 匹配不到
   → 清理用 `pkill -9 -i -f vllm` + 遍历 EngineCore。
6. **docker cp 静默失效**（Ascend）：→ 一律 base64 直写 + md5（pd_sync.py）。
7. **两端 KV cache 对象口径不同**：MetaX 真数据在 `kv_layer` 参数里，
   Ascend 在 `_kv_caches[layer]` 里 → connector 已按端区分，勿"统一"。
8. **k_rope 布局差异**：MetaX 交错序 vs Ascend 半拆分序
   → kv_adapter 反交织（`packed_to_split_tensor` 等），测试 24/24 覆盖。

## 已知限制（v1）

- connector 单请求同步实现，并发 > 1 不保证正确（评测并发档固定 1）。
- 无层间流水：Prefill 等 27 层全部写完才通知 Decode；TTFT 里约 77ms 是
  KV 落盘时间，属后续优化空间（见路线图 R17 分析）。
- TTFT 中 Decode 首 token 段 ~260ms 为最大头（Ascend 单步 ~100ms +
  park/unpark 调度往返），是引擎侧课题，不在部署 skill 范围。
