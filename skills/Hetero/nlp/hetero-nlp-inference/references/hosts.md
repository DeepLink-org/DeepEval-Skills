# 双机拓扑与凭据

> 凭据沿用 Heterogeneous-PD 工作区 `SSH_Info` 的记录。生产环境请用环境变量注入，
> 不要把密码写进新的脚本或文档。

## MetaX C500（muxi，Prefill 端）

| 项 | 值 |
|---|---|
| 管理 IP | 10.201.6.5:22 |
| 用户 | ailab / ailab@888 |
| 架构 | x86_64，Ubuntu 22.04 |
| PD 容器 | `vllm-pd-metax`（host 网络，/data/hetero-pd → /work） |
| 镜像 | vllm-metax:0.20.0-maca.ai3.7.0.107-torch2.8-py312（-ubuntu22.04-amd64） |
| 设备 | /dev/mxcd、/dev/dri、/dev/infiniband |
| 引擎端口 | 8100（Prefill）、8300（proxy） |
| RDMA 网卡 | mlx5_bond_0 |

## Ascend 910B（huawei，Decode 端）

| 项 | 值 |
|---|---|
| 管理 IP | 10.201.20.24:22 |
| 用户 | root / Ailab@20260825 |
| 架构 | aarch64，ctyunos 23.01 |
| PD 容器 | `vllm-pd-ascend`（host 网络，--privileged，/mnt/data01/hetero-pd → /work） |
| 镜像 | quay.nju.edu.cn/ascend/vllm-ascend:v0.23.0 |
| 设备 | /dev/davinci0-7、davinci_manager、devmm_svm、hisi_hdc（privileged 同时放开 RDMA） |
| 引擎端口 | 8200（Decode） |
| RDMA 网卡 | mlx5_0 |

## 控制节点

- 默认 jinglu_root（login 节点）：python3 + paramiko 可用，能直连双机 22 端口。
- 双机凭据注入：`PD_MUX_PASSWORD` / `PD_ASC_PASSWORD`（默认值即上表，便于开箱即用）。
- 注意：10.201 网段与登录机之间曾出现整段不可达（2026-10-23 观测，ping/traceroute
  均断在第 5 跳后）；排查顺序：ping → `/dev/tcp/IP/22` → traceroute，
  网络恢复前所有实机步骤都无法执行。

## 容器内固定路径（两端一致）

| 容器路径 | 内容 |
|---|---|
| /work/vllm-dlslime-pd | connector + proxy（pd_sync.py 的落点） |
| /work/dlslime-pd | DLSlime 源码 + build-cpu / build-ascend |
| /work/DeepSeek-V2-Lite-Chat | 模型权重 |
| /tmp/pd_prefill.log / pd_decode.log / pd_proxy.log | 运行日志 |
