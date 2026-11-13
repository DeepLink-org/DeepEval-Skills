#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PD 双机容器一键引导（仅在容器缺失/重建时需要；日常部署用 pd_sync + pd_serve）。

做四件事：
  1. 检查/创建专用容器（vllm-pd-metax / vllm-pd-ascend）
  2. Gate 0 栈验证（vLLM 版本、GPU/NPU 可见性、KVConnector 注册表）
  3. 容器内编译 DLSlime（MetaX 必须 pure-CPU 版，M3 硬经验）
  4. 模型存在性检查

前提：宿主机的 <hostdir> 已挂到容器 /work，且 /work 下已有
  dlslime-pd/（DLSlime 源码）与模型目录（DeepSeek-V2-Lite-Chat）。

用法:
  python pd_bootstrap.py muxi|huawei|both [--recreate] [--image <tag>]
"""
import argparse
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pd_common as C   # noqa: E402

# MetaX 镜像：本地已验证 tag（SSH_Info 记录的完整名带 -ubuntu22.04-amd64 后缀，
# 两种写法都存在；重建前可先 docker images 确认）。
MUX_IMAGE_DEFAULT = ("cr.metax-tech.com/public-ai-release/maca/vllm-metax:"
                     "0.20.0-maca.ai3.7.0.107-torch2.8-py312-ubuntu22.04-amd64")
ASC_IMAGE_DEFAULT = "quay.nju.edu.cn/ascend/vllm-ascend:v0.23.0"

PROFILES = {
    "muxi": {
        "tag": "MUX(MetaX C500)",
        "host": None,            # 运行时取 C.MUX
        "container": None,       # 运行时取 C.MUX_CONT
        "hostdir": "/data/hetero-pd",           # 宿主目录 -> /work
        "builddir": "build-cpu",                # 必须 pure-CPU：build-maca 会 mxkwCreateQueueBlock ioctl 超时
        "cmake_flags": ("-DUSE_MACA=OFF -DUSE_CUDA=OFF -DUSE_ASCEND=OFF "
                        "-DBUILD_RDMA=ON -DBUILD_TCP=OFF "
                        "-DBUILD_ASCEND_DIRECT=OFF -DBUILD_ASCEND_STAGING=OFF "
                        "-DBUILD_NVLINK=OFF"),
        "run_extra": ("--device=/dev/dri --device=/dev/mxcd --device=/dev/infiniband "
                      "--ulimit memlock=-1 --group-add video "
                      "--security-opt seccomp=unconfined"),
        "run_vols": "",
        "image": MUX_IMAGE_DEFAULT,
        "privileged": False,
        "gpu_check": "mx-smi | head -8",
        "py": None,             # 运行时取 C.MUX_PY
    },
    "huawei": {
        "tag": "ASC(Ascend 910B)",
        "host": None,
        "container": None,
        "hostdir": "/mnt/data01/hetero-pd",
        "builddir": "build-ascend",
        "cmake_flags": ("-DUSE_ASCEND=ON -DUSE_MACA=OFF -DUSE_CUDA=OFF "
                        "-DBUILD_RDMA=ON -DBUILD_TCP=OFF "
                        "-DBUILD_ASCEND_DIRECT=OFF -DBUILD_ASCEND_STAGING=ON "
                        "-DBUILD_NVLINK=OFF"),
        "run_extra": ("--device /dev/davinci0 --device /dev/davinci1 "
                      "--device /dev/davinci2 --device /dev/davinci3 "
                      "--device /dev/davinci4 --device /dev/davinci5 "
                      "--device /dev/davinci6 --device /dev/davinci7 "
                      "--device /dev/davinci_manager --device /dev/devmm_svm "
                      "--device /dev/hisi_hdc"),
        "run_vols": ("-v /usr/local/dcmi:/usr/local/dcmi "
                     "-v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 "
                     "-v /usr/local/Ascend/driver/version.info:"
                     "/usr/local/Ascend/driver/version.info "
                     "-v /etc/ascend_install.info:/etc/ascend_install.info "
                     "-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi"),
        "image": ASC_IMAGE_DEFAULT,
        # Gate 0 硬经验：vllm-ascend v0.23.0 镜像不加 --privileged 看不到 NPU；
        # privileged 同时自动放开 RDMA 设备（rdma_cm/uverbs）。
        "privileged": True,
        "gpu_check": "npu-smi info | head -12",
        "py": None,
    },
}

VERIFY = [
    ("vllm 版本",
     "python3 -c \"import vllm;print('vllm',vllm.__version__)\" 2>&1 | tail -2"),
    ("torch 栈",
     "python3 -c \"import torch;print('torch',torch.__version__)\" 2>&1 | tail -2"),
    ("KVConnector 注册表",
     "python3 -c \"from vllm.distributed.kv_transfer.kv_connector.factory "
     "import KVConnectorFactory as F;print(sorted(F._registry.keys()))\" "
     "2>&1 | tail -3"),
    ("工作区可见",
     "ls /work | head; echo ---; ls /work/dlslime-pd 2>&1 | head -4; "
     "echo ---; ls /work/DeepSeek-V2-Lite-Chat/config.json 2>&1"),
]

BUILD_TMPL = """#!/bin/bash
set -e
cd /work/dlslime-pd
PY={py}
echo "container python: $PY ($($PY -V 2>&1))"
rm -rf {builddir}
cmake -S dlslime -B {builddir} -G Ninja \\
  -DCMAKE_BUILD_TYPE=Release \\
  -DSKBUILD_PROJECT_NAME=dlslime \\
  -DDLSLIME_INSTALL_PATH=lib \\
  -DBUILD_PYTHON=ON \\
  -DPython_EXECUTABLE=$PY \\
  {flags} 2>&1 | tail -6
ninja -C {builddir} 2>&1 | tail -6
ls -la {builddir}/lib/ | head -8
echo "--- import 测试 ---"
LD_LIBRARY_PATH=/work/dlslime-pd/{builddir}/lib:$LD_LIBRARY_PATH \\
  $PY -c "import sys;sys.path.insert(0,'/work/dlslime-pd/{builddir}/lib');\\
import _slime_c as s;print('IMPORT_OK', s.available_nic())" 2>&1 | tail -4
"""


def bootstrap(prof_key, recreate, image_override):
    p = dict(PROFILES[prof_key])
    host = C.MUX if prof_key == "muxi" else C.ASC
    cont = C.MUX_CONT if prof_key == "muxi" else C.ASC_CONT
    py = C.MUX_PY if prof_key == "muxi" else C.ASC_PY
    image = image_override or p["image"]

    print("=" * 78)
    print(f"[{p['tag']}] 容器 {cont}  image={image}")
    print(f"  hostdir={p['hostdir']} -> /work   builddir={p['builddir']}")
    print("=" * 78, flush=True)

    cli = C.connect(host)

    # 1) 镜像存在性（按 tag 后缀宽松匹配）
    out, _ = C.sh(cli, "docker images --format '{{.Repository}}:{{.Tag}}'")
    short = image.rsplit(":", 1)[1][:40]
    hits = [l for l in out.splitlines() if short in l]
    print(f"--- 镜像 ---\n" + ("\n".join(hits) if hits else "NOT_FOUND"))
    if not hits:
        print("!! 镜像不在本机，请先拉取/加载后再执行")
        cli.close()
        return 1

    # 2) 容器创建
    exists, _ = C.sh(cli, f"docker ps -a --filter name=^{cont}$ --format '{{{{.Names}}}}'")
    if exists and recreate:
        C.sh(cli, f"docker rm -f {cont}")
        exists = ""
    if not exists:
        priv = "--privileged " if p["privileged"] else ""
        run = (f"docker run -d --name {cont} --net=host --ipc=host "
               f"--shm-size=100g {priv}{p['run_extra']} {p['run_vols']} "
               f"-v {p['hostdir']}:/work {image} sleep infinity")
        out, err = C.sh(cli, run)
        print(f"--- 建容器 ---\n{out}\n{err[:400] if err else ''}")
    else:
        print(f"容器 {cont} 已存在（--recreate 可强制重建）")

    # 3) Gate 0 验证
    print(f"\n--- GPU 可见性 ---")
    o, e = C.dexec(cli, cont, f"#!/bin/bash\n{p['gpu_check']}\n", 120)
    print(o or "(empty)")
    for label, cmd in VERIFY:
        print(f"\n--- {label} ---")
        o, e = C.dexec(cli, cont, f"#!/bin/bash\n{cmd}\n", 300)
        print(o or "(empty)")

    # 4) DLSlime 编译
    print(f"\n--- 容器内编译 DLSlime（{p['builddir']}）---")
    script = BUILD_TMPL.format(py=py, builddir=p["builddir"],
                               flags=p["cmake_flags"])
    o, e = C.dexec(cli, cont, script, timeout=3600)
    print(o or "(empty)")
    if e.strip():
        print(f"[stderr] {e[:800]}")
        if "IMPORT_OK" not in o:
            cli.close()
            return 1
    cli.close()
    print(f"\n[{p['tag']}] 引导完成")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["muxi", "huawei", "both"])
    ap.add_argument("--recreate", action="store_true",
                    help="容器已存在时删除重建（会丢容器内非 /work 的改动）")
    ap.add_argument("--image", default=None)
    args = ap.parse_args()
    rc = 0
    for k in (("muxi", "huawei") if args.target == "both" else (args.target,)):
        rc = bootstrap(k, args.recreate, args.image) or rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
