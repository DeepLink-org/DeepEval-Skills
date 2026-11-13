#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把权威源码（vllm_dlslime_connector 包 + proxy_pd.py [+ tests]）推入两端容器。

采用 base64 直写 + 逐文件 md5 对比（s5_push_connector.py 已验证路径）。
不要用 docker cp：它在 Ascend 容器上曾静默不生效（R14 教训），
且 md5 校验逻辑会误报"无不一致"。

用法:
  python pd_sync.py                # connector + proxy
  python pd_sync.py --with-tests   # 连同 tests/ 一起推送
"""
import argparse
import base64
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pd_common as C   # noqa: E402


def md5f(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def collect_files():
    """返回 [(本地绝对路径, 容器内绝对路径)]。"""
    src = C.SOURCE_DIR
    conn = os.path.join(src, "vllm_dlslime_connector")
    if not os.path.isdir(conn):
        raise SystemExit(f"源码目录不存在: {conn}（用 PD_SOURCE_DIR 覆盖）")
    items = [(os.path.join(conn, f),
              f"{C.DIR}/vllm_dlslime_connector/{f}")
             for f in sorted(os.listdir(conn)) if f.endswith(".py")]
    proxy = os.path.join(src, "proxy_pd.py")
    if os.path.exists(proxy):
        items.append((proxy, f"{C.DIR}/proxy_pd.py"))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-tests", action="store_true",
                    help="同时推送 tests/ 自测脚本")
    args = ap.parse_args()

    items = collect_files()
    if args.with_tests:
        tdir = os.path.join(C.SOURCE_DIR, "tests")
        if os.path.isdir(tdir):
            items += [(os.path.join(tdir, f), f"{C.DIR}/tests/{f}")
                      for f in sorted(os.listdir(tdir)) if f.endswith(".py")]

    print(f"本地文件 {len(items)} 个（源: {C.SOURCE_DIR}）")
    targets = [("MUX", C.MUX, C.MUX_CONT), ("ASC", C.ASC, C.ASC_CONT)]
    fail = 0
    for tag, host, cont in targets:
        cli = C.connect(host)
        print(f"\n{'=' * 70}\n{tag} {host['hostname']} -> {cont}\n{'=' * 70}")
        for local, remote in items:
            f = os.path.basename(remote)
            b64 = base64.b64encode(open(local, "rb").read()).decode()
            script = (f"mkdir -p {os.path.dirname(remote)}\n"
                      f"echo {b64} | base64 -d > {remote}\n"
                      f"md5sum {remote}\n")
            out, _ = C.dexec(cli, cont, script, 200)
            got = out.split()[0] if out.strip() else "?"
            lm = md5f(local)
            ok = got == lm
            fail += 0 if ok else 1
            print(f"  {f:40s} local={lm[:12]} remote={got[:12]} "
                  f"{'OK' if ok else 'MISMATCH'}")
        # 清理可能过期的字节码，避免容器跑到旧实现
        C.dexec(cli, cont,
                f"rm -rf {C.DIR}/vllm_dlslime_connector/__pycache__ "
                f"{C.DIR}/tests/__pycache__ {C.DIR}/__pycache__", 120)
        cli.close()
    if fail:
        print(f"\n{fail} 个文件 md5 不一致，同步失败")
        return 1
    print("\n两端同步完成，md5 全部一致 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
