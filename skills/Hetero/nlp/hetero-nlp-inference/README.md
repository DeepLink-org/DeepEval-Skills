# hetero-nlp-inference

MetaX C500 (Prefill) + Ascend 910B (Decode) 异构 PD 混推的部署与推理评测技能。

- 入口文档：[SKILL.md](SKILL.md)
- 双机拓扑/凭据：[references/hosts.md](references/hosts.md)
- 已验证流程与硬经验：[references/verified_flow.md](references/verified_flow.md)
- 脚本（控制节点执行）：`scripts/pd_{common,bootstrap,sync,serve,bench,calc}.py`
- 评测声明：`benchmark_specs/pd_serving.yaml`、`serving_profiles/pd_dsv2lite.yaml`

快速开始（控制节点，双机可达时）：

```bash
cd scripts
python pd_sync.py                      # 推 connector+proxy 到两端容器
python pd_serve.py --start             # 起两端引擎 + proxy
python pd_serve.py --request           # 冒烟
python pd_bench.py --mode pd,metax,ascend --prompt-len 512 --max-tokens 64
WORKLOAD_FINGERPRINT=<fp> python pd_calc.py --bench <上一步产物>
python pd_serve.py --stop
```

容器缺失/重建时先跑 `python pd_bootstrap.py both`。

离线自测（不接触双机）：`python tests/test_pd_skill.py`
