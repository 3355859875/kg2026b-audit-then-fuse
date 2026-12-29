"""V6 附表：从 ../results/v6/ 生成 ../report/附件/表/S8_*.tex。用法（在 src/ 下）：.venv/bin/python v6_tables.py"""
import pandas as pd
from common import RESULTS

O = RESULTS.parent / "report/附件/表"; A = pd.read_csv(RESULTS / "v6/指标_final.csv"); B = pd.read_csv(RESULTS / "v6/配对_final.csv"); T = {"ADNI": "NACC→ADNI", "AIBL": "NACC→AIBL", "rADNI": "ADNI→NACC", "rAIBL": "AIBL→NACC"}
L = A.set_index(["target", "setting", "arm"]); cell = lambda k: f"{L.auc[k]:.3f} / {L.f1[k]:.3f}" if k in L.index else "—"; w = lambda n, r: (O / f"S8_{n}.tex").write_text("\n".join(" & ".join(x) + r"\\" for x in r) + "\n", encoding="utf-8")
N = {"drop": "只用共有字段", "reg": "回归填补", "shuffle": "打乱功能图", "global": "不分功能，合成一个分数", "guess": "靠数据猜对应", "guess11": "靠数据猜，加一对一约束", "know": "知识对应", "bridge": "经 PrimeKG 节点两跳", "bridge_idf": "经 PrimeKG 节点两跳，特异性加权", "node": "PrimeKG 节点作坐标", "pair": "同功能测验直接顶替", "comm": "功能坐标（本文）", "exact": "有等价测验（上限）"}
w("少病人", [[T[t], N[a]] + [cell((t, f"few_{n}", a)) for n in (5, 10, 20, 40, 80, 160)] for t in T for a in ("guess", "guess11", "know")])
w("功能坐标", [[k, n, N[a]] + [cell((t, f"node_{q}_{p}", a)) for t in T] for q, k in (("3", "3 项"), ("30", "30 项")) for p, n in ((0, "不限"), (10, "10")) for a in N if a not in ("guess11", "know")])
s = lambda x: f"${x:+.3f}$"; w("配对", [[r.family.replace("：", "，"), f"{N[r.a]} − {N[r.b]}", T[r.target], r.setting.split("_")[-1].replace("0", "不限") if r.setting.endswith("_0") else "10", r.metric.upper(), s(r.difference), f"$[{r.ci_low:+.3f}, {r.ci_high:+.3f}]$", f"{r.holm_p:.4f}", "是" if r["成立"] else "否"] for _, r in B.sort_values(["family", "b", "target"], kind="stable").iterrows()])
