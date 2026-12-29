"""V6 结果图 R10：左，靠数据猜要多少无标签病人才赶上“知识 + 10 人”；右，没有等价测验时各做法的 AUC。只读 ../results/v6/。用法（在 src/ 下）：.venv/bin/python figures_v6.py"""
import numpy as np
import pandas as pd

from figures_report import COL, DARK, FULL, INK, LIGHT, MID, NAVY, PINK, RED, RESULTS, plt, save

A = pd.read_csv(RESULTS / "v6/指标_final.csv"); N = {"ADNI": "NACC→ADNI", "rADNI": "ADNI→NACC", "AIBL": "NACC→AIBL", "rAIBL": "AIBL→NACC"}; L = A.set_index(["target", "setting", "arm"]).auc
fig = plt.figure(figsize=(FULL, 2.12)); g = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=.26); q = g[0].subgridspec(2, 2, hspace=.5, wspace=.4); ns = [5, 10, 20, 40, 80, 160]
for i, t in enumerate(N):
    a = fig.add_subplot(q[i // 2, i % 2]); k, u = ([L[t, f"few_{n}", m] for n in ns] for m in ("know", "guess11")); a.plot(ns, u, "o-", ms=2.8, lw=1, color=MID, label="靠数据猜"); a.plot(ns, k, "o-", ms=2.8, lw=1.3, color=RED, label="知识对应"); a.axhline(k[1], color=RED, lw=.6, ls=":")
    a.set_xscale("log"); a.set_xticks(ns, ns if i > 1 else []); a.minorticks_off(); a.set_title(N[t], fontsize=7, pad=2); a.grid(alpha=.4); a.margins(y=.12)
    if i > 1:
        a.set_xlabel("无标签病人数")
    if i % 2 == 0:
        a.set_ylabel("AUC")
    if i == 0:
        a.legend(fontsize=6, loc="lower right", handlelength=1.2, labelspacing=.2)
b = fig.add_subplot(g[1]); arms = [("reg", 0, "回归填补（不用知识）", LIGHT), ("guess", 10, "靠数据猜 (10 人)", MID), ("comm", 10, "功能坐标 (10 人)", PINK), ("comm", 0, "功能坐标 (人数不限)", RED), ("exact", 0, "有等价测验（上限）", DARK)]
for i, (m, n, lab, c) in enumerate(arms):
    v = [L[t, f"node_3_{n}", m] for t in N]; x = np.arange(4) + (i - 2) * .165; b.bar(x, np.array(v) - .5, .155, bottom=.5, color=c, label=lab)
b.set_xticks(range(4), [v.replace("→", "\n→") for v in N.values()], fontsize=6.8); b.set_ylim(.5, 1.0); b.set_ylabel("AUC（两边没有等价测验）"); b.grid(axis="y", alpha=.4); b.set_axisbelow(True); b.legend(fontsize=6, ncol=2, loc="upper center", columnspacing=.8, handlelength=1, labelspacing=.25)
save(fig, "R10_少病人与功能坐标")
