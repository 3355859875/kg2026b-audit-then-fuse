"""V5 结果图 R9：左，预期价值与实际 AUC 增益；右，外部队列 F1 随校准方式的变化。只读 ../results/v5/。用法（在 src/ 下）：.venv/bin/python figures_v5.py"""
import numpy as np
import pandas as pd

from figures_report import COL, DARK, FULL, INK, LIGHT, MID, NAVY, PINK, RED, RESULTS, plt, save

D = pd.read_csv(RESULTS / "v5/dose_NACC.csv"); C = pd.read_csv(RESULTS / "v5/收益预测_final.csv"); A = pd.read_csv(RESULTS / "v5/指标_final.csv").set_index(["target", "arm"])
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.25), gridspec_kw={"width_ratios": [1.35, 1], "wspace": .42})
x = np.array([0, .31]); a.plot(x, .863 * x - .009, color=DARK, lw=1, ls="--", zorder=1)
a.scatter(D.src_auc_full - D.src_auc_drop, D.auc_know - D.auc_reg, s=13, color=LIGHT, label="NACC 新旧两代（拟合直线用）", zorder=2)
for t, n, c, m in (("ADNI", "NACC→ADNI", RED, "o"), ("AIBL", "NACC→AIBL", RED, "s"), ("rADNI", "ADNI→NACC", NAVY, "o"), ("rAIBL", "AIBL→NACC", NAVY, "s")):
    q = C[C.target == t]; a.errorbar(q.voi_auc, q.gain, yerr=[q.gain - q.lo, q.hi - q.gain], fmt=m, ms=3.8, color=c, lw=.7, label=n, zorder=3)
a.set_xlabel("预期价值：来源人群上，加上测验后折外 AUC 的增加"); a.set_ylabel("换人群后的实际 AUC 增益"); a.grid(alpha=.4); a.axhline(0, color=DARK, lw=.6); a.legend(loc="upper left", handletextpad=.3, labelspacing=.25)
arms = [("drop", "drop_mix", "只用共有字段", MID), ("reg", "reg_mix", "回归填补", MID), ("guess_plain", "guess_mix", "靠数据猜对应", MID), ("know_plain", "know_mix", "知识对应（本文）", RED)]
for j, t in enumerate(("ADNI", "AIBL")):
    for i, (p, q, n, c) in enumerate(arms):
        y = -(j * 4.9 + i); u, v = A.loc[(t, p), "f1"], A.loc[(t, q), "f1"]; b.annotate("", (v, y), (u, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=7)); b.plot(u, y, "o", ms=4, mfc="white", mec=c); b.text(max(u, v) + .02, y, f"{u:.3f}→{v:.3f}", va="center", fontsize=6.3, color=INK)
    b.text(.235, -(j * 4.9) + .75, t, fontsize=7.5, fontweight="bold", va="center")
b.set_yticks([-(j * 4.9 + i) for j in range(2) for i in range(4)], [r[2] for r in arms] * 2); b.set_xlim(.23, .93); b.set_ylim(-8.6, 1.3); b.set_xlabel("宏 F1：不考虑构成（圆圈）→ 考虑构成（箭头）"); b.grid(axis="x", alpha=.4)
save(fig, "R9_收益预测与构成校准")
