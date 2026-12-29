"""V3 结果图：R7 测验换代时知识对应 + 校准相对各对照的配对差。数字只从 ../results/v3_align/ 读。
用法（在 src/ 下）：~/.local/bin/uv run python figures_v3.py"""
import pandas as pd

from figures_report import COL, DARK, MID, RED, RESULTS, plt, save

P = pd.read_csv(RESULTS / "v3_align" / "配对_test.csv")
P = P[P.a == "know_q"].set_index(["direction", "b", "metric"])
ROWS = [("drop", "对只用共有字段", RED), ("reg", "对回归填补", RED), ("datacorr", "对靠数据猜对应", MID), ("shuffleq", "对打乱对应", MID)]
fig, axes = plt.subplots(2, 2, figsize=(COL, 2.7), sharey=True, gridspec_kw={"wspace": 0.75, "hspace": 0.55})
for r, (d, t) in enumerate((("o2n", "旧→新"), ("n2o", "新→旧"))):
    for c, (m, lab) in enumerate((("f1", "宏 F1 差"), ("auc", "AUC 差"))):
        ax = axes[r, c]
        for i, (b, _, col) in enumerate(ROWS):
            q = P.loc[(d, b, m)]
            ax.errorbar(q["difference"], i, xerr=[[q["difference"] - q.ci_low], [q.ci_high - q["difference"]]], fmt="o", color=col, ms=3.5, capsize=1.5, lw=1,
                        mfc=col if q["成立"] else "white")
            ax.annotate(f"{q['difference']:+.3f}\np=" + (f"{q.holm_p:.3f}" if q.holm_p < .1 else f"{q.holm_p:.2f}"), (1.03, i), xycoords=("axes fraction", "data"),
                        va="center", fontsize=5.5, color=DARK, annotation_clip=False, linespacing=.95)
        ax.axvline(0, color=DARK, lw=.6, ls="--"); ax.grid(axis="x"); ax.set_title(t, fontsize=7.5)
        ax.set_yticks(range(4), [x[1] for x in ROWS]); ax.set_ylim(3.5, -.5)
        if r:
            ax.set_xlabel(lab)
save(fig, "R7_测验换代配对差")
