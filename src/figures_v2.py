"""V2 结果图：R5 融合系统的配对差（森林图）、R6 AIBL 诊断（点图）。数字只从 ../results/v2/ 读。
用法（在 src/ 下）：~/.local/bin/uv run python figures_v2.py"""
import pandas as pd

from figures_report import COL, DARK, FULL, LIGHT, MID, PINK, RED, RESULTS, plt, save

P = pd.read_csv(RESULTS / "v2" / "配对统计.csv")
S = pd.read_csv(RESULTS / "v2" / "指标汇总.csv")
P, S = P[P.split == "test"], S[S.split == "test"]


def r5():
    rows = [("demrkg", "对 DemRKGL（主判定）", RED), ("primekg", "对 PrimeKGL", RED), ("demrkg_ens5", "对 DemRKGL 五种子平均", MID),
            ("trees", "对三种树模型平均", MID), ("full_noent", "对无知识的同结构融合", PINK)]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.0), sharey=True, gridspec_kw={"wspace": 0.5, "hspace": 0.5})
    for r, (m, lab) in enumerate((("f1", "宏 F1 差"), ("auc", "AUC 差"))):
        for c, d in enumerate(("NACC", "ADNI", "AIBL")):
            ax = axes[r, c]
            for i, (b, _, col) in enumerate(rows):
                q = P[(P.a == "full") & (P.b == b) & (P.dataset == d) & (P.metric == m)].iloc[0]
                ax.errorbar(q["difference"], i, xerr=[[q["difference"] - q.ci_low], [q.ci_high - q["difference"]]], fmt="o", color=col, ms=4, capsize=2, lw=1.2,
                            mfc=col if q["成立"] else "white")
                ax.annotate(f"{q['difference']:+.3f}\np={q.holm_p:.3f}" if q.holm_p < 0.1 else f"{q['difference']:+.3f}\np={q.holm_p:.2f}", (1.03, i),
                            xycoords=("axes fraction", "data"), va="center", fontsize=5.8, color=DARK, annotation_clip=False, linespacing=0.95)
            ax.axvline(0, color=DARK, lw=0.7, ls="--")
            ax.set_yticks(range(len(rows)), [x[1] for x in rows])
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.grid(axis="x")
            ax.set_xlabel(lab)
            if r == 0:
                ax.set_title(d)
    save(fig, "R5_融合系统配对差")


def r6():
    rows = [("demrkg", "DemRKGL 原流程", DARK), ("kqc_reduce", "只删通用节点", LIGHT), ("kqc", "知识清洗（KQC 规则）", PINK), ("kqc_random", "清洗 + 随机向量", PINK),
            ("demrkg_std", "DemRKGL + 标准化", MID), ("nokg_std", "无知识 + 标准化", MID), ("kqc_std", "清洗 + 标准化", PINK), ("full", "融合系统", RED)]
    s = S[S.dataset == "AIBL"].set_index("variant")
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.1), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, m, lab in zip(axes, ("f1", "auc"), ("测试宏 F1", "测试 AUC")):
        base = s.loc["demrkg", f"{m}_mean"]
        for i, (v, _, col) in enumerate(rows):
            x, e = s.loc[v, f"{m}_mean"], s.loc[v, f"{m}_sd"]
            ax.plot([base, x], [i, i], color=col, lw=1.4, zorder=1)
            ax.errorbar(x, i, xerr=e, fmt="o", color=col, ms=4, capsize=1.5, lw=0.7)
            ax.annotate(f"{x:.3f}", (x + e, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6, color=DARK)
        ax.axvline(base, color=DARK, lw=0.6, ls="--")
        ax.set_xlabel(lab)
        ax.margins(x=0.22)
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(rows)), [x[1] for x in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    save(fig, "R6_AIBL诊断")


if __name__ == "__main__":
    r5(); r6()
