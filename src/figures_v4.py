"""V4 结果图：R7 知识对齐在四个目标人群上的配对差；R8 各类 MRI 裁剪的组平均图。
R7 只读 ../results/；R8 需要 v4_export 的输出目录和 v4_orient 的 orient.csv（逐记录，不在项目里），只画组平均，不画个人影像。
用法（在 src/ 下）：.venv/bin/python figures_v4.py [v4_export 输出目录]"""
import sys

import numpy as np
import pandas as pd

from figures_report import COL, DARK, FULL, MID, RED, RESULTS, plt, save


def r7():
    a = pd.read_csv(RESULTS / "v3_align/配对_confirm.csv"); a = a[a.a == "know_q"]; b = pd.read_csv(RESULTS / "v4_external/配对.csv")
    P = pd.concat([a, b]).set_index(["direction", "b", "metric"])
    rows = [("drop", "对只用共有字段", RED), ("reg", "对回归填补", RED), ("datacorr", "对靠数据猜对应", MID), ("shuffleq", "对打乱对应", MID)]
    cols = [("o2n", "NACC 旧→新（1,218 人）"), ("n2o", "NACC 新→旧（919 人）"), ("ADNI", "NACC→ADNI（837 人）"), ("AIBL", "NACC→AIBL（516 人）")]
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 2.7), sharey=True, gridspec_kw={"wspace": .55, "hspace": .5})
    for r, (m, lab) in enumerate((("f1", "宏 F1 差"), ("auc", "AUC 差"))):
        for c, (d, t) in enumerate(cols):
            ax = axes[r, c]
            for i, (k, _, col) in enumerate(rows):
                q = P.loc[(d, k, m)]
                ax.errorbar(q["difference"], i, xerr=[[q["difference"] - q.ci_low], [q.ci_high - q["difference"]]], fmt="o", color=col, ms=4, capsize=2, lw=1.1, mfc=col if q["成立"] else "white")
                ax.annotate(f"{q['difference']:+.3f}\np=" + (f"{q.holm_p:.3f}" if q.holm_p < .1 else f"{q.holm_p:.2f}"), (1.03, i), xycoords=("axes fraction", "data"), va="center",
                            fontsize=5.6, color=DARK, annotation_clip=False, linespacing=.95)
            ax.axvline(0, color=DARK, lw=.7, ls="--"); ax.grid(axis="x"); ax.set_xlabel(lab); ax.set_ylim(3.5, -.5); ax.set_yticks(range(4), [x[1] for x in rows])
            ax.locator_params(axis="x", nbins=3)
            if r == 0:
                ax.set_title(t, fontsize=7.5)
    save(fig, "R7_知识对齐配对差")


def r8(src):
    R = pd.read_csv(f"{src}/orient.csv"); R = R[R.split == "train"]
    G = [("NACC\nT1", (R.ds == "NACC") & R.ok), ("NACC\n其他对比", (R.ds == "NACC") & ~R.ok), ("ADNI\nT1", (R.ds == "ADNI") & (R.kind == "强度图")), ("ADNI\n灰质分割", (R.ds == "ADNI") & (R.kind != "强度图")), ("AIBL", R.ds == "AIBL")]
    M = {d: np.load(f"{src}/{d}.npz")["mri_train"] for d in ("NACC", "ADNI", "AIBL")}
    fig, ax = plt.subplots(3, 5, figsize=(COL, 2.15), gridspec_kw={"wspace": .04, "hspace": .04})
    for j, (t, g) in enumerate(G):
        q = R[g]; mu = M[q.ds.iloc[0]][q.i.to_numpy()].astype(np.float32).mean(0)
        for i, n in enumerate(("矢状", "冠状", "横断")):
            a = np.take(mu, 32, i); a = a.T[::-1] if i < 2 else a.T[::-1]; lo, hi = np.percentile(a, [1, 99])
            ax[i, j].imshow(a, cmap="gray", vmin=lo, vmax=hi); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(n, fontsize=7)
        ax[0, j].set_title(f"{t}\n(n={len(q):,})", fontsize=6.5)
    save(fig, "R8_影像类型平均图")


if __name__ == "__main__":
    r7()
    if len(sys.argv) > 1:
        r8(sys.argv[1])
