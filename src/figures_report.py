"""LaTeX 模板版报告（report/报告.tex）用的结果图：按栏宽出图，本文方法红、基线灰、LLM 诊断深蓝。

数据读取沿用 figures.py（数字都来自 ../results 与 ../data/kb），只换画法；已提交版用的 F1–F4 不动。
用法（在 src/ 下）：~/.local/bin/uv run python figures_report.py → ../report/图/R1–R4*.pdf
"""
import json

import numpy as np
import pandas as pd

import figures as F
from figures import DATA, G, RESULTS, S, pairs, per_seed_auc, plt, summ

RED, PINK, NAVY = "#c0392b", "#e59a8f", "#1f4172"
DARK, MID, LIGHT, INK = "#4d5359", "#858b92", "#b5bac0", "#1c1e21"
plt.rcParams.update({"font.sans-serif": ["Heiti TC", "STHeiti"], "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
COL, FULL = 3.3, 6.85      # 双栏版式的单栏宽、通栏宽（英寸）


def save(fig, name):
    fig.savefig(F.OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("written", name)


def r1_forest():
    p = pairs("s3_base", 0)
    p = p[(p.baseline == "demrkg") & (p.split == "test") & (p.metric == "auc")]
    rows = [("本文：柔性嵌入 + 图智能体知识库", f"{G}@10", RED), ("本文：柔性嵌入 + 种子知识", f"{S}@10", RED),
            ("本文模型去掉知识（noent）", "noent_miss@10", PINK), ("随机森林 + 缺失标记", "rf_miss@0", MID),
            ("LightGBM + 缺失标记", "lgbm_miss@0", MID), ("XGBoost + 缺失标记", "xgb_miss@0", MID), ("逻辑回归 + 缺失标记", "lr_miss@0", MID)]
    diag = pd.read_csv(RESULTS / "s2b_llm_diag" / "LLM直接诊断.csv")
    pv = lambda x: "p<0.001" if x < 0.001 else (f"p={x:.3f}" if x < 0.01 else f"p={x:.2f}")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.35), sharey=True, gridspec_kw={"wspace": 0.42})
    for ax, d in zip(axes, ("NACC", "ADNI")):
        items = []
        for lab, v, col in rows:
            r = p[(p.proposed == v) & (p.dataset == d)].iloc[0]
            items.append((lab, r.patient_diff, r.ci_low, r.ci_high, r.holm_p, col, "o"))
        r = diag[(diag.model == "Qwen3.5-9B") & (diag.dataset == d) & (diag.split == "test")].iloc[0]
        items.append(("LLM 零样本诊断（Qwen3.5-9B）", r.auc_vs_demrkg, r.auc_ci_low, r.auc_ci_high, r.auc_p, NAVY, "s"))
        for i, (_, m, lo, hi, q, col, mk) in enumerate(items):
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=4.2, capsize=2, lw=1.2)
            ax.annotate(f"{m:+.3f}  {pv(q)}", (1.02, i), xycoords=("axes fraction", "data"), va="center", fontsize=6.8, color=DARK, annotation_clip=False)
        ax.axvline(0, color=DARK, lw=0.7, ls="--")
        ax.set_xlim(-0.13, 0.06)
        ax.set_title(d)
        ax.set_xlabel("对 DemRKGL 的测试 AUC 差")
        ax.set_yticks(range(len(items)), [x[0] for x in items])
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    save(fig, "R1_横向对比森林图")


def r2_lowdata():
    fr = [(0.1, "s2a_low/f0.1", 100), (0.25, "s2a_low/f0.25", 40), (0.5, "s2a_low/f0.5", 20), (1.0, "s2a_main", 10)]
    series = [("柔性 soft", S, RED, "o", "-"), ("只用分组 soft_noprior", "soft_noprior_plr0.03_miss", PINK, "^", "-"),
              ("硬阈值 hard", "hard_miss", DARK, "s", "-"), ("无知识 noent", "noent_miss", MID, "D", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), gridspec_kw={"wspace": 0.3})
    for ax, d in zip(axes, ("NACC", "ADNI")):
        for k, (lab, v, col, mk, ls) in enumerate(series):
            ms = [per_seed_auc(t, e, d, v) for _, t, e in fr]
            x = np.array([f for f, _, _ in fr]) * (1 + (k - 1.5) * 0.05)
            ax.errorbar(x, [m for m, _ in ms], yerr=[s for _, s in ms], color=col, marker=mk, ms=3, lw=1.1, elinewidth=0.7, capsize=1.5, ls=ls, label=lab)
        gb = [per_seed_auc(t, 0, d, "lgbm_miss@0") for t in ("s3_base_low/f0.1", "s3_base")]
        ax.plot([0.1, 1.0], [m for m, _ in gb], color=LIGHT, ls="--", marker="x", ms=4, lw=1.1, label="LightGBM + 缺失标记")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1.0], ["10%", "25%", "50%", "全量"])
        ax.minorticks_off()
        ax.set_title(d)
        ax.set_xlabel("训练集比例")
        ax.grid(axis="y")
    axes[0].set_ylabel("测试 AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, columnspacing=1.2, handlelength=1.8, labelspacing=0.3)
    save(fig, "R2_少量数据曲线")


def r3_kb():
    kbs = [("2B", "Qwen3.5-2B", f"{S}_P-llm_full_Qwen3.5-2B"), ("4B", "Qwen3.5-4B", f"{S}_P-llm_full_Qwen3.5-4B"),
           ("9B", "Qwen3.5-9B", f"{S}_P-llm_full"), ("9B\n+核验", "Qwen3.5-9B-verified", f"{S}_P-llm_full_Qwen3.5-9B-verified"),
           ("9B\n+核验+约束", "Qwen3.5-9B-verified-guarded", G)]
    x = np.arange(len(kbs))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 3.3), sharex=True, gridspec_kw={"hspace": 0.32})
    t = [pd.read_csv(DATA / "kb" / f"对比_{m}.csv") for _, m, _ in kbs]
    dirs = [(k.seed_direction == k.llm_direction).mean() * 100 for k in t]
    anc = [(k.seed_entity == k.llm_anchor).mean() * 100 for k in t]
    for off, vals, col, lab in ((-0.19, dirs, RED, "方向与手写规则一致"), (0.19, anc, LIGHT, "锚点与种子表相同")):
        a1.bar(x + off, vals, 0.36, color=col, label=lab)
        for i, v in enumerate(vals):
            a1.text(i + off, v + 2, f"{v:.0f}", ha="center", fontsize=6.8, color=INK)
    a1.set_ylim(0, 112)
    a1.set_ylabel("占 99 个字段的 %")
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, columnspacing=1.2, handlelength=1.2)
    for tag, ep, lab, col, mk in (("s2b_main", 10, "全量数据", RED, "o"), ("s2b_low/f0.1", 100, "10% 数据", DARK, "s")):
        ms = [per_seed_auc(tag, ep, "NACC", v) for _, _, v in kbs]
        a2.errorbar(x, [m for m, _ in ms], yerr=[s for _, s in ms], fmt=mk, color=col, ms=3.6, capsize=2, lw=1.1)
        ref = per_seed_auc(tag, ep, "NACC", S)[0]
        a2.axhline(ref, color=col, lw=0.7, ls="--")
        a2.text(len(kbs) - 0.45, ref, f"{lab}\n手写 {ref:.3f}", fontsize=6.8, color=col, va="center", ha="left")
    a2.set_xticks(x, [k for k, _, _ in kbs])
    a2.set_xlim(-0.5, len(kbs) - 0.5)
    a2.set_ylabel("NACC 测试 AUC")
    a2.grid(axis="y")
    save(fig, "R3_知识库质量与下游")


def r4_bubble():
    cost = json.loads((DATA / "kb" / "llm_cost.json").read_text())
    s3 = summ("s3_base", 0)
    s3 = s3[(s3.split == "test") & (s3.dataset == "NACC")].set_index("variant").auc_mean
    sm = summ("s2b_main", 10)
    sm = sm[(sm.split == "test") & (sm.dataset == "NACC")].set_index("variant").auc_mean
    diag = pd.read_csv(RESULTS / "s2b_llm_diag" / "LLM直接诊断.csv")
    diag = diag[(diag.split == "test") & (diag.dataset == "NACC")].set_index("model").auc
    soft = json.loads((RESULTS / "s2b_main" / "NACC" / G / "metrics_seed_51.json").read_text())["params"]
    lg = json.loads((RESULTS / "s3_base" / "NACC" / "lgbm_miss" / "selection.json").read_text())["best"]
    size = lambda tok: 14 + tok / 5e3
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    kb = {"Qwen3.5-2B": f"{S}_P-llm_full_Qwen3.5-2B", "Qwen3.5-4B": f"{S}_P-llm_full_Qwen3.5-4B", "Qwen3.5-9B": G}
    for m, v in kb.items():
        c = cost[m]
        tok = sum(c[k]["input_tokens"] + c[k]["output_tokens"] for k in ("kb", "verify") if k in c)
        ax.scatter(c["params_total"] + soft, sm[v], s=size(tok), color=RED, alpha=0.6, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter(c["params_total"], diag[m], s=size(c["diag"]["input_tokens"]), color=NAVY, alpha=0.45, edgecolor="white", linewidth=0.8, zorder=2)
        ax.text(c["params_total"], diag[m], m.split("-")[1], ha="center", va="center", fontsize=6.8, color="white", zorder=4, weight="bold")
    ax.scatter(soft, sm[G], s=size(0), color=RED, marker="o", zorder=3)
    ax.scatter(lg["n_estimators"] * lg["num_leaves"] * 3, s3["lgbm_miss@0"], s=size(0), color=MID, zorder=3)
    ax.annotate("图智能体建库 + 柔性模型\n（2B / 4B / 9B）", (4e9, 0.918), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=6.8, color=RED)
    ax.annotate("柔性嵌入模型", (soft, sm[G]), xytext=(4, -9), textcoords="offset points", fontsize=6.8, color=RED)
    ax.annotate("LightGBM", (lg["n_estimators"] * lg["num_leaves"] * 3, s3["lgbm_miss@0"]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.8, color=DARK)
    ax.annotate("LLM 零样本诊断", (6e8, 0.72), ha="right", fontsize=6.8, color=NAVY)
    ax.set_xscale("log")
    ax.set_xlim(8e3, 1.2e11)
    ax.set_ylim(0.56, 1.02)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("参数量（对数坐标）")
    ax.set_ylabel("NACC 测试 AUC")
    ax.grid(axis="y")
    save(fig, "R4_工作量气泡图")


if __name__ == "__main__":
    r1_forest(); r2_lowdata(); r3_kb(); r4_bubble()
