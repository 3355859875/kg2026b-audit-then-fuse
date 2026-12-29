"""S3 结果图（报告用，PDF 矢量）。所有数字都从 ../results 与 ../data/kb 的结果文件读，不手填。

F1 横向森林图：各方法对 DemRKGL 的测试 AUC 病人级配对差（95% CI），NACC / ADNI 两栏
F2 少量数据曲线：训练集比例 vs 测试 AUC（10 个种子均值 ± 标准差）
F3 知识库质量 vs 下游：方向一致率、锚点相同率（左），10% NACC 下游测试 AUC（右）
F4 工作量气泡图：参数量（对数）× NACC 测试 AUC，气泡面积 = LLM token 消耗，标注运行时间与硬件

用法（在 src/ 下）：~/.local/bin/uv run python figures.py → ../report/图/F*.pdf
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATA, RESULTS, TASK  # noqa: E402

OUT = TASK / "report" / "图"
plt.rcParams.update({"font.sans-serif": ["Heiti TC", "STHeiti", "Hiragino Sans GB", "Arial Unicode MS"],
                     "axes.unicode_minus": False, "pdf.fonttype": 42, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444",
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # 参考调色板前 4 槽（固定顺序）
INK, INK2, GRAY = "#191919", "#666666", "#9a9a9a"
S = "soft_l1_plr0.03_miss"
G = f"{S}_P-llm_full_Qwen3.5-9B-verified-guarded"


def summ(tag, ep):
    return pd.read_csv(RESULTS / tag / "_汇总" / f"指标汇总_ep{ep}.csv")


def pairs(tag, ep):
    return pd.read_csv(RESULTS / tag / "_汇总" / f"配对统计_ep{ep}.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("written", name)


def f1_forest():
    p = pairs("s3_base", 0)
    p = p[(p.baseline == "demrkg") & (p.split == "test") & (p.metric == "auc")]
    rows = [("LR + 缺失标记", "lr_miss@0"), ("随机森林 + 缺失标记", "rf_miss@0"), ("XGBoost + 缺失标记", "xgb_miss@0"),
            ("LightGBM + 缺失标记", "lgbm_miss@0"), ("无知识（本模型，noent）", "noent_miss@10"),
            ("柔性嵌入 + 种子知识（S2a）", f"{S}@10"), ("柔性嵌入 + LLM 知识库（S2b）", f"{G}@10")]
    diag = pd.read_csv(RESULTS / "s2b_llm_diag" / "LLM直接诊断.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True, gridspec_kw={"wspace": 0.42})
    pv = lambda x: "p<0.001" if x < 0.001 else (f"p={x:.3f}" if x < 0.01 else f"p={x:.2f}")
    for ax, d in zip(axes, ("NACC", "ADNI")):
        labels, ys = [], []
        for i, (lab, v) in enumerate(rows):
            r = p[(p.proposed == v) & (p.dataset == d)].iloc[0]
            ours = v.startswith(("soft", "noent"))
            col = C[0] if ours else C[1]
            ax.errorbar(r.patient_diff, i, xerr=[[r.patient_diff - r.ci_low], [r.ci_high - r.patient_diff]], fmt="o",
                        color=col, ms=5, capsize=2.5, lw=1.4)
            ax.annotate(f"{r.patient_diff:+.3f}  {pv(r.holm_p)}", (1.02, i), xycoords=("axes fraction", "data"),
                        va="center", ha="left", fontsize=6.8, color=INK2, annotation_clip=False)
            labels.append(lab)
        r = diag[(diag.model == "Qwen3.5-9B") & (diag.dataset == d) & (diag.split == "test")].iloc[0]
        i = len(rows)
        ax.errorbar(r.auc_vs_demrkg, i, xerr=[[r.auc_vs_demrkg - r.auc_ci_low], [r.auc_ci_high - r.auc_vs_demrkg]], fmt="s",
                    color=C[2], ms=5, capsize=2.5, lw=1.4)
        ax.annotate(f"{r.auc_vs_demrkg:+.3f}  {pv(r.auc_p)}", (1.02, i), xycoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=6.8, color=INK2, annotation_clip=False)
        labels.append("LLM 零样本诊断（Qwen3.5-9B）")
        ax.axvline(0, color=GRAY, lw=0.9, ls="--")
        ax.set_xlim(-0.13, 0.06)
        ax.set_title(f"{d}（对 DemRKGL 的测试 AUC 差）", fontsize=9)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.grid(axis="x")
    axes[0].set_xlabel("配对差与 95% CI")
    axes[1].set_xlabel("配对差与 95% CI")
    fig.text(0.01, -0.10, "圆点：蓝 = 本项目模型，橙 = 表格基线；方块 = LLM 零样本诊断（单次确定性推理，p 未做 Holm）。p 为 Holm 校正后的置换检验 p 值。",
             fontsize=7, color=INK2)
    save(fig, "F1_横向对比森林图")


def per_seed_auc(tag, ep, d, v):
    t = pd.read_csv(RESULTS / tag / "_汇总" / f"逐种子指标_ep{ep}.csv")
    t = t[(t.dataset == d) & (t.variant == v) & (t.split == "test")]
    return t.auc.mean(), t.auc.std(ddof=1)


def f2_lowdata():
    fr = [(0.1, "s2a_low/f0.1", 100), (0.25, "s2a_low/f0.25", 40), (0.5, "s2a_low/f0.5", 20), (1.0, "s2a_main", 10)]
    series = [("柔性嵌入 soft", S, C[0], "o"), ("硬阈值 hard", "hard_miss", C[1], "s"),
              ("只用分组 soft_noprior", "soft_noprior_plr0.03_miss", C[2], "^"), ("无知识 noent", "noent_miss", C[3], "D")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, d in zip(axes, ("NACC", "ADNI")):
        for k, (lab, v, col, mk) in enumerate(series):
            ms = [per_seed_auc(t, e, d, v) for _, t, e in fr]
            x = np.array([f for f, _, _ in fr]) * (1 + (k - 1.5) * 0.025)
            ax.errorbar(x, [m for m, _ in ms], yerr=[s for _, s in ms], color=col, marker=mk, ms=4.5, lw=1.6, capsize=2,
                        label=lab)
        gb = [per_seed_auc(t, 0, d, "lgbm_miss@0") for t in ("s3_base_low/f0.1", "s3_base")]
        ax.plot([0.1, 1.0], [m for m, _ in gb], color=GRAY, ls="--", marker="x", ms=5, lw=1.2, label="LightGBM + 缺失标记")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1.0], ["10%", "25%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_title(d, fontsize=9)
        ax.set_xlabel("训练集比例")
        ax.grid(axis="y")
    axes[0].set_ylabel("测试 AUC（10 种子均值 ± SD）")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "F2_少量数据曲线")


def f3_kbquality():
    kbs = [("2B", "Qwen3.5-2B", f"{S}_P-llm_full_Qwen3.5-2B"), ("4B", "Qwen3.5-4B", f"{S}_P-llm_full_Qwen3.5-4B"),
           ("9B", "Qwen3.5-9B", f"{S}_P-llm_full"), ("9B+核验", "Qwen3.5-9B-verified", f"{S}_P-llm_full_Qwen3.5-9B-verified"),
           ("9B+核验+约束", "Qwen3.5-9B-verified-guarded", G)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(kbs))
    dirs, anc = [], []
    for _, m, _ in kbs:
        t = pd.read_csv(DATA / "kb" / f"对比_{m}.csv")
        dirs.append((t.seed_direction == t.llm_direction).mean() * 100)
        anc.append((t.seed_entity == t.llm_anchor).mean() * 100)
    a1.bar(x - 0.19, dirs, 0.36, color=C[0], label="方向与手写规则一致")
    a1.bar(x + 0.19, anc, 0.36, color=C[1], label="锚点与种子表相同")
    for i, (dv, av) in enumerate(zip(dirs, anc)):
        a1.text(i - 0.19, dv + 1.5, f"{dv:.0f}", ha="center", fontsize=7, color=INK)
        a1.text(i + 0.19, av + 1.5, f"{av:.0f}", ha="center", fontsize=7, color=INK)
    a1.set_xticks(x, [k.replace("+", "\n+", 1) for k, _, _ in kbs], fontsize=7.2)
    a1.set_ylim(0, 128)
    a1.set_ylabel("占 99 个字段的 %")
    a1.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    a1.set_title("知识库质量", fontsize=9)
    for j, (tag, ep, lab) in enumerate((("s2b_low/f0.1", 100, "10% 数据"), ("s2b_main", 10, "全量"))):
        ms = [per_seed_auc(tag, ep, "NACC", v) for _, _, v in kbs]
        a2.errorbar(x + (j - 0.5) * 0.2, [m for m, _ in ms], yerr=[s for _, s in ms], fmt="o" if j == 0 else "s",
                    color=C[j], ms=4.5, capsize=2, lw=1.3, label=f"LLM 知识库（{lab}）")
        ref = per_seed_auc(tag, ep, "NACC", S)[0]
        a2.axhline(ref, color=C[j], lw=0.9, ls="--")
        a2.text(-0.45, ref + 0.001, f"手写知识库 {ref:.3f}", fontsize=6.8, color=INK2, va="bottom", ha="left")
    a2.set_xticks(x, [k.replace("+", "\n+", 1) for k, _, _ in kbs], fontsize=7.2)
    a2.set_xlim(-0.5, len(kbs) - 0.5)
    a2.set_ylabel("NACC 测试 AUC")
    a2.legend(fontsize=7, frameon=False, loc="center left")
    a2.set_title("下游效果（柔性嵌入模型）", fontsize=9)
    a2.grid(axis="y")
    save(fig, "F3_知识库质量与下游")


def f4_bubble():
    cost = json.loads((DATA / "kb" / "llm_cost.json").read_text())
    s3 = summ("s3_base", 0)
    s3 = s3[(s3.split == "test") & (s3.dataset == "NACC")].set_index("variant").auc_mean
    diag = pd.read_csv(RESULTS / "s2b_llm_diag" / "LLM直接诊断.csv")
    diag = diag[(diag.split == "test") & (diag.dataset == "NACC")].set_index("model").auc
    soft_params = json.loads((RESULTS / "s2b_main" / "NACC" / G / "metrics_seed_51.json").read_text())["params"]
    # 运行时间：知识库构建与核验来自服务器日志（两个数据集合计，含模型加载）；诊断来自输出文件时间戳差
    kb_sec = {"Qwen3.5-2B": 453, "Qwen3.5-4B": 505, "Qwen3.5-9B": 552}
    diag_sec = {"Qwen3.5-9B": 11 * 60 + 7, "Qwen3.5-4B": 8 * 60, "Qwen3.5-2B": 3 * 60 + 36}
    kb_auc = {"Qwen3.5-2B": f"{S}_P-llm_full_Qwen3.5-2B", "Qwen3.5-4B": f"{S}_P-llm_full_Qwen3.5-4B", "Qwen3.5-9B": G}
    sm = summ("s2b_main", 10)
    sm = sm[(sm.split == "test") & (sm.dataset == "NACC")].set_index("variant").auc_mean
    pts = []
    for m in ("Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B"):
        c = cost[m]
        tok = c["kb"]["input_tokens"] + c["kb"]["output_tokens"] + (
            c["verify"]["input_tokens"] + c["verify"]["output_tokens"] if "verify" in c else 0)
        sec = kb_sec[m] + (505 if m == "Qwen3.5-9B" else 0)
        pts.append((f"知识库构建 {m.split('-')[1]}", c["params_total"] + soft_params, sm[kb_auc[m]], tok, C[0],
                    f"{sec / 60:.0f} min·1×4090"))
        pts.append((f"零样本诊断 {m.split('-')[1]}", c["params_total"], diag[m], c["diag"]["input_tokens"], C[1],
                    f"{diag_sec[m] / 60:.0f} min·1×4090"))
    soft_sec = np.mean([json.loads(f.read_text())["seconds"] for f in (RESULTS / "s2b_main" / "NACC" / G).glob("metrics_seed_*.json")])
    lg = json.loads((RESULTS / "s3_base" / "NACC" / "lgbm_miss" / "selection.json").read_text())["best"]
    lg_leaves = lg["n_estimators"] * lg["num_leaves"] * 3          # 树数 × 每树叶数 × 类别数（上限）
    # LightGBM 用时：日志里 NACC lgbm_miss 选参 + 10 种子共 134 s，8 组参数 × 3 种子 + 10 次 = 34 次拟合
    pts.append(("柔性嵌入模型", soft_params, sm[G], 0, C[2], f"约 {soft_sec:.0f} s/种子·M4 CPU"))
    pts.append(("LightGBM", lg_leaves, s3["lgbm_miss@0"], 0, C[2], f"约 {134 / 34:.0f} s/种子·M4 CPU"))
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    off = {"知识库构建 2B": (0, 11), "知识库构建 4B": (0, 11), "知识库构建 9B": (0, 13), "零样本诊断 2B": (24, 0),
           "零样本诊断 4B": (-24, 0), "零样本诊断 9B": (26, 6), "柔性嵌入模型": (6, -10), "LightGBM": (6, 9)}
    for lab, x, y, tok, col, note in pts:
        ax.scatter(x, y, s=25 + tok / 3e3, color=col, alpha=0.55, edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy = off[lab]
        short = lab.split(" ")[-1] if lab.startswith(("知识库", "零样本")) else lab
        ax.annotate(short, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                    ha="center" if dx == 0 else ("left" if dx > 0 else "right"), va="center")
    for lab, col in (("LLM 构建知识库 + 柔性模型", C[0]), ("LLM 零样本诊断", C[1]), ("本地小模型（CPU）", C[2])):
        ax.scatter([], [], s=40, color=col, alpha=0.6, label=lab)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_xscale("log")
    ax.set_xlim(1e4, 1e11)
    ax.set_ylim(0.58, 0.96)
    ax.set_xlabel("参数量（对数；知识库构建 = LLM + 下游模型；LightGBM 为叶节点数上限）")
    ax.set_ylabel("NACC 测试 AUC")
    ax.grid(axis="y")
    ax.set_title("工作量与效果（气泡面积 ∝ LLM token 消耗；时间与硬件见表）", fontsize=9)
    save(fig, "F4_工作量气泡图")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    f2_lowdata()
    f3_kbquality()
    for f in (f1_forest, f4_bubble):
        try:
            f()
        except FileNotFoundError as e:
            print("跳过（S3 统计还没出）", f.__name__, e)
