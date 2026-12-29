"""附件「实验记录报告」用的数据检查、图和表。数字全部从结果文件读或在这里重新算，不手填。

  datacheck  重新算数据概况：各划分类别数、每个临床 / 生物字段的缺失率、MRI 与临床字段单独 / 合并的
             逻辑回归验证 AUC、MRI 64 维两两相关 → ../results/data_check/
  figs       A1 数据概览、A2 知识库二部图、A3 实体激活热图、A4 调参曲线、A5 学到的柔性参数 → ../report/图/
  tables     知识库逐字段对照、各阶段指标汇总、事先登记的配对比较 → ../report/附件/表/*.tex
  md         把作业 README 里各阶段的过程表（调参读数等）原样转成 LaTeX → ../report/附件/表/md_*.tex

用法（在 src/ 下）：~/.local/bin/uv run python appendix.py datacheck figs tables md
"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATA, RESULTS, SEEDS, SPLITS, TASK, load_inputs, metrics  # noqa: E402
from figures import C, GRAY, INK2, S, G, save  # noqa: E402  (同一套字体、配色)

CHECK = RESULTS / "data_check"
TAB = TASK / "report" / "附件" / "表"
DS = ("NACC", "ADNI")
CLS = ("NC", "MCI", "痴呆")
KB_FINAL = "llm_full_Qwen3.5-9B-verified-guarded"


# ---------------------------------------------------------------- 数据检查
def datacheck():
    CHECK.mkdir(parents=True, exist_ok=True)
    for d in DS:
        data, names, modality = load_inputs(d)
        meta = json.loads((DATA / "prior" / d / "meta.json").read_text())
        pz = np.load(DATA / "prior" / d / "prior.npz")
        out = {"dataset": d, "n": {}, "class_counts": {}}
        for s in SPLITS:
            y = data[s]["y"]
            out["n"][s] = int(len(y))
            out["class_counts"][s] = np.bincount(y, minlength=3).tolist()
        out["patients_overlap"] = int(len(set(data["train"]["patient"]) & set(data["test"]["patient"]))
                                      + len(set(data["train"]["patient"]) & set(data["val"]["patient"])))
        miss = np.concatenate([pz[f"miss_{s}"] for s in SPLITS])
        mod = {n: m for n, m in zip(names, modality)}
        rate = pd.DataFrame({"field": meta["clinical"], "modality": [mod[f] for f in meta["clinical"]],
                             "missing_rate": miss.mean(0)})
        rate.to_csv(CHECK / f"{d}_缺失率.csv", index=False)
        out["n_fields"] = {"ehr": int((rate.modality == "ehr").sum()), "bio": int((rate.modality == "bio").sum()),
                           "mri": int(sum(m == "mri" for m in modality))}
        out["fields_with_missing"] = int((rate.missing_rate > 0).sum())
        out["fields_missing_gt50"] = int((rate.missing_rate > 0.5).sum())
        mri = [j for j, m in enumerate(modality) if m == "mri"]
        clin = [j for j, m in enumerate(modality) if m != "mri"]
        probe = {}
        for key, cols in (("mri", mri), ("clinical", clin), ("all", mri + clin)):
            lr = LogisticRegression(max_iter=5000).fit(data["train"]["x"][:, cols], data["train"]["y"])
            probe[key] = metrics(data["val"]["y"], lr.predict_proba(data["val"]["x"][:, cols]))["auc"]
        out["lr_val_auc"] = probe
        r = np.corrcoef(data["train"]["x"][:, mri].T)
        out["mri_abs_r_median"] = float(np.median(np.abs(r[np.triu_indices(len(mri), 1)])))
        cnn = json.loads((DATA / "mri" / f"{d}_cnn_info.json").read_text())
        out["mri_cnn"] = {"auc_val_fold_avg": cnn["auc_val_fold_avg"], "auc_oof_train": cnn["auc_oof_train"]}
        (CHECK / f"{d}_概况.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(d, json.dumps(out, ensure_ascii=False))


# ---------------------------------------------------------------- 图
def _group(f, m=None):
    """按字段名分组（仓库的 EHR / BIO 划分不按含义：BIO 里其实是 apoe 和各量表）。"""
    for p, g in (("his_", "病史"), ("npiq_", "NPI-Q"), ("faq_", "FAQ")):
        if f.startswith(p):
            return g
    if f in ("age", "gender", "education", "hispanic", "race", "apoe"):
        return "人口学 / apoe"
    return "认知测验"


def a1_data():
    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 1.25, 1.0], hspace=0.75, wspace=0.28)
    groups = ["认知测验", "NPI-Q", "FAQ", "病史", "人口学 / apoe"]
    gcol = dict(zip(groups, C + [GRAY]))
    for k, d in enumerate(DS):
        info = json.loads((CHECK / f"{d}_概况.json").read_text())
        ax = fig.add_subplot(gs[0, k])
        left = np.zeros(3)
        cc = np.array([info["class_counts"][s] for s in SPLITS])
        for c in range(3):
            ax.barh(range(3), cc[:, c], left=left, color=C[c], height=0.6, label=CLS[c])
            for i in range(3):
                if cc[i, c] / cc.sum(1).max() > 0.07:
                    ax.text(left[i] + cc[i, c] / 2, i, str(cc[i, c]), ha="center", va="center", fontsize=7, color="white")
            left += cc[:, c]
        ax.set_yticks(range(3), ["训练", "验证", "测试"])
        ax.invert_yaxis()
        ax.set_title(f"{d}：各划分的记录数与类别", fontsize=9)
        if k == 1:
            ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower right")
        ax = fig.add_subplot(gs[1, k])
        rate = pd.read_csv(CHECK / f"{d}_缺失率.csv")
        rate["group"] = [_group(f, m) for f, m in zip(rate.field, rate.modality)]
        rate = rate.sort_values("missing_rate", ascending=False).reset_index(drop=True)
        ax.bar(range(len(rate)), rate.missing_rate, color=[gcol[g] for g in rate.group], width=0.85)
        ax.axhline(0.5, color=INK2, lw=0.6, ls="--")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-1, len(rate))
        ax.set_xticks([])
        ax.set_ylabel("缺失率（全部记录）")
        ax.set_title(f"{d}：{len(rate)} 个非 MRI 字段按缺失率排序\n{info['fields_with_missing']} 个有缺失，"
                     f"{info['fields_missing_gt50']} 个 > 50%", fontsize=8.5)
        if k == 1:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color=gcol[g], label=g) for g in groups if g in set(rate.group)],
                      fontsize=6.5, frameon=False, loc="upper right")
    ax = fig.add_subplot(gs[2, :])
    labels = ["只用 MRI 随机投影（64 维）", "只用临床表字段", "全部输入", "MRI 3D CNN（5 折平均）"]
    w = 0.36
    for k, d in enumerate(DS):
        info = json.loads((CHECK / f"{d}_概况.json").read_text())
        vals = [info["lr_val_auc"]["mri"], info["lr_val_auc"]["clinical"], info["lr_val_auc"]["all"],
                info["mri_cnn"]["auc_val_fold_avg"]]
        xs = np.arange(4) + (k - 0.5) * w
        ax.bar(xs, vals, w, color=C[k], label=f"{d}（MRI 64 维两两 |r| 中位数 {info['mri_abs_r_median']:.2f}）")
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(4), labels, fontsize=8)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("验证集 AUC")
    ax.set_title("各模态单独的诊断信息（前三组为逻辑回归；MRI CNN 为交叉拟合的小 3D CNN）", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(fig, "A1_数据概览")


def _kb(d, prior):
    base = DATA / "prior" / d if prior == "seed" else DATA / "prior_llm" / d / prior
    meta = json.loads((base / "meta.json").read_text())
    pz = np.load(base / "prior.npz")
    return meta, pz


def a2_bipartite():
    d = "NACC"
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 9.4), gridspec_kw={"wspace": 1.25})
    for ax, (prior, title) in zip(axes, (("seed", "种子表（手写）"), (KB_FINAL, "图智能体知识库（9B，核验 + 方向约束）"))):
        meta, _ = _kb(d, prior)
        fields, fe = meta["fields"], meta["field_entity"]
        ents = list(dict.fromkeys(fe))
        yf = np.linspace(1, 0, len(fields))
        ye = {e: y for e, y in zip(ents, np.linspace(0.98, 0.02, len(ents)))}
        grp = [_group(f) for f in fields]
        gcol = dict(zip(["认知测验", "NPI-Q", "FAQ", "病史"], C))
        for f, e, y, g in zip(fields, fe, yf, grp):
            ax.plot([0, 1], [y, ye[e]], color=gcol[g], lw=0.6, alpha=0.75)
            ax.text(-0.03, y, f, ha="right", va="center", fontsize=6.3)
        for e, y in ye.items():
            ax.text(1.03, y, e if len(e) <= 34 else e[:32] + "…", ha="left", va="center", fontsize=6.3)
        ax.scatter(np.zeros(len(fields)), yf, s=4, color=INK2, zorder=3)
        ax.scatter(np.ones(len(ents)), list(ye.values()), s=8, color="#191919", zorder=3)
        ax.set_xlim(0, 1)
        ax.axis("off")
        ax.set_title(f"{title}\n{len(fields)} 个字段 → {len(ents)} 个实体", fontsize=8.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, label=g) for g, c in zip(["认知测验", "NPI-Q", "FAQ", "病史"], C)],
               ncol=4, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.06))
    save(fig, "A2_知识库二部图_NACC")


def _hard_act(meta, pz, y):
    m = pz["margin_train"]
    hit = np.nan_to_num(m) > 0
    ents = list(dict.fromkeys(meta["field_entity"]))
    fe = np.array(meta["field_entity"])
    a = np.stack([hit[:, fe == e].any(1) for e in ents], 1)
    return ents, np.stack([a[y == c].mean(0) for c in range(3)], 1)


def a3_heat():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 10.2), gridspec_kw={"height_ratios": [40, 26], "wspace": 1.45,
                                                                       "hspace": 0.16})
    for i, d in enumerate(DS):
        data, _, _ = load_inputs(d)
        y = data["train"]["y"]
        for j, (prior, title) in enumerate((("seed", "种子表"), (KB_FINAL, "图智能体知识库"))):
            ax = axes[i, j]
            meta, pz = _kb(d, prior)
            ents, r = _hard_act(meta, pz, y)
            ax.imshow(r, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for a in range(r.shape[0]):
                for b in range(3):
                    ax.text(b, a, f"{r[a, b]:.2f}", ha="center", va="center", fontsize=5,
                            color="white" if r[a, b] > 0.6 else "#191919")
            ax.set_yticks(range(len(ents)), [e if len(e) <= 30 else e[:28] + "…" for e in ents], fontsize=5.5)
            ax.set_xticks(range(3), CLS, fontsize=7)
            ax.xaxis.tick_top()
            ax.set_title(f"{d} · {title}（{len(ents)} 个实体）", fontsize=8, pad=14)
            for s in ax.spines.values():
                s.set_visible(False)
    save(fig, "A3_实体激活率热图")


def _hist_val(path, seeds=(51, 37, 67)):
    rows = []
    for s in seeds:
        f = path / f"history_seed_{s}.csv"
        if f.exists():
            h = pd.read_csv(f).dropna(subset=["val_auc"])
            rows.append(h.set_index("epoch").val_auc)
    return pd.concat(rows, axis=1).mean(axis=1) if rows else None


def a4_tune():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), gridspec_kw={"hspace": 0.5, "wspace": 0.28})
    for k, d in enumerate(DS):
        ax = axes[0, k]
        for (sub, v, lab), c in zip((("lr3e-4_mh0", "path", "路径变量图"), ("lr3e-4_mh0", "random", "同度随机图"),
                                     ("lr3e-4_none", "none", "不用图")), C):
            h = _hist_val(RESULTS / "s1_tune" / sub / d / v)
            ax.plot(h.index, h.values, marker="o", ms=3, lw=1.2, color=c, label=lab, alpha=0.85)
        ax.set_title(f"S1 · {d}（lr 3e-4，只加偏置）", fontsize=9)
        ax = axes[1, k]
        for (v, lab), c in zip((("hard", "hard"), ("soft_l1", "soft（λ=1）"), ("soft_noprior", "soft_noprior"),
                                ("noent", "noent")), C):
            h = _hist_val(RESULTS / "s2a_tune" / d / v)
            ax.plot(h.index, h.values, marker="o", ms=3, lw=1.2, color=c, label=lab, alpha=0.85)
        ax.set_title(f"S2a 第一轮 · {d}（无缺失标记）", fontsize=9)
        for ax in axes[:, k]:
            ax.set_xlabel("训练轮数")
            ax.set_ylabel("验证 AUC（3 个种子均值）")
            ax.grid(True, axis="y")
            ax.legend(fontsize=7, frameon=False)
    save(fig, "A4_调参曲线")


def _seed_dicts(path, key):
    return pd.DataFrame([json.loads((path / f"metrics_seed_{s}.json").read_text())[key] for s in SEEDS])


def a5_soft():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 10.0), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.95,
                                                                       "height_ratios": [61, 38], "hspace": 0.2})
    for k, d in enumerate(DS):
        p = RESULTS / "s2a_main" / d / S
        tau = _seed_dicts(p, "tau")
        conf = _seed_dicts(p, "conflict_train")
        o = tau.median().sort_values().index
        ax = axes[k, 0]
        ax.boxplot([tau[c] for c in o], orientation="horizontal", widths=0.6, showfliers=False,
                   medianprops={"color": C[1]}, boxprops={"color": INK2}, whiskerprops={"color": INK2},
                   capprops={"color": INK2})
        ax.set_yticks(range(1, len(o) + 1), o, fontsize=6)
        ax.axvline(0.3, color=GRAY, ls="--", lw=0.7)
        ax.set_xscale("log")
        if k == 1:
            ax.set_xlabel("学到的温度 τ（10 个种子，对数轴；虚线为初值 0.3）", fontsize=7.5)
        ax.set_title(f"{d} · 各字段温度", fontsize=9)
        ax = axes[k, 1]
        cm = conf.mean().sort_values()
        ax.barh(range(len(cm)), cm.values, xerr=conf[cm.index].std().values, color=C[0], height=0.7,
                error_kw={"lw": 0.6, "ecolor": INK2})
        ax.set_yticks(range(len(cm)), cm.index, fontsize=6.5)
        if k == 1:
            ax.set_xlabel("训练集 |软激活 − 知识硬激活| 均值（10 个种子 ± SD）", fontsize=7.5)
        ax.set_title(f"{d} · 知识—数据冲突（按实体）", fontsize=9)
    save(fig, "A5_柔性参数与冲突")


# ---------------------------------------------------------------- 表
NAMES = {
    "demrkg": "DemRKGL", "primekg": "PrimeKGL", "nokg": "无知识（Task4）",
    "path": "路径变量图", "random": "同度随机图", "none": "不用图",
    "pub": "pub（无缺失标记）", "pub_miss": "pub", "pub_miss_mricnn": "pub + MRI CNN",
    "hard_miss": "hard", S: "soft", "soft_noprior_plr0.03_miss": "soft\\_noprior", "noent_miss": "noent",
    f"hard_miss_P-{KB_FINAL}": "hard + LLM 库", f"{S}_P-{KB_FINAL}": "soft + LLM 库",
    f"{S}_P-llm_full": "soft + LLM 第一轮", f"{S}_P-llm_full_Qwen3.5-9B-verified": "soft + LLM 只核验",
    f"{S}_P-llm_full_Qwen3.5-4B": "soft + 4B 第一轮", f"{S}_P-llm_full_Qwen3.5-2B": "soft + 2B 第一轮",
    f"{S}_P-llm_compact_Qwen3.5-9B-verified-guarded": "soft + LLM 去冗余",
    f"{S}_P-llm_rule_Qwen3.5-9B-verified-guarded": "soft + LLM 规则 / 种子锚点",
    f"{S}_P-{KB_FINAL}_etext": "soft + LLM 库 + 文本嵌入", f"{S}_etext": "soft + 文本嵌入",
    "demrkg_shuffled": "DemRKGL（实体向量打乱）", "demrkg_random": "DemRKGL（实体向量随机）",
    f"{S}_P-llm_rule": "soft + LLM 第一轮规则 / 种子锚点", "hard_miss_P-llm_full": "hard + LLM 第一轮",
    "lr": "LR", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM",
    "lr_miss": "LR + 缺失", "rf_miss": "RF + 缺失", "xgb_miss": "XGBoost + 缺失", "lgbm_miss": "LightGBM + 缺失",
}
STAGES = [("s1_main_A", 10, "S1 主结果（全量）"), ("s2a_main", 10, "S2a 主结果（全量）"),
          ("s2a_low/f0.1", 100, "少量数据 10\\%"), ("s2a_low/f0.25", 40, "少量数据 25\\%"),
          ("s2a_low/f0.5", 20, "少量数据 50\\%"), ("s2b_main", 10, "S2b（全量）"), ("s2b_low/f0.1", 100, "S2b（10\\%）"),
          ("s3_base", 0, "S3 横向（全量）"), ("s3_base_low/f0.1", 0, "S3 横向（10\\%）")]


T4 = {"demrkg", "primekg", "nokg", "demrkg_shuffled", "demrkg_random"}


def _n(v):
    v = v.split("@")[0]
    return NAMES.get(v, v.replace("_", "\\_"))


def _p(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _tex_escape(s):
    return str(s).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#")


def t_summary():
    out = []
    for tag, ep, title in STAGES:
        t = pd.read_csv(RESULTS / tag / "_汇总" / f"指标汇总_ep{ep}.csv")
        t = t[t.split == "test"]
        if tag.startswith("s3_base"):
            t = t[t.variant.str.endswith("@0")]   # 本项目方案的结果在 S2a / S2b 表里
        if tag != "s1_main_A":                    # Task4 基线（全量）只在第一张表列一次
            t = t[~t.variant.isin(T4)]
        out.append(f"\\midrule\\multicolumn{{6}}{{l}}{{\\textbf{{{title}}}}}\\\\")
        for _, r in t.iterrows():
            cells = [f"{r[f'{m}_mean']:.3f} $\\pm$ {r[f'{m}_sd']:.3f}" for m in ("accuracy", "f1", "precision", "auc")]
            out.append(f"{r.dataset} & {_n(r.variant)} & " + " & ".join(cells) + "\\\\")
    (TAB / "指标汇总.tex").write_text("\n".join(out) + "\n")


def t_pairs():
    out = []
    for tag, ep, title in STAGES:
        p = pd.read_csv(RESULTS / tag / "_汇总" / f"配对统计_ep{ep}.csv")
        if "low" in tag:
            p = p[p.baseline != "demrkg"]          # 10% 模型对全量 DemRKGL 的比较没有意义，不列
        p = p[p.metric.isin(["auc", "f1"])]
        out.append(f"\\midrule\\multicolumn{{8}}{{l}}{{\\textbf{{{title}}}}}\\\\")
        keys = p[["proposed", "baseline", "dataset", "metric"]].drop_duplicates()
        for _, k in keys.iterrows():
            q = p[(p.proposed == k.proposed) & (p.baseline == k.baseline) & (p.dataset == k.dataset) & (p.metric == k.metric)]
            te, va = q[q.split == "test"], q[q.split == "val"]
            if te.empty:
                continue
            te = te.iloc[0]
            vs = f"{va.iloc[0].patient_diff:+.4f} / {_p(va.iloc[0].holm_p)}" if not va.empty else "—"
            out.append(f"{_n(k.proposed)} − {_n(k.baseline)} & {k.dataset} & {k.metric.upper()} & "
                       f"{te.patient_diff:+.4f} & [{te.ci_low:+.4f}, {te.ci_high:+.4f}] & {_p(te.holm_p)} & "
                       f"{int(te.wins)}:{int(te.losses)} & {vs}\\\\")
    (TAB / "配对统计.tex").write_text("\n".join(out) + "\n")


def t_kb():
    dirz = {"higher_worse": "高差", "lower_worse": "低差"}
    for d in DS:
        c = pd.read_csv(DATA / "kb" / "对比_Qwen3.5-9B-verified-guarded.csv")
        c = c[c.dataset == d]
        first = pd.read_csv(DATA / "kb" / "对比_Qwen3.5-9B.csv")
        first = first[first.dataset == d].set_index("field")
        rows = []
        for _, r in c.iterrows():
            sc = f"{r.seed_cutoff:g}" + ("(z)" if r.seed_kind == "norm" else "")
            flip = "†" if first.loc[r.field, "llm_direction"] != r.llm_direction else ""
            rows.append(" & ".join([_tex_escape(r.field), _tex_escape(r.seed_entity), dirz[r.seed_direction], sc,
                                    _tex_escape(r.llm_anchor), dirz[r.llm_direction] + flip, f"{r.llm_cutoff:g}",
                                    f"{r.llm_confidence:.2f}"]) + "\\\\")
        (TAB / f"知识库_{d}.tex").write_text("\n".join(rows) + "\n")


def tables():
    TAB.mkdir(parents=True, exist_ok=True)
    t_summary()
    t_pairs()
    t_kb()
    print("tables written to", TAB)


def figs():
    a1_data()
    a2_bipartite()
    a3_heat()
    a4_tune()
    a5_soft()


# ---------------------------------------------------------------- README 里的过程表 → LaTeX（不手抄数字）
def _md_cell(c):
    import re
    c = c.strip().replace("\\|", "|")
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return f"@@{len(codes) - 1}@@"
    c = re.sub(r"`([^`]*)`", keep, c)
    c = c.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("±", "$\\pm$"), ("−", "$-$")):
        c = c.replace(a, b)
    c = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", c)
    for i, k in enumerate(codes):
        c = c.replace(f"@@{i}@@", "\\texttt{" + k.replace("_", "\\_").replace("%", "\\%") + "}")
    return c


def md_tables():
    lines = (TASK / "README.md").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("## 可行性核对"))
    end = next(i for i, l in enumerate(lines) if l.startswith("## 进度记录"))
    i, k, index = start, 0, []
    while i < end:
        if lines[i].startswith("|") and i + 1 < end and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            j = i
            while j < end and lines[j].startswith("|"):
                j += 1
            rows = [[_md_cell(c) for c in l.strip().strip("|").split(" | ")] for l in lines[i:j] if l != lines[i + 1]]
            n = len(rows[0])
            spec = "l" + ">{\\centering\\arraybackslash}X" * (n - 1)
            body = [" & ".join(r) + "\\\\" for r in rows[1:]]
            tex = (f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}\n\\toprule\n" + " & ".join(rows[0]) + "\\\\\n\\midrule\n"
                   + "\n".join(body) + "\n\\bottomrule\n\\end{tabularx}\n")
            (TAB / f"md_{k:02d}.tex").write_text(tex)
            index.append(f"md_{k:02d}: line {i + 1}: {lines[i][:90]}")
            k += 1
            i = j
        else:
            i += 1
    print("\n".join(index))


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        {"datacheck": datacheck, "figs": figs, "tables": tables, "md": md_tables}[cmd]()
