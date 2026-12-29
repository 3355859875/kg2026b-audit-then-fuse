"""V2 融合与统计：冻结 DemRKGL + 柔性嵌入（图智能体知识库）+ 树模型。权重、对照和判定见作业 README「第二版 V2」。

full = 1/2 DemRKGL + 1/4 柔性嵌入 + 1/4 树模型均值；同一种子配对；不训练，只读已有预测。
用法（在 src/ 下）：
  ~/.local/bin/uv run python v2_fusion.py run NACC     # 可按数据集并行
  ~/.local/bin/uv run python v2_fusion.py summary      # 合并、Holm、判定
"""
import sys

import numpy as np
import pandas as pd

from common import RESULTS, SEEDS, T4_RESULTS, load_inputs, metrics
from analyze_s1 import holm
from fast_paired import paired_comparison

OUT = RESULTS / "v2"
KB = "llm_full_Qwen3.5-9B-verified-guarded"
T4 = ("demrkg", "primekg", "nokg")
DIAG = ("kqc", "kqc_reduce", "kqc_random", "demrkg_std", "nokg_std", "kqc_std")
MAIN = [("full", "demrkg", "主判定"), ("full", "full_noent", "知识贡献"), ("full", "demrkg_ens5", "排除多模型平均")]
ABL = [("full", "no_trees", "消融"), ("full", "no_soft", "消融"), ("full", "no_base", "消融"), ("full", "trees", "对树模型"),
       ("full", "primekg", "对 PrimeKGL"), ("trees", "demrkg", "树模型对 DemRKGL")]
AIBL = [("kqc", "demrkg", "AIBL诊断"), ("kqc", "kqc_random", "AIBL诊断"), ("demrkg_std", "demrkg", "AIBL诊断"),
        ("kqc_std", "demrkg_std", "AIBL诊断"), ("nokg_std", "kqc", "AIBL诊断"), ("full", "demrkg_std", "AIBL补充"), ("full", "kqc", "AIBL补充")]


def parts(d, split):
    def g(path, ep=None):
        return np.stack([np.load(path / (f"pred_{split}_seed_{s}" + (f"_ep{ep}" if ep is not None else "") + ".npz"))["prob"] for s in SEEDS])
    P = {v: g(T4_RESULTS / d / v) for v in T4}
    if d == "AIBL":
        r = RESULTS / "v2_aibl" / d
        P["soft"], P["noent"] = g(r / f"soft_l1_plr0.03_miss_P-{KB}", 10), g(r / "noent_miss", 10)
        P.update({v: g(r / v, 0) for v in DIAG})
    else:
        P["soft"] = g(RESULTS / "s2b_main" / d / f"soft_l1_plr0.03_miss_P-{KB}", 10)
        P["noent"] = g(RESULTS / "s2a_main" / d / "noent_miss", 10)
    for m in ("xgb", "lgbm", "rf"):
        P[m] = g(RESULTS / "s3_base" / d / f"{m}_miss", 0)
    B, S, N = P["demrkg"], P["soft"], P["noent"]
    T = P["trees"] = (P["xgb"] + P["lgbm"] + P["rf"]) / 3
    P["full"], P["full_noent"] = B / 2 + S / 4 + T / 4, B / 2 + N / 4 + T / 4
    P["no_trees"], P["no_soft"], P["no_base"] = (B + S) / 2, (B + T) / 2, (S + T) / 2
    P["demrkg_ens5"] = np.stack([np.mean([B[(i + k) % len(B)] for k in range(5)], 0) for i in range(len(B))])
    return P


def run(d):
    OUT.mkdir(exist_ok=True, parents=True)
    data, _, _ = load_inputs(d)
    summ, rows = [], []
    for split in ("val", "test"):
        y, u, P = data[split]["y"], data[split]["patient"], parts(d, split)
        for v, p in P.items():
            m = pd.DataFrame([metrics(y, q) for q in p])
            summ.append({"dataset": d, "split": split, "variant": v, **{f"{k}_mean": m[k].mean() for k in m}, **{f"{k}_sd": m[k].std(ddof=1) for k in m}})
        for a, b, fam in MAIN + ABL + (AIBL if d == "AIBL" else []):
            for m in ("f1", "auc"):
                r = paired_comparison(y, u, P[a], P[b], m, 2000, np.random.default_rng(2026))
                rows.append({"family": fam, "dataset": d, "split": split, "a": a, "b": b, "metric": m, **r})
    pd.DataFrame(summ).to_csv(OUT / f"指标_{d}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / f"配对_{d}.csv", index=False)
    print("DONE", d)


def summary():
    D = [d for d in ("NACC", "ADNI", "AIBL")]
    s = pd.concat([pd.read_csv(OUT / f"指标_{d}.csv") for d in D])
    p = pd.concat([pd.read_csv(OUT / f"配对_{d}.csv") for d in D], ignore_index=True)
    p["holm_p"] = np.nan
    # 每个比较对的全部数据集 × 指标一起校正；AIBL 诊断的 5 个比较 × 2 个指标一起校正
    p["fam"] = np.where(p.family == "AIBL诊断", "AIBL诊断", p.a + "-" + p.b)
    for _, i in p.groupby(["fam", "split"]).groups.items():
        p.loc[i, "holm_p"] = holm(p.loc[i, "p_value"].values)
    k = ["dataset", "a", "b", "metric"]
    v = p[p.split == "val"].set_index(k)["difference"]
    p["val_diff"] = [v[tuple(r)] for r in p[k].itertuples(index=False, name=None)]
    p["成立"] = (p.split == "test") & (p.holm_p < 0.05) & (np.sign(p["difference"]) == np.sign(p.val_diff))
    s.to_csv(OUT / "指标汇总.csv", index=False)
    p.drop(columns="fam").to_csv(OUT / "配对统计.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    t = s[s.split == "test"].copy()
    t["F1 / AUC"] = t.f1_mean.map("{:.3f}".format) + " / " + t.auc_mean.map("{:.3f}".format)
    print(t.pivot(index="variant", columns="dataset", values="F1 / AUC").to_string())
    print(p[p.split == "test"][["family", "dataset", "a", "b", "metric", "difference", "ci_low", "ci_high", "p_value", "holm_p", "val_diff", "成立"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else summary()
