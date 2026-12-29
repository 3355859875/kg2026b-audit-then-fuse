"""S1 汇总与配对统计。

- 指标汇总：每个数据集 × 方案，10 个种子的均值 ± 标准差（验证集、测试集）。Task4 的方案（demrkg、primekg、nokg、
  demrkg_shuffled、demrkg_random）直接读 Task4 的预测文件（同一划分、同一组种子、同一顺序的病人）。
- 配对统计：与 Task4 相同的口径——10 个种子在每次重采样里取平均，同一病人的记录一起抽，
  病人级 bootstrap 95% CI + 置换检验 p 值（2000 次），同一对比 / 指标 / 划分内对数据集做 Holm 校正；
  另给按种子配对的胜 / 负次数和 Wilcoxon p 值（只反映训练随机性，不单独作结论）。

用法（在 src/ 下）：
  ~/.local/bin/uv run python analyze_s1.py --tag s1_main --epoch 100 --datasets NACC ADNI
  ~/.local/bin/uv run python analyze_s1.py --tag s1_tune_xxx --tune      # 只看验证集随轮数的变化（调参用）
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import RESULTS, SEEDS, T4_RESULTS, load_inputs, metrics
from fast_paired import paired_comparison

METRICS = ("accuracy", "f1", "precision", "recall", "auc")
T4_VARIANTS = ("demrkg", "primekg", "nokg", "demrkg_shuffled", "demrkg_random")
PAIRS = (("path", "demrkg"), ("path", "primekg"), ("path", "nokg"), ("path", "random"), ("path", "none"),
         ("none", "demrkg"), ("random", "demrkg"))


def pred_file(tag, dataset, variant, split, seed, epoch):
    if variant in T4_VARIANTS:
        return T4_RESULTS / dataset / variant / f"pred_{split}_seed_{seed}.npz"
    if "@" in variant:  # 方案名@轮数：同一 tag 里混放轮数不同的方案（如 S3 基线 ep0 与神经模型 ep10）
        variant, epoch = variant.rsplit("@", 1)
    return RESULTS / tag / dataset / variant / f"pred_{split}_seed_{seed}_ep{epoch}.npz"


def load_probs(tag, dataset, variant, split, epoch, seeds):
    y, probs = None, []
    for s in seeds:
        z = np.load(pred_file(tag, dataset, variant, split, s, epoch))
        assert y is None or np.array_equal(y, z["y"])
        y = z["y"]
        probs.append(z["prob"])
    return y, np.stack(probs)


def seed_metrics(y, probs):
    return pd.DataFrame([metrics(y, p) for p in probs])


def holm(p):
    p = np.asarray(p, float)
    order, adj, running = np.argsort(p), np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def tune_report(tag, datasets):
    for d in datasets:
        base = RESULTS / tag / d
        for vdir in sorted(p for p in base.iterdir() if p.is_dir()):
            rows = [json.loads(f.read_text()) for f in vdir.glob("metrics_seed_*.json")]
            if not rows:
                continue
            eps = sorted({int(e) for r in rows for e in r["by_epoch"]})
            line = [f"{d} {vdir.name:7s} n={len(rows)}"]
            for e in eps:
                v = [r["by_epoch"][str(e)] for r in rows if str(e) in r["by_epoch"]]
                line.append(f"ep{e}: auc {np.mean([x['val_auc'] for x in v]):.4f} f1 {np.mean([x['val_f1'] for x in v]):.4f}"
                            f" acc {np.mean([x['val_accuracy'] for x in v]):.4f}")
            print(" | ".join(line))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--epoch", type=int, default=100)
    p.add_argument("--datasets", nargs="+", default=["NACC", "ADNI"])
    p.add_argument("--variants", nargs="+", default=["path", "random", "none"])
    p.add_argument("--resamples", type=int, default=2000)
    p.add_argument("--tune", action="store_true")
    p.add_argument("--pairs", nargs="*", default=None,
                   help="自定义比较对，格式 方案A:方案B（A − B），默认用 S1 的 PAIRS；Task4 方案名可直接用（demrkg 等）")
    a = p.parse_args()
    pairs = [tuple(x.split(":")) for x in a.pairs] if a.pairs else PAIRS
    if a.tune:
        tune_report(a.tag, a.datasets)
        return
    out = RESULTS / a.tag / "_汇总"
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(SEEDS)
    summ, per_seed, pairs_rows = [], [], []
    for d in a.datasets:
        data, _, _ = load_inputs(d)
        cache = {}
        for v in list(a.variants) + list(T4_VARIANTS):
            for split in ("val", "test"):
                try:
                    y, pr = load_probs(a.tag, d, v, split, a.epoch, seeds)
                except FileNotFoundError:
                    continue
                assert np.array_equal(y, data[split]["y"]), (d, v, split)
                cache[(v, split)] = pr
                sm = seed_metrics(y, pr)
                sm.insert(0, "seed", seeds)
                for _, r in sm.iterrows():
                    per_seed.append({"dataset": d, "variant": v, "split": split, **r.to_dict()})
                summ.append({"dataset": d, "variant": v, "split": split,
                             **{f"{m}_mean": sm[m].mean() for m in METRICS}, **{f"{m}_sd": sm[m].std(ddof=1) for m in METRICS}})
        for pa, pb in pairs:
            for split in ("val", "test"):
                if (pa, split) not in cache or (pb, split) not in cache:
                    continue
                y, units = data[split]["y"], data[split]["patient"]
                A, B = cache[(pa, split)], cache[(pb, split)]
                sa, sb = seed_metrics(y, A), seed_metrics(y, B)
                for m in METRICS:
                    diff = (sa[m] - sb[m]).values
                    try:
                        pw = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                    except ValueError:
                        pw = 1.0
                    pc = paired_comparison(y, units, A, B, m, a.resamples, np.random.default_rng(2026))
                    pairs_rows.append({"proposed": pa, "baseline": pb, "dataset": d, "split": split, "metric": m,
                                       "seed_mean_diff": diff.mean(), "wins": int((diff > 0).sum()),
                                       "losses": int((diff < 0).sum()), "wilcoxon_p": pw,
                                       "patient_diff": pc["difference"], "ci_low": pc["ci_low"], "ci_high": pc["ci_high"],
                                       "perm_p": pc["p_value"], "patients": pc["units"]})
            print("配对完成", d, pa, pb, flush=True)
    pdf = pd.DataFrame(pairs_rows)
    if len(pdf):
        pdf["holm_p"] = np.nan
        for _, idx in pdf.groupby(["proposed", "baseline", "split", "metric"]).groups.items():
            pdf.loc[idx, "holm_p"] = holm(pdf.loc[idx, "perm_p"].values)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(out / f"指标汇总_ep{a.epoch}.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out / f"逐种子指标_ep{a.epoch}.csv", index=False)
    pdf.to_csv(out / f"配对统计_ep{a.epoch}.csv", index=False)
    pd.set_option("display.width", 200)
    for split in ("val", "test"):
        t = sdf[sdf.split == split]
        print(f"\n== {split}")
        print(t[["dataset", "variant"] + [f"{m}_mean" for m in ("accuracy", "f1", "auc")]].round(4).to_string(index=False))
    if len(pdf):
        print("\n== 配对（AUC、F1）")
        k = pdf[pdf.metric.isin(["auc", "f1"])]
        print(k[["proposed", "baseline", "dataset", "split", "metric", "patient_diff", "ci_low", "ci_high", "perm_p",
                 "holm_p", "wins"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
