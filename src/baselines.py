"""S3 横向对比：表格数据的强基线（逻辑回归、随机森林、XGBoost、LightGBM）。

- 输入与本项目模型完全相同：Task4 的 x = [EHR | MRI 64 | BIO]（仓库预处理后、已标准化），同一划分；
  `--miss` 再拼上 soft_prior.py 的缺失标记（与 train_soft.py --miss 同一份）。
- 选参：每个（模型，数据集，输入）在小网格上按验证集 AUC（前 3 个种子均值）选一组，测试集不参与；
  选定后 10 个种子（种子影响子采样 / bootstrap；逻辑回归是确定性的，10 份相同）。
- `--train-frac`：与 train_soft.py 相同的分层子集（RandomState(10000 + 种子)），超参沿用全量时选定的那组。
- 输出格式与 train_soft.py 相同（pred_{split}_seed_{s}_ep0.npz），可直接用 analyze_s1.py --epoch 0 统计。

用法（在 src/ 下）：~/.local/bin/uv run python baselines.py NACC ADNI [--train-frac 0.1]
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from common import DATA, RESULTS, SEEDS, SPLITS, load_inputs, metrics

GRIDS = {
    "lr": {"C": [0.01, 0.1, 1.0, 10.0]},
    "rf": {"max_depth": [None, 12], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]},
    "xgb": {"n_estimators": [200, 500], "max_depth": [3, 5], "learning_rate": [0.03, 0.1]},
    "lgbm": {"n_estimators": [200, 500], "num_leaves": [15, 31], "learning_rate": [0.03, 0.1]},
}
THREADS = int(os.environ.get("BASE_THREADS", "8"))


def make(name, params, seed):
    if name == "lr":
        return LogisticRegression(max_iter=5000, **params)
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, n_jobs=THREADS, random_state=seed, **params)
    if name == "xgb":
        return XGBClassifier(subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=THREADS, random_state=seed,
                             eval_metric="mlogloss", **params)
    return LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=THREADS, random_state=seed,
                          verbose=-1, **params)


def subset(y, frac, seed):
    if frac >= 1:
        return np.arange(len(y))
    rs = np.random.RandomState(10_000 + seed)  # 与 train_soft.py 完全相同的抽法
    return np.sort(np.concatenate([rs.choice(np.flatnonzero(y == c), max(2, int(round(frac * (y == c).sum()))), replace=False)
                                   for c in np.unique(y)]))


def arrays(dataset, miss):
    data, _, _ = load_inputs(dataset)
    pz = np.load(DATA / "prior" / dataset / "prior.npz")
    X = {s: np.hstack([data[s]["x"], pz[f"miss_{s}"]]) if miss else data[s]["x"] for s in SPLITS}
    return X, {s: data[s]["y"] for s in SPLITS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+")
    p.add_argument("--models", nargs="+", default=list(GRIDS))
    p.add_argument("--train-frac", type=float, default=1.0)
    a = p.parse_args()
    tag = "s3_base" if a.train_frac >= 1 else f"s3_base_low/f{a.train_frac:g}"
    for d in a.datasets:
        for miss in (False, True):
            X, Y = arrays(d, miss)
            for name in a.models:
                vname = name + ("_miss" if miss else "")
                vdir = RESULTS / tag / d / vname
                vdir.mkdir(parents=True, exist_ok=True)
                sel_file = RESULTS / "s3_base" / d / vname / "selection.json"
                t0 = time.time()
                if sel_file.exists():  # 全量时选定的超参；少量数据实验沿用
                    best = json.loads(sel_file.read_text())["best"]
                else:
                    keys, scores = list(GRIDS[name]), []
                    for combo in itertools.product(*GRIDS[name].values()):
                        params = dict(zip(keys, combo))
                        aucs = []
                        for s in SEEDS[:3]:
                            m = make(name, params, s).fit(X["train"], Y["train"])
                            aucs.append(metrics(Y["val"], m.predict_proba(X["val"]))["auc"])
                        scores.append({"params": params, "val_auc": float(np.mean(aucs))})
                    best = max(scores, key=lambda r: r["val_auc"])["params"]
                    sel_file.write_text(json.dumps({"best": best, "grid": scores}, indent=1, default=str))
                for s in SEEDS:
                    idx = subset(Y["train"], a.train_frac, s)
                    m = make(name, best, s).fit(X["train"][idx], Y["train"][idx])
                    res = {"seed": s, "params": best, "n_train": int(len(idx))}
                    for sp in SPLITS:
                        pr = m.predict_proba(X[sp])
                        np.savez(vdir / f"pred_{sp}_seed_{s}_ep0.npz", y=Y[sp], prob=pr)
                        res.update({f"{sp}_{k}": float(v) for k, v in metrics(Y[sp], pr).items()})
                    (vdir / f"metrics_seed_{s}.json").write_text(json.dumps(res, indent=1, default=str))
                r = [json.loads((vdir / f"metrics_seed_{s}.json").read_text()) for s in SEEDS]
                print(d, tag, vname, best, f"val_auc {np.mean([x['val_auc'] for x in r]):.4f}",
                      f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
