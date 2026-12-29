"""仓库 kg_ablation_stats.paired_comparison 的向量化等价实现（同样的重采样逻辑、同样的随机数调用顺序）。

仓库版每次重采样对每个种子调用一次 sklearn 指标，全部组合要几百万次调用；这里用 numpy 直接从混淆计数和秩算指标。
指标定义与 sklearn 一致：macro precision / recall / F1 在 y_true ∪ y_pred 出现过的类别上平均，zero_division=0；
macro OvR AUC 用平均秩（并列取均值），某类在重采样里缺失时抛 ValueError（与 sklearn 一样，该次重采样作废）。
check_against_repo() 用仓库原函数逐项比对。
"""
import numpy as np
from scipy.stats import rankdata


def _scores(y, probs, metric):
    """y: (n,)；probs: (S, n, C)。返回每个种子的指标 (S,)。"""
    S, n, C = probs.shape
    if metric == "auc":
        present = np.unique(y)
        if len(present) != C:
            raise ValueError("Number of classes in y_true not equal to the number of columns in 'y_score'")
        out = np.zeros(S)
        for c in range(C):
            pos = y == c
            npos, nneg = pos.sum(), n - pos.sum()
            r = rankdata(probs[:, :, c], axis=1)  # (S, n)，并列取平均秩
            out += (r[:, pos].sum(1) - npos * (npos + 1) / 2) / (npos * nneg)
        return out / C
    pred = probs.argmax(2)  # (S, n)
    if metric == "accuracy":
        return (pred == y).mean(1)
    res = np.zeros(S)
    for s in range(S):
        p = pred[s]
        labels = np.union1d(y, p)
        tp = np.array([np.sum((p == c) & (y == c)) for c in labels], float)
        npred = np.array([np.sum(p == c) for c in labels], float)
        ntrue = np.array([np.sum(y == c) for c in labels], float)
        prec = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
        rec = np.divide(tp, ntrue, out=np.zeros_like(tp), where=ntrue > 0)
        if metric == "precision":
            res[s] = prec.mean()
        elif metric == "recall":
            res[s] = rec.mean()
        else:
            den = prec + rec
            res[s] = np.divide(2 * prec * rec, den, out=np.zeros_like(den), where=den > 0).mean()
    return res


def paired_comparison(y, units, proposed, baseline, metric, resamples, rng):
    groups = [np.flatnonzero(units == value) for value in np.unique(units)]

    def difference(idx, left, right):
        return float(np.mean(_scores(y[idx], left[:, idx], metric) - _scores(y[idx], right[:, idx], metric)))

    all_idx = np.arange(len(y))
    observed = difference(all_idx, proposed, baseline)
    boot, attempts = [], 0
    while len(boot) < resamples and attempts < resamples * 10:
        attempts += 1
        chosen = rng.integers(len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in chosen])
        try:
            boot.append(difference(idx, proposed, baseline))
        except ValueError:
            continue
    if len(boot) < resamples:
        raise ValueError("Too few valid bootstrap samples")
    extreme = 0
    for _ in range(resamples):
        swap_group = rng.integers(2, size=len(groups)).astype(bool)
        swap = np.zeros(len(y), dtype=bool)
        for g, sel in zip(groups, swap_group):
            if sel:
                swap[g] = True
        left, right = proposed.copy(), baseline.copy()
        left[:, swap], right[:, swap] = baseline[:, swap], proposed[:, swap]
        extreme += abs(difference(all_idx, left, right)) >= abs(observed) - 1e-12
    return {"difference": observed, "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)), "p_value": (extreme + 1) / (resamples + 1),
            "units": len(groups)}


def check_against_repo(y, units, a, b, resamples=60):
    """与仓库原函数逐项比对（同一随机种子），返回最大绝对误差。"""
    from clinicalKG.run.common.kg_ablation_stats import paired_comparison as repo
    worst = 0.0
    for m in ("accuracy", "precision", "recall", "f1", "auc"):
        r1 = repo(y, units, a, b, m, "ovr", resamples, np.random.default_rng(7))
        r2 = paired_comparison(y, units, a, b, m, resamples, np.random.default_rng(7))
        for k in ("difference", "ci_low", "ci_high", "p_value"):
            worst = max(worst, abs(r1[k] - r2[k]))
    return worst
