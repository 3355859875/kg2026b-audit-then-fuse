"""V4-B 下游（服务器，CPU）：影像特征接到临床表上。只看训练划分内交叉验证和验证集；--test 才算测试预测（只存盘）。

基底 = 临床表 + 缺失标记（去掉 64 维随机投影）。影像特征 = 单个折模型的 3 类 logit 和 3 个辅助输出（严重度、mmse、年龄）+ 脑龄差。
训练用 OOF 特征；预测时 5 个折模型的特征各过一遍下游再平均，避免“先平均”造成的分布差异。
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from v3_models import make
P = {"xgb": dict(n_estimators=200, max_depth=3, learning_rate=.03), "lgbm": dict(n_estimators=200, num_leaves=15, learning_rate=.03), "rf": dict(max_depth=None, min_samples_leaf=5, max_features=.3)}


def feats(tag, seeds=(0,), d="NACC"):
    z = np.load(f"in/{d}.npz"); pre = "" if d == "NACC" else "adni_"; n = len(z["y_train"]); O = np.zeros((n, 6)); V = []
    age = z["aux_train"][:, 0]; ag = lambda s: z[f"aux_{s}"][:, 0]
    for s in seeds:
        o = np.full((n, 6), np.nan); v = []
        for k in range(5):
            f = np.load(f"out/{tag}/fold{k}_s{s}.npz"); o[f[f"{pre}{'oof_idx' if not pre else 'idx'}"]] = f[f"{pre}oof"]; v.append(f[f"{pre}val"])
        O += o / len(seeds); V.append(v)
    V = np.mean(V, 0); m, sd = np.nanmean(age), np.nanstd(age)
    gap = lambda F, a: np.hstack([F, (F[:, 5] - np.nan_to_num((a - m) / sd))[:, None]])
    return gap(O, age), [gap(v, ag("val")) for v in V]


def main(tag, seeds):
    z = np.load("in/NACC.npz"); c = ~z["is_mri"]; y, yv = z["y_train"], z["y_val"]
    B, BV = (np.hstack([z[f"x_{s}"][:, c], z[f"miss_{s}"]]) for s in ("train", "val")); F, FV = feats(tag, seeds)
    sc = lambda y, p: (roc_auc_score(y, p, multi_class="ovr"), f1_score(y, p.argmax(1), average="macro"))
    sm = np.exp(F[:, :3]) / np.exp(F[:, :3]).sum(1, keepdims=True); print(tag, "只用影像 OOF AUC %.4f" % sc(y, sm)[0], "验证 %.4f" % sc(yv, np.mean([np.exp(v[:, :3]) / np.exp(v[:, :3]).sum(1, keepdims=True) for v in FV], 0))[0])
    for name in ("临床", "临床+影像"):
        X = B if name == "临床" else np.hstack([B, F]); VV = [BV] if name == "临床" else [np.hstack([BV, v]) for v in FV]; cv = np.zeros((len(y), 3)); val = np.zeros((len(yv), 3))
        for r in range(2):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=77 + r).split(X, y):
                cv[te] += sum(make(m, g, r).fit(X[tr], y[tr]).predict_proba(X[te]) for m, g in P.items()) / 6
        for r in range(3):
            for m, g in P.items():
                M = make(m, g, r).fit(X, y); val += sum(M.predict_proba(v) for v in VV) / len(VV) / 9
        print(tag, name, "交叉验证 AUC %.4f F1 %.4f" % sc(y, cv), "| 验证 AUC %.4f F1 %.4f" % sc(yv, val), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], tuple(map(int, sys.argv[2:])) or (0,))
