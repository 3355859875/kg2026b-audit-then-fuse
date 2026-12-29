"""V5 汇总（本机，只算一次）：V5-A 构成感知校准、V5-B 反方向迁移、V5-C 收益预测。登记见作业 README。用法：python v5_summary.py <概率目录>"""
import glob, json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from align_xver import pair
from common import RESULTS, metrics
from v5_run import SUB

T = ("ADNI", "AIBL", "rADNI", "rAIBL"); OUT = RESULTS / "v5"; LINE = (0.863, -0.0090, 0.0784)      # 登记时冻结：斜率、截距、NACC 平均增益


def labels():
    from v5_core import load_nacc
    from xcohort import table
    X, y, pat, sp, gen = load_nacc(); n = gen == "new"; L = {d: table(d)[1:] for d in ("ADNI", "AIBL")}; L["rADNI"] = L["rAIBL"] = (y[n], pat[n]); return L


def rank_auc(y, p, w):
    """带病人权重的宏 OvR AUC（bootstrap 用）。"""
    o = []
    for c in range(3):
        s = p[:, c]; u, inv = np.unique(s, return_inverse=True); a = np.bincount(inv, w * (y == c)); b = np.bincount(inv, w * (y != c)); o.append(((np.cumsum(b) - b / 2) * a).sum() / (a.sum() * b.sum()))
    return np.mean(o)


def boot(a):
    y, K, R, seed = a; n = len(y); rs = np.random.default_rng(seed); W = [np.ones(n)] + [np.bincount(rs.integers(0, n, n), minlength=n).astype(float) for _ in range(200)]
    return [np.mean([rank_auc(y, k, w) - rank_auc(y, r, w) for k, r in zip(K, R)]) for w in W]


if __name__ == "__main__":
    src = sys.argv[1]; L = labels(); rows, tasks = [], []
    for t in T:
        z = np.load(f"{src}/final_{t}.npz"); y, pat = L[t]; P = {k: z[k] for k in z.files}; e = json.load(open(f"{src}/final_{t}.json")); print(t, len(y), "EM 估计", np.round(e["em"], 3), "真实", np.round(np.bincount(y) / len(y), 3), "猜的对应", e["guess"])
        for a, p in P.items():
            m = pd.DataFrame([metrics(y, q) for q in p]); rows.append(dict(target=t, arm=a, f1=m.f1.mean(), f1_sd=m.f1.std(), auc=m.auc.mean(), auc_sd=m.auc.std()))
        fam = [("B 主判定", "know_plain", ("drop", "reg")), ("B 知识内容", "know_plain", ("guess_plain", "shuffle_plain"))] if t[0] == "r" else \
              [("A 主判定", "know_mix", ("know_plain",)), ("A 公平对照", "know_mix", ("drop_mix", "reg_mix")), ("A 知识内容", "know_mix", ("guess_mix", "shuffle_mix"))]
        tasks += [(f, t, a, b, k, y, pat, P[a], P[b]) for f, a, bs in fam for b in bs for k in ("f1", "auc")]
    J, meta = [], []
    for t in T:
        for f in sorted(glob.glob(f"{src}/ext_{t}_*.npz")):
            z, i = np.load(f), json.load(open(f[:-3] + "json"))
            for s in i:
                J.append((L[t][0], z[f"{s}__know"], z[f"{s}__reg"], 7)); meta.append(dict(target=t, sub=s, **i[s]))
    with Pool(8) as pool:
        B = pd.DataFrame(pool.map(pair, tasks)); G = np.array(pool.map(boot, J, chunksize=2))
    for f, g in B.groupby("family"):
        p = g.p_value.sort_values(); B.loc[p.index, "holm_p"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    B["成立"] = (B.holm_p < .05) & (B.difference > 0); A = pd.DataFrame(rows); C = pd.DataFrame(meta)
    C["gain"], C["lo"], C["hi"] = G[:, 0], np.percentile(G[:, 1:], 2.5, 1), np.percentile(G[:, 1:], 97.5, 1); C["pred"] = LINE[0] * C.voi_auc + LINE[1]
    A.to_csv(OUT / "指标_final.csv", index=False); B.to_csv(OUT / "配对_final.csv", index=False); C.to_csv(OUT / "收益预测_final.csv", index=False)
    print(A.pivot(index="arm", columns="target", values=["f1", "auc"]).round(3).to_string()); print(B[["family", "direction", "a", "b", "metric", "difference", "ci_low", "ci_high", "p_value", "holm_p", "成立"]].round(4).to_string())
    print(C.round(3).to_string()); q = lambda c, g: (np.abs(c.pred - g).mean(), np.abs(LINE[2] - g).mean(), spearmanr(c.pred, g)[0])
    print("点数", len(C), "MAE、常数 MAE、Spearman", np.round(q(C, C.gain), 4)); print("各目标", {t: np.round(q(g, g.gain), 3).tolist() for t, g in C.groupby("target")})
    S = np.array([q(C, G[:, b]) for b in range(1, G.shape[1])]); print("重抽样区间 MAE", np.percentile(S[:, 0], [2.5, 97.5]).round(4), "Spearman", np.percentile(S[:, 2], [2.5, 97.5]).round(3))
