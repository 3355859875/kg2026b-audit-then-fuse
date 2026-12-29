"""V6 汇总（服务器多核，只算一次）。登记见作业 README。用法：python v6_stats.py <概率目录> <输出目录>

每个比较把“组合 / 抽样 × 种子”当成重复：各自算指标、差值取平均，再按病人重抽样和置换（各 1,000 次）。每人一条记录。
"""
import glob, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from fast_paired import _scores, paired_comparison
T = ("ADNI", "AIBL", "rADNI", "rAIBL"); CONTENT = ("guess", "shuffle", "global")


def labels(t):
    if t in ("ADNI", "AIBL"):
        return np.load(f"in/{t}.npz")["y"]
    z = np.load("in/NACC.npz"); return z["y"][z["gen"] == ("old" if t == "n2o" else "new")]


def node(src, t, k, pool, arm):
    return np.concatenate([np.load(f)[arm] for f in sorted(glob.glob(f"{src}/node_{t}_{k}_*_{pool}_*.npz"))])


def few(src, t, arm, n):
    o = []
    for f in sorted(glob.glob(f"{src}/few_{t}_3_*.npz")):
        z = np.load(f); o += [z[a] for a in z.files if a.startswith(f"{arm}__{n}__")]
    return np.concatenate(o)


def load(src, t, s, arm):
    return few(src, t, arm, s[1]) if s[0] == "few" else node(src, t, s[1], s[2], arm)


def test(j):
    fam, src, t, s, a, b, m = j; y = labels(t); r = paired_comparison(y, np.arange(len(y)), load(src, t, s, a).astype(float), load(src, t, s, b).astype(float), m, 1000, np.random.default_rng(2026))
    return dict(family=fam, target=t, setting="_".join(map(str, s)), a=a, b=b, metric=m, **{k: v for k, v in r.items() if np.isscalar(v)})


def level(j):
    src, t, s, a = j; y = labels(t); p = load(src, t, s, a).astype(float); f, u = _scores(y, p, "f1"), _scores(y, p, "auc"); return dict(target=t, setting="_".join(map(str, s)), arm=a, reps=len(p), f1=f.mean(), f1_sd=f.std(), auc=u.mean(), auc_sd=u.std())


if __name__ == "__main__":
    src, out = sys.argv[1:3]; J, L = [], []; ms = ("f1", "auc")
    for t in T:
        J += [("A 主判定", src, t, ("few", 10), "know", "guess11", m) for m in ms] + [("A 参考", src, t, ("few", 10), "know", "guess", m) for m in ms]
        J += [("B 主判定", src, t, ("node", "3", 0), "comm", b, m) for b in ("drop", "reg") for m in ms]
        L += [(src, t, ("few", n), a) for n in (5, 10, 20, 40, 80, 160, 9999) for a in ("know", "guess", "guess11")]
        for k in (("3", "30") if "ADNI" in t else ("3",)):
            L += [(src, t, ("node", k, n), a) for n in (0, 10) for a in ("drop", "reg", "shuffle", "global", "guess", "pair", "bridge", "bridge_idf", "node", "comm", "exact")]
            J += [("B 参考：对上限", src, t, ("node", k, 0), "comm", "exact", m) for m in ms]
        if "ADNI" in t:      # AIBL 每边只有一项记忆测验，没有可比的错误对应
            J += [("B 知识内容", src, t, ("node", "3", 10), "comm", b, m) for b in CONTENT for m in ms] + [("B 参考：30 项共有字段", src, t, ("node", "30", 0), "comm", b, m) for b in ("drop", "reg") for m in ms]
    with ProcessPoolExecutor(40) as ex:
        B = ex.map(test, J); A = pd.DataFrame(ex.map(level, L)); B = pd.DataFrame(B)
    for f, g in B.groupby("family"):
        p = g.p_value.sort_values(); B.loc[p.index, "holm_p"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    B["成立"] = (B.holm_p < .05) & (B.difference > 0); A.to_csv(f"{out}/指标_final.csv", index=False); B.to_csv(f"{out}/配对_final.csv", index=False)
    print(A[A.setting.str.startswith("few")].pivot_table(index=["target", "arm"], columns="setting", values=["auc", "f1"]).round(3).to_string()); print(A[A.setting.str.startswith("node")].pivot_table(index="arm", columns=["target", "setting"], values=["auc", "f1"]).round(3).to_string())
    print(B.drop(columns=["units"]).round(4).to_string()); print(B.groupby("family")["成立"].agg(["sum", "size"]))
