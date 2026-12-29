"""V4-C：把 TabPFN 接进第二版融合。val 只比候选；test 只算登记的那一个。用法：python v4_fusion.py val | test"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from align_xver import pair
from common import RESULTS, load_inputs, metrics
from v2_fusion import parts

OUT = RESULTS / "v4_fusion"


def get(d, s):
    P = parts(d, s); X = np.load(OUT / f"pred_tabpfn_{d}.npz")[s]; T = (P["trees"] + X) / 2
    Q = {k: P[k] for k in ("demrkg", "trees", "full")}; Q["tabpfn"] = X; Q["树+TabPFN"] = T
    Q["A 树换成树+TabPFN"] = P["demrkg"] / 2 + P["soft"] / 4 + T / 4
    Q["B 三等分"] = (P["demrkg"] + P["soft"] + T) / 3
    Q["C 表格占一半"] = P["demrkg"] / 4 + P["soft"] / 4 + T / 2
    Q["C 无知识"] = P["demrkg"] / 4 + P["noent"] / 4 + T / 2
    return Q


def table(s):
    rows = []
    for d in ("NACC", "ADNI", "AIBL"):
        y = load_inputs(d)[0][s]["y"]
        for k, p in get(d, s).items():
            m = pd.DataFrame([metrics(y, q) for q in p]); rows.append(dict(方案=k, ds=d, f1=m.f1.mean(), auc=m.auc.mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    s = sys.argv[1]; A = table(s); A.to_csv(OUT / f"指标_{s}.csv", index=False)
    W = A.pivot(index="方案", columns="ds", values=["f1", "auc"]); W["均值"] = W.mean(axis=1); print(W.round(4).to_string())
    if s == "test":
        F = "C 表格占一半"; T = []
        for d in ("NACC", "ADNI", "AIBL"):
            D = load_inputs(d)[0][s]; P = get(d, s)
            T += [(fam, d, F, b, m, D["y"], D["patient"], P[F], P[b]) for fam, b in (("对 DemRKGL", "demrkg"), ("对树模型", "trees"), ("对第二版", "full"), ("知识贡献", "C 无知识")) for m in ("f1", "auc")]
        with Pool(8) as pool:
            B = pd.DataFrame(pool.map(pair, T))
        for fam, g in B.groupby("family"):
            p = g.p_value.sort_values(); B.loc[p.index, "holm_p"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
        B.to_csv(OUT / "配对_test.csv", index=False); print(B.round(4).to_string())
