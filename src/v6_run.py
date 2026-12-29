"""V6 服务器作业。用法：python v6_run.py <场景> <3|30|2> <组合起> <组合止> <种子数> [无标签病人数，0 = 全部] [重复号]；只存概率，不算指标。

场景：o2n / n2o（NACC 两代，开发）；ADNI / AIBL / rADNI / rAIBL（冻结后只算一次）。输出 out/node_<场景>_<共有>_<组合>.npz
"""
import json, sys
import numpy as np
from v5_run import ALL, data
from v6_core import *

SHARED = {"3": ["age", "gender", "apoe"], "30": ALL}


def site(bank, t, sh, seeds):
    """返回 Site 与来源代别（决定用哪套测验）。"""
    X, y, sp, gen = data("NACC")
    if t in ("o2n", "n2o"):
        s, g = ("old", "new") if t == "o2n" else ("new", "old"); a, b = (gen == s) & (sp != "test"), gen == g
        return Site(bank, t, X[a].reset_index(drop=True), y[a], sp[a] == "val", X[b], sh, seeds), s
    E, ye, se, _ = data(t.lstrip("r")); new = gen == "new"
    if t[0] == "r":
        a = se != "test"; return Site(bank, t, E[a].reset_index(drop=True), ye[a], se[a] == "val", X[new], sh, seeds), "old"
    a = new & (sp != "test"); return Site(bank, t, X[a].reset_index(drop=True), y[a], sp[a] == "val", E, sh, seeds), "new"


def run(t, k, lo, hi, ns, pool=0, rep=0):
    G = Graph("in/graph.json"); s, src = site(Bank(), t, SHARED[k], SEEDS[:ns]); s.limit(pool, rep); drop = s.fit("drop", s.Zs)(s.Zt); L = [(m, ()) for m in (0, 1)] if "AIBL" in t else SPLITS
    for c in range(lo, min(hi, len(L))):
        S, T, X = batteries(src, *L[c]); i = lambda q: [G.T.index(f) for f in q]
        if "AIBL" in t:       # AIBL 只有两项记忆测验
            S, T, X = S[:1], T[:1], X[:1]
        one = lambda M: np.eye(len(T))[M.argmin(1)]; P = {"drop": drop, "reg": s.test_arm("reg", S, T, None)}
        P["exact"] = s.test_arm("exact", S, X, np.eye(len(S)))                               # 上限：目标做的正好是等价测验
        A, B = G.shared(S, T); P["node"] = s.node_arm(f"node{c}", S, T, A, B) if A.shape[1] else drop
        P["global"] = s.node_arm(f"global{c}", S, T, np.ones((len(S), 1)), np.ones((len(T), 1)))    # 不分功能，全部测验合成一个分数
        PP = G.P[np.ix_(i(S), i(T))]; P["pair"] = s.test_arm("pair", S, T, np.where(PP >= .5, PP, 0))    # LLM 直接判同功能，不经过图节点
        Es, Et = G.w(S), G.w(T); K = Es @ Et.T; P["bridge"] = s.test_arm("bridge", S, T, K)      # 经节点两跳：来源测验 ← 节点 ← 目标测验
        Q = G.idf_sim(S, T); P["bridge_idf"] = s.test_arm("bridge_idf", S, T, one(-Q)); A, B = G.comm(S, T); P["comm"] = s.node_arm(f"comm{c}", S, T, A, B) if A.shape[1] else drop
        P["guess"] = s.test_arm("guess", S, T, [one(M) for M in s.profile(S, T)]); sh = []
        for j in range(ns):                                                                  # 打乱：测验名随机重排后再查图
            pm = np.random.RandomState(700 + SEEDS[j]).permutation(len(G.T)); A, B = G.shared(S, T, pm)
            sh.append(s.node_arm(f"shuf{c}_{j}", S, T, A, B)[j] if A.shape[1] else drop[j])
        P["shuffle"] = np.stack(sh); np.savez_compressed(f"out/node_{t}_{k}_{c}_{pool}_{rep}.npz", **P); print(t, k, c, S, T, "共有节点", G.shared(S, T)[0].shape[1], flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; run(a[0], a[1], *map(int, a[2:]))
