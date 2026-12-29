"""V6：没有等价测验时，用知识图的功能节点当公共坐标系；以及目标病人很少时知识值多少病人。

节点坐标：每项测验先在本人群内换成正态秩分数，再按“测验 → 功能节点”的边权聚合成节点分数；来源人群用自己的测验算，目标人群用另一套测验算，
模型只看共有字段和节点分数。所有秩和校准都只用无标签数据，目标病人用另一半病人的分数定秩。
"""
import itertools, json, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
import v5_core
from v5_core import SEEDS, V2, V3, Bank, make, wqmap

MEM = {"old": ["lm_imm", "lm_del"], "new": ["craft_imm", "craft_del"]}; ATT = {"old": ["digitF", "digitFL", "digitB", "digitBL"], "new": ["numberF", "numberFL", "numberB", "numberBL"]}
SPLITS = [(m, a) for m in (0, 1) for a in itertools.combinations(range(4), 2)]      # 来源做哪项记忆、哪两项注意；目标做剩下的，保证没有等价测验


FIX = {"rf": dict(max_depth=None, min_samples_leaf=5, max_features=.3), "xgb": dict(n_estimators=200, max_depth=3, learning_rate=.03), "lgbm": dict(n_estimators=200, num_leaves=15, learning_rate=.03)}      # 固定超参：所有方法相同，不选参


def _fit6(name, key, X, y, seeds):
    v5_core._M[key] = [make(name, FIX[name], q).fit(X, y) for q in seeds]


def batteries(src, m, a):
    """返回 来源测验、目标测验（无等价）、目标测验（有等价，作上限参照）。"""
    t = "new" if src == "old" else "old"; pick = lambda g, i, j: [MEM[g][i]] + [ATT[g][k] for k in j]
    return pick(src, m, a), pick(t, 1 - m, [k for k in range(4) if k not in a]), pick(t, m, a)


def ranks(v, ref):
    """v 在参照人群 ref 里的正态秩分数；缺失保持缺失。"""
    ref = np.sort(ref[~np.isnan(ref)]); q = (np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right") + 1) / 2 / (len(ref) + 1)
    return np.where(np.isnan(v), np.nan, norm.ppf(np.clip(q, .003, .997)))


def nodes(R, W):
    """R: n × 测验 的秩分数；W: 测验 × 节点 的边权。缺失测验不参与，全缺为缺失。"""
    M = ~np.isnan(R); d = M @ W; return np.where(d > 1e-9, np.nan_to_num(R) @ W / np.maximum(d, 1e-9), np.nan)


class Site:
    """来源人群上的共有字段编码、回归填补和模型。"""

    def __init__(s, bank, name, Xs, ys, val, Xt, sh, seeds, pool=None, rep=0):
        s.b, s.name, s.sh, s.seeds, s.val, s.y = bank, name, sh, seeds, val, ys; tr = ~val; s.tr = tr; s.Xs, s.Xt = Xs.reset_index(drop=True), Xt.reset_index(drop=True)
        s.mu, s.sd = Xs.loc[tr, sh].mean(), Xs.loc[tr, sh].std() + 1e-6; n = len(Xt); s.half = np.random.RandomState(0).permutation(n) % 2; s.Zs, s.Zt = s.S(s.Xs), s.S(s.Xt); s.limit(pool, rep)

    def S(s, X):
        return np.hstack([((X[s.sh] - s.mu) / s.sd).fillna(0).to_numpy(), X[s.sh].isna().to_numpy(float)])

    def fit(s, key, F):
        k = (s.name, key); [f.result() for f in [s.b.p[n].submit(_fit6, n, k, F[s.tr], s.y[s.tr], s.seeds) for n in s.b.p]]; return lambda Q: s.b.pred(k, Q)

    def limit(s, pool, rep=0):
        """ref[h]：评估第 h 半病人时能用的无标签病人（另一半里的全部，或只抽 pool 人）。"""
        s.ref = [np.where(s.half != h)[0] for h in (0, 1)]
        if pool:
            s.ref = [np.random.RandomState(1000 + rep).permutation(q)[:pool] for q in s.ref]

    def rank_s(s, T):
        return np.stack([ranks(s.Xs[f].to_numpy(), s.Xs.loc[s.tr, f].to_numpy()) for f in T], 1)

    def rank_t(s, T):
        o = np.full((len(s.Xt), len(T)), np.nan)
        for j, f in enumerate(T):
            v = s.Xt[f].to_numpy()
            for h in (0, 1):
                o[s.half == h, j] = ranks(v[s.half == h], v[s.ref[h]])
        return o

    def rank_ref(s, T, h):
        return np.stack([ranks(s.Xt[f].to_numpy()[s.ref[h]], s.Xt[f].to_numpy()[s.ref[h]]) for f in T], 1)

    def node_arm(s, key, S, T, Ws, Wt):
        """Ws / Wt：来源、目标测验到节点的边权（同一组节点）。目标节点分数再按来源节点分布校准一次，消除测验个数不同造成的方差差异。"""
        A, B = nodes(s.rank_s(S), Ws), nodes(s.rank_t(T), Wt); C = np.full_like(B, np.nan)
        for j in range(A.shape[1]):
            for h in (0, 1):
                r = nodes(s.rank_ref(T, h), Wt)[:, j]
                if (~np.isnan(r)).sum() > 1:
                    C[s.half == h, j] = wqmap(B[s.half == h, j], r, A[s.tr, j])
        def pack(Z, V, reg):
            return np.hstack([Z, np.where(np.isnan(V), reg, V)])
        reg = [Ridge(alpha=100.).fit(s.Zs[s.tr][~np.isnan(A[s.tr, j])], A[s.tr, j][~np.isnan(A[s.tr, j])]) for j in range(A.shape[1])]
        rs, rt = (np.stack([r.predict(Z) for r in reg], 1) for Z in (s.Zs, s.Zt)); return s.fit(key, pack(s.Zs, A, rs))(pack(s.Zt, C, rt))

    def test_arm(s, key, S, T, W):
        """逐项填补：来源测验 g ← 目标测验按边权 W[g, f] 加权的分位数映射，没有对应的用回归填补。模型与 reg 共用。"""
        tr, bm = s.tr, s.Xs.loc[s.tr, S].mean(); full = np.hstack([s.Zs, s.Xs[S].fillna(bm).to_numpy(), s.Xs[S].isna().to_numpy(float)])
        k = "full_" + "+".join(S); m = s.__dict__.setdefault("cache", {}); f = m.get(k) or m.setdefault(k, s.fit(k, full))
        B = np.stack([Ridge(alpha=100.).fit(s.Zs[tr][s.Xs.loc[tr, g].notna()], s.Xs.loc[tr, g].dropna()).predict(s.Zt) for g in S], 1)
        if W is not None:
            R = s.rank_t(T); W = W if isinstance(W, list) else [W, W]        # 靠数据猜的对应，两半病人各用各的
            for i, g in enumerate(S):
                if W[0][i].sum() + W[1][i].sum() > 1e-9:
                    o = np.full(len(R), np.nan)
                    for h in (0, 1):
                        q = nodes(s.rank_ref(T, h), W[h][i][:, None])[:, 0]
                        if W[h][i].sum() > 1e-9 and (~np.isnan(q)).sum() > 1:
                            o[s.half == h] = wqmap(nodes(R[s.half == h], W[h][i][:, None])[:, 0], q, s.Xs.loc[tr, g].to_numpy())
                    B[:, i] = np.where(np.isnan(o), B[:, i], o)
        return f(np.hstack([s.Zt, B, np.zeros((len(B), len(S)))]))

    def profile(s, S, T):
        """不用知识的数据线索：测验与各共有字段的秩相关画像之差，两半病人各算一份（只用能拿到的无标签病人）。"""
        p = lambda X, L: np.nan_to_num(np.array([[X[f].corr(X[c], method="spearman") if X[[f, c]].dropna().shape[0] > 2 else 0. for c in s.sh] for f in L]))
        a = p(s.Xs[s.tr], S); return [((a[:, None] - p(s.Xt.iloc[q], T)[None]) ** 2).sum(-1) for q in s.ref]


class Graph:
    def __init__(s, path, thr=.5):
        g = json.load(open(path)); s.T, s.N = g["tests"], g["nodes"]; s.E, s.P = np.array(g["edge"]), np.array(g["pair"]); s.thr = thr

    def w(s, tests, perm=None):
        """测验 → 节点边权：低于阈值的边不要；只保留至少连到两边测验的节点由调用方处理。"""
        i = [s.T.index(f) for f in tests]; E = np.where(s.E >= s.thr, s.E, 0); return E[perm[i]] if perm is not None else E[i]

    def shared(s, S, T, perm=None):
        a, b = s.w(S, perm), s.w(T, perm); k = (a.sum(0) > 0) & (b.sum(0) > 0); a, b = a[:, k], b[:, k]
        if k.sum():        # 连到同一组测验的节点是重复的，合并
            _, u = np.unique(np.vstack([a, b]).round(1) > 0, axis=1, return_index=True); a, b = a[:, np.sort(u)], b[:, np.sort(u)]
        return a, b

    def idf_sim(s, S, T):
        """经节点两跳的相似度：节点按特异性加权（连到的测验越多权重越低），再取余弦。"""
        d = np.log(len(s.T) / np.maximum(s.E.sum(0), 1e-9)); V = s.E * np.clip(d, 0, None); V = V / np.linalg.norm(V, axis=1, keepdims=True); i = lambda q: [s.T.index(f) for f in q]; return V[i(S)] @ V[i(T)].T

    def communities(s):
        """同功能图的连通分量（社区），每个社区是一个功能坐标。"""
        from scipy.sparse.csgraph import connected_components
        c = connected_components(s.P >= .5, directed=False)[1]; return np.eye(c.max() + 1)[c]

    def comm(s, S, T, perm=None):
        C = s.communities(); C = C if perm is None else C[perm]; a, b = (C[[s.T.index(f) for f in q]] for q in (S, T)); k = (a.sum(0) > 0) & (b.sum(0) > 0); return a[:, k], b[:, k]
