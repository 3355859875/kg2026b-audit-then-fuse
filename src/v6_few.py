"""V6 服务器作业：目标人群只有 n 名无标签病人时，知识对应还比靠数据猜对应强多少。用法：python v6_few.py <场景> <3|30> <种子数> <重复起> <重复止>；只存概率。

目标病人分两半：一半只当“能拿到的无标签病人池”，从中抽 n 人找对应、做校准；另一半只用来评估，两半互换。每个 n 重复抽多次。
知识：LLM 的一对一对应。猜：测验与共有字段的秩相关画像；guess 逐项取最近，guess11 加一对一约束（和知识同样的约束）。
"""
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from v6_core import *
from v6_run import SHARED, site
NS = (5, 10, 20, 40, 80, 160)


def run(t, k, ns, r0, r1):
    s, src = site(Bank(), t, SHARED[k], SEEDS[:ns]); sv, tv = (V2, V3) if src == "old" else (V3, V2); A = json.load(open("in/know.json"))["o2n" if src == "old" else "n2o"]
    if "AIBL" in t:
        old = ["lm_imm", "lm_del"]; A = {f: g for f, g in A.items() if (g if src == "old" else f) in old}; tv = list(A); sv = old if src == "old" else V3
    tr, bm = s.tr, s.Xs.loc[s.tr, sv].mean(); f = s.fit("full", np.hstack([s.Zs, s.Xs[sv].fillna(bm).to_numpy(), s.Xs[sv].isna().to_numpy(float)]))
    reg = np.stack([Ridge(alpha=100.).fit(s.Zs[tr][s.Xs.loc[tr, g].notna()], s.Xs.loc[tr, g].dropna()).predict(s.Zt) for g in sv], 1); n = len(s.Xt); zero = np.zeros((n, len(sv)))
    cs = lambda X, L: np.nan_to_num(np.array([[X[a].corr(X[c], method="spearman") if X[[a, c]].dropna().shape[0] > 2 else 0. for c in s.sh] for a in L])); ps = cs(s.Xs[tr], sv)

    def feat(M, pool, idx):
        B = reg[idx].copy()
        for j, g in enumerate(sv):
            c = [wqmap(s.Xt[a].to_numpy()[idx], s.Xt[a].to_numpy()[pool], s.Xs.loc[tr, g].to_numpy()) for a, b in M.items() if b == g and s.Xt[a].iloc[pool].notna().sum() > 1]
            if c:
                c = np.vstack(c); m = np.where(np.isnan(c).all(0), B[:, j], np.nanmean(np.vstack([c, np.where(np.isnan(c).all(0), 0., np.nan)]), 0)); B[:, j] = m
        return np.hstack([s.Zt[idx], B, zero[idx]])
    F, tag = [np.hstack([s.Zt, reg, zero])], [("reg", 0, 0, None)]; hit = []
    for r in range(r0, r1):
        for h in (0, 1):
            U, E = np.where(s.half != h)[0], np.where(s.half == h)[0]
            for m in (*NS, len(U)):
                pool = np.random.RandomState(1000 + r).permutation(U)[:m] if m < len(U) else U
                if m > len(U) or (m == len(U) and r > 0):
                    continue
                D = ((cs(s.Xt.iloc[pool], tv)[:, None] - ps[None]) ** 2).sum(-1); I, J = linear_sum_assignment(D); G = {"know": A, "guess": {a: sv[D[i].argmin()] for i, a in enumerate(tv)}, "guess11": {tv[i]: sv[j] for i, j in zip(I, J)}}
                for a, M in G.items():
                    F.append(feat(M, pool, E)); tag.append((a, m if m < len(U) else 9999, r, E)); hit.append((a, m if m < len(U) else 9999, r, h, np.mean([M.get(x) == A[x] for x in A])))
    P = f(np.vstack(F)); o, c = {}, 0
    for q, (a, m, r, E) in zip(F, tag):
        p = P[:, c:c + len(q)]; c += len(q); key = f"{a}__{m}__{r}"
        if E is None:
            o[key] = p
        else:
            o.setdefault(key, np.zeros((ns, n, 3)))[:, E] = p
    np.savez_compressed(f"out/few_{t}_{k}_{r0}.npz", hit=np.array(hit, dtype=object).astype(str), **{a: b.astype(np.float32) for a, b in o.items()}); print("完成", t, k, r0, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; run(a[0], a[1], *map(int, a[2:]))
