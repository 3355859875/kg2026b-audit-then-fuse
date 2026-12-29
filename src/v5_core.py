"""V5：构成感知的知识校准（CMC）。知识给出测验对应，再在“两边病人构成可能不同”的前提下，用目标人群的无标签数据校准分数。

思路：直接做分位数映射等于假设两边 NC / MCI / 痴呆比例相同。CMC 交替两步：① 用当前预测和 EM 估计目标人群的类别比例；
② 按该比例给来源病人加权，再把目标分数映射到加权后的来源分布。全程不用目标标签；每个病人只用另一半病人的无标签数据。
"""
import json, multiprocessing as mp, os
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("BASE_THREADS", "3"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import itertools
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from v3_models import GRIDS, SEEDS, make

V2 = ["boston", "lm_imm", "lm_del", "digitF", "digitFL", "digitB", "digitBL"]
V3 = ["mint", "craft_imm", "craft_del", "numberF", "numberFL", "numberB", "numberBL"]
LIBS = ("xgb", "lgbm", "rf"); _M = {}


# ---------- 每种库一个常驻进程（同一进程混用 OpenMP 会崩） ----------
def _fit(name, key, X, y, V, yv, seeds):
    from sklearn.metrics import roc_auc_score
    grid = [dict(zip(GRIDS[name], v)) for v in itertools.product(*GRIDS[name].values())]
    sc = [roc_auc_score(yv, make(name, g, SEEDS[0]).fit(X, y).predict_proba(V), multi_class="ovr") for g in grid]; g = grid[int(np.argmax(sc))]
    _M[key] = [make(name, g, s).fit(X, y) for s in seeds]; oof = np.zeros((len(y), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        oof[b] = make(name, g, SEEDS[0]).fit(X[a], y[a]).predict_proba(X[b])
    return oof


def _pred(key, X):
    return np.stack([m.predict_proba(X) for m in _M[key]])


class Bank:
    def __init__(self):
        self.p = {n: ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) for n in LIBS}

    def fit(self, key, X, y, V, yv, seeds):
        f = [self.p[n].submit(_fit, n, key, X, y, V, yv, seeds) for n in LIBS]; return sum(q.result() for q in f) / 3

    def pred(self, key, X):
        f = [self.p[n].submit(_pred, key, X) for n in LIBS]; return sum(q.result() for q in f) / 3


# ---------- 校准与类别比例估计 ----------
def bcts(p, y):
    """偏置校正的温度缩放（只用来源人群的折外预测），EM 估计比例前需要概率可信。"""
    L = np.log(np.clip(p, 1e-6, 1)); Y = np.eye(3)[y]

    def nll(t):
        z = L * np.exp(t[0]) + np.r_[t[1:], 0]; z -= z.max(1, keepdims=True); return -np.mean((Y * (z - np.log(np.exp(z).sum(1, keepdims=True)))).sum(1))
    t = minimize(nll, np.zeros(3), method="L-BFGS-B").x

    def f(q):
        z = np.log(np.clip(q, 1e-6, 1)) * np.exp(t[0]) + np.r_[t[1:], 0]; z = np.exp(z - z.max(-1, keepdims=True)); return z / z.sum(-1, keepdims=True)
    return f


def em(p, ps, alpha=0.0, it=500):
    """Saerens EM；alpha 为 Dirichlet 先验强度（占样本量的比例，中心在来源比例），防止比例跑到边界。"""
    q = ps.copy(); n = len(p)
    for _ in range(it):
        r = p * (q / ps); r /= r.sum(1, keepdims=True); q2 = (r.sum(0) + alpha * n * ps) / (n * (1 + alpha))
        if np.abs(q2 - q).max() < 1e-7:
            break
        q = q2
    return q


def wqmap(v, a, b, w=None):
    """目标分数 v 按目标人群分布 a 取分位，映到（加权的）来源分布 b。"""
    a = np.sort(a[~np.isnan(a)]); k = ~np.isnan(b); b = b[k]; w = np.ones(len(b)) if w is None else w[k]
    o = np.argsort(b, kind="stable"); b, w = b[o], w[o]; c = (np.cumsum(w) - w / 2) / w.sum()
    q = (np.searchsorted(a, v, "left") + np.searchsorted(a, v, "right")) / 2 / len(a)
    return np.where(np.isnan(v), np.nan, np.interp(q, c, b))


class Scenario:
    """来源人群 → 目标人群。Xs/Xt 为统一编码的原始值表；ms/mt 为各自测验；A 为知识给的 目标测验→来源测验。"""

    def __init__(s, bank, name, Xs, ys, val, Xt, sh, src, tgt, A, seeds):
        s.b, s.name, s.sh, s.src, s.tgt, s.A = bank, name, sh, src, tgt, A; tr = ~val
        s.mu, s.sd = Xs.loc[tr, sh].mean(), Xs.loc[tr, sh].std() + 1e-6; s.bm = Xs.loc[tr, src].mean()
        s.Xs, s.ys, s.Xt = Xs[tr].reset_index(drop=True), ys[tr], Xt.reset_index(drop=True); s.ps = np.bincount(s.ys, minlength=3) / tr.sum()
        full = lambda X: np.hstack([s.S(X), X[src].fillna(s.bm).to_numpy(), X[src].isna().to_numpy(float)])
        O = {"full": bank.fit((name, "full"), full(Xs[tr]), ys[tr], full(Xs[val]), ys[val], seeds), "drop": bank.fit((name, "drop"), s.S(Xs[tr]), ys[tr], s.S(Xs[val]), ys[val], seeds)}
        s.cal = {k: bcts(o, s.ys) for k, o in O.items()}; s.oof = {k: (f1_score(s.ys, o.argmax(1), average="macro"), roc_auc_score(s.ys, o, multi_class="ovr")) for k, o in O.items()}   # 只用来源人群的折外成绩
        Z = s.S(s.Xs); s.r2 = np.mean([cross_val_score(Ridge(alpha=100.), Z[s.Xs[f].notna()], s.Xs[f].dropna(), cv=5, scoring="r2").mean() for f in src])
        s.ridge = {f: Ridge(alpha=100.).fit(Z[s.Xs[f].notna()], s.Xs[f].dropna()) for f in src}
        prof = lambda X, T: pd.DataFrame({f: [X[f].corr(X[c], method="spearman") for c in sh] for f in T}).fillna(0)
        ps, pt = prof(s.Xs, src), prof(s.Xt, tgt); s.guess = {f: min(src, key=lambda g: float(((pt[f] - ps[g]) ** 2).sum())) for f in tgt}

    def S(s, X):
        return np.hstack([((X[s.sh] - s.mu) / s.sd).fillna(0).to_numpy(), X[s.sh].isna().to_numpy(float)])

    def feats(s, X, pool, M, w):
        """X 的特征：测验按 pool 的无标签分布映到加权来源分布；没有对应的来源测验用回归填补。"""
        Z = s.S(X); B = pd.DataFrame({f: s.ridge[f].predict(Z) for f in s.src})
        for g in s.src:
            c = [wqmap(X[f].to_numpy(), pool[f].to_numpy(), s.Xs[g].to_numpy(), w) for f, t in M.items() if t == g]
            if c:
                m = np.nanmean(np.vstack(c + [np.where(np.isnan(np.vstack(c)).all(0), B[g], np.nan)]), 0); B[g] = m
        return np.hstack([Z, B.to_numpy(), np.zeros((len(X), len(s.src)))])

    def run(s, M, idx, mode="cmc", rounds=8, alpha=0.0, prior=None):
        """返回 (种子 × n × 3 概率, 比例校正后的概率, 估计比例)。mode: plain 不加权 | cmc 交替估计 | oracle 用给定比例。"""
        X = s.Xt.iloc[idx].reset_index(drop=True); n = len(X); half = np.random.RandomState(0).permutation(n) % 2; key = (s.name, "full"); P = R = None; pis = []
        for h in (0, 1):
            E, U = X[half == h].reset_index(drop=True), X[half != h].reset_index(drop=True); w = None; pi = s.ps.copy()
            f = lambda D, w: s.feats(D, U, M, w)
            if mode == "oracle":
                pi = prior; w = (pi / s.ps)[s.ys]
            else:
                for _ in range(rounds if mode == "cmc" else 1):
                    new = em(s.cal["full"](s.b.pred(key, f(U, w)).mean(0)), s.ps, alpha); d = np.abs(new - pi).max(); pi = new
                    if mode == "cmc":
                        w = (pi / s.ps)[s.ys]
                    if d < .003:
                        break
            p = s.b.pred(key, f(E, w)); r = s.cal["full"](p) * (pi / s.ps); r /= r.sum(-1, keepdims=True)
            if P is None:
                P, R = np.zeros((len(p), n, 3)), np.zeros((len(p), n, 3))
            P[:, half == h], R[:, half == h] = p, r; pis.append(pi)
        return P, R, np.mean(pis, 0)

    def base(s, idx, arm):
        """不用知识：drop 只用共有字段；reg 回归填补。同样给出 EM 比例校正后的版本。"""
        X = s.Xt.iloc[idx].reset_index(drop=True); n = len(X); half = np.random.RandomState(0).permutation(n) % 2; k = "drop" if arm == "drop" else "full"
        F = s.S(X) if arm == "drop" else np.hstack([s.S(X), np.stack([s.ridge[f].predict(s.S(X)) for f in s.src], 1), np.zeros((n, len(s.src)))])
        p = s.b.pred((s.name, k), F); c = s.cal[k](p); r = np.zeros_like(p)
        for h in (0, 1):
            pi = em(c[:, half != h].mean(0), s.ps); r[:, half == h] = c[:, half == h] * (pi / s.ps)
        return p, r / r.sum(-1, keepdims=True), None


def load_nacc():
    """NACC 两代病人：统一编码的表、标签、病人号、划分、代别。"""
    from align_xver import load
    from common import SPLITS
    from xcohort import table
    R, _, _ = load(); X, y, pat = table("NACC"); return X, y, pat, np.concatenate([[t] * len(R[t]["y"]) for t in SPLITS]), np.concatenate([R[t]["gen"] for t in SPLITS])


def knowledge(d):
    from common import DATA
    return {f: a["match"] for f, a in json.load(open(DATA / "kb/align1to1_Qwen3.5-9B.json"))[d].items()}
