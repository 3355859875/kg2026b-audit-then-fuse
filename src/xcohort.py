"""V4-D：NACC 新测验病人训练，直接诊断外部队列 ADNI / AIBL（它们用旧测验）。对应关系沿用 V3，不重新选。登记见作业 README。

export <目录> 导出去标识特征（服务器用 v3_server.sh 训练）；summary <预测目录> 汇总统计。
"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
import soft_prior as sp
from align_xver import V2, V3, fill, linmap, load, pair, qmap
from common import DATA, RESULTS, SEEDS, SPLITS, T4_DATA, load_inputs, metrics

OUT = RESULTS / "v4_external"; TREES = ("xgb", "lgbm", "rf")
FAQ = [f"faq_{x}" for x in ("BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE", "MEALPREP", "EVENTS", "PAYATTN", "REMDATES", "TRAVEL")]
NPI = [f"npiq_{x}" for x in ("DEL", "HALL", "AGIT", "DEPD", "ANX", "ELAT", "APA", "DISN", "IRR", "MOT", "NITE", "APP")]
SHARED = {"ADNI": ["age", "gender", "education", "apoe", "gds", "trailA", "trailB", "animal"] + NPI + FAQ, "AIBL": ["age", "gender", "apoe"]}
TESTS = {"ADNI": V2, "AIBL": ["lm_imm", "lm_del"]}


def table(d):
    """整个队列的原始值（按 inputs.npz 的顺序），统一编码；负数为缺失码。"""
    data, _, _ = load_inputs(d)
    raw = sp.raw_frame(d) if d != "AIBL" else (lambda q: q.set_index(q["filename"].astype(str).str.strip()))(pd.concat([pd.read_csv(T4_DATA / "cohorts/AIBL" / f) for f in ("NC.csv", "MCI.csv", "AD.csv")]).rename(columns=lambda c: c.lstrip("\ufeff")))
    q = raw.loc[[r.split(":", 2)[2] for s in SPLITS for r in data[s]["record"]]].reset_index(drop=True)
    cols = [c for c in dict.fromkeys(SHARED["ADNI"] + V2 + V3) if c in q]
    X = pd.DataFrame({c: q[c].map({"male": 1., "female": 0.}) if c == "gender" else pd.to_numeric(q[c], errors="coerce") for c in cols}).astype(float)
    X = X.where(X >= 0); X["apoe"] = X["apoe"].clip(upper=1)
    if d == "ADNI":
        for f in FAQ:
            X[f] = X[f].map({0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 3})
    return X, np.concatenate([data[s]["y"] for s in SPLITS]), np.concatenate([data[s]["patient"] for s in SPLITS])


def build(d):
    R, _, _ = load(); g = np.concatenate([R[s]["gen"] for s in SPLITS]); sp_ = np.concatenate([[s] * len(R[s]["y"]) for s in SPLITS])
    N, yN, _ = table("NACC"); T, yT, pT = table(d); sh, tests = SHARED[d], TESTS[d]
    rows = {"src_train": (g == "new") & (sp_ == "train"), "src_val": (g == "new") & (sp_ == "val")}; tr = rows["src_train"]
    mu, sd, bm = N.loc[tr, sh].mean(), N.loc[tr, sh].std() + 1e-6, N.loc[tr, V3].mean()
    S = lambda X: np.hstack([((X[sh] - mu) / sd).fillna(0).to_numpy(), X[sh].isna().to_numpy(float)])
    n = len(T); half = np.random.RandomState(0).permutation(n) % 2
    F = {"full": {k: np.hstack([S(N[m]), N.loc[m, V3].fillna(bm).to_numpy(), N.loc[m, V3].isna().to_numpy(float)]) for k, m in rows.items()},
         "drop": {**{k: S(N[m]) for k, m in rows.items()}, "ext": S(T)}}
    reg = pd.DataFrame({f: Ridge(alpha=100.).fit(S(N[tr])[N.loc[tr, f].notna()], N.loc[tr, f].dropna()).predict(S(T)) for f in V3})
    A = {f: a for f, a in json.load(open(DATA / "kb/align1to1_Qwen3.5-9B.json"))["n2o"].items() if f in tests}
    B = T[tests]; src = N.loc[tr, V3]

    def Q(f, to):      # 用另一半病人的无标签分数校准
        o = np.full(n, np.nan); v = B[f].to_numpy()
        for h in (0, 1):
            o[half == h] = qmap(v[half == h], v[half != h], src[to].to_numpy())
        return o
    num = sh; prof = lambda b, X: pd.DataFrame({f: [b[f].reset_index(drop=True).corr(X[c].reset_index(drop=True), method="spearman") for c in num] for f in b}).fillna(0)
    ps, pt = prof(src, N.loc[tr]), prof(B, T); guess = {f: min(V3, key=lambda t: float(((pt[f] - ps[t]) ** 2).sum())) for f in tests}
    pack = lambda b: np.hstack([S(T), b.to_numpy(), np.zeros((n, 7))]); mk = lambda m: pack(fill(B, m, reg, V3))
    arms = {"reg": pack(reg), "know_q": mk({f: (a["match"], Q(f, a["match"])) for f, a in A.items()}),
            "know": mk({f: (a["match"], linmap(B[f].to_numpy(), a["range"])) for f, a in A.items()}), "datacorr": mk({f: (t, Q(f, t)) for f, t in guess.items()})}
    for s in SEEDS:
        rs = np.random.RandomState(500 + s)
        while True:
            pm = list(rs.permutation(V3)[:len(tests)])
            if all(A[f]["match"] != t for f, t in zip(tests, pm)):
                break
        arms[f"shuffleq_{s}"] = mk({f: (t, Q(f, t)) for f, t in zip(tests, pm)})
    # 参考：NACC 旧病人直接训练，测验同名
    o = {"src_train": (g == "old") & (sp_ == "train"), "src_val": (g == "old") & (sp_ == "val")}; om = N.loc[o["src_train"], tests].mean()
    P = lambda X: np.hstack([S(X), X[tests].fillna(om).to_numpy(), X[tests].isna().to_numpy(float)]); F["old"] = {**{k: P(N[m]) for k, m in o.items()}, "ext": P(T)}
    y = {**{k: yN[m] for k, m in rows.items()}, "ext": yT}; yo = {k: yN[m] for k, m in o.items()}
    return F, arms, y, yo, pT, {"n": {k: len(v) for k, v in y.items()}, "datacorr": guess, "know": {f: a["match"] for f, a in A.items()}, "目标缺失率": B.isna().mean().round(3).to_dict()}


def export(out):
    for d in SHARED:
        F, arms, y, yo, _, info = build(d); OUT.mkdir(exist_ok=True, parents=True); json.dump(info, open(OUT / f"info_{d}.json", "w"), indent=1, ensure_ascii=False); print(d, info)
        Z = {f"y_{k}": v for k, v in y.items()}
        for fs in ("full", "drop"):
            Z.update({f"{fs}__{k}": F[fs][k] for k in ("src_train", "src_val")})
        Z.update({f"arm__full__ext__{a}": v for a, v in arms.items()}); Z["arm__drop__ext__drop"] = F["drop"]["ext"]
        fl = lambda Z: {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in Z.items()}
        assert all(np.isfinite(v).all() for v in Z.values()); np.savez_compressed(f"{out}/{d}.npz", **fl(Z))
        np.savez_compressed(f"{out}/{d}old.npz", **fl({"y_src_train": yo["src_train"], "y_src_val": yo["src_val"], "y_ext": y["ext"], "old__src_train": F["old"]["src_train"], "old__src_val": F["old"]["src_val"], "arm__old__ext__old": F["old"]["ext"]}))


def summary(src):
    rows, tasks = [], []
    for d in SHARED:
        _, y, pat = table(d); P = {}
        for tag, fs in ((d, "full"), (d, "drop"), (d + "old", "old")):
            for m in TREES:
                z = np.load(f"{src}/pred_{tag}_{fs}_{m}.npz")
                for a in z.files:
                    P[a.split("__")[0]] = P.get(a.split("__")[0], 0) + z[a] / 3
        for a, p in P.items():
            m = pd.DataFrame([metrics(y, q) for q in p]); rows.append(dict(target=d, arm=a, f1=m.f1.mean(), f1_sd=m.f1.std(), auc=m.auc.mean(), auc_sd=m.auc.std()))
        for fam, bs in (("主判定", ("drop", "reg")), ("知识内容", ("datacorr", "shuffleq")), ("参考", ("know", "old"))):
            tasks += [(fam, d, "know_q", b, k, y, pat, P["know_q"], P[b]) for b in bs for k in ("f1", "auc")]
    with Pool(8) as pool:
        B = pd.DataFrame(pool.map(pair, tasks))
    for fam, g in B.groupby("family"):
        p = g.p_value.sort_values(); B.loc[p.index, "holm_p"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    B["成立"] = (B.holm_p < .05) & (B.difference > 0); A = pd.DataFrame(rows)
    A.to_csv(OUT / "指标.csv", index=False); B.to_csv(OUT / "配对.csv", index=False); print(A.round(4).to_string()); print(B.round(4).to_string())


if __name__ == "__main__":
    {"export": export, "summary": summary}[sys.argv[1]](sys.argv[2])
