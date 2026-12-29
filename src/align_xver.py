"""S5：测验换代实验。来源代病人训练，目标代病人测试；知识只提供“新测验对应哪个旧测验、分数范围”。

prep 写 LLM 输入（只有字段说明）；export 导出去标识特征，在服务器上用 v3_server.sh 训练；summary 汇总与配对统计。登记见作业 README「第三版 V3」。
用法（在 src/ 下）：~/.local/bin/uv run python align_xver.py prep | export <输出目录> | summary <val|test> [模型]
"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from fast_paired import paired_comparison
from common import DATA, RESULTS, SEEDS, SPLITS, load_inputs, metrics

V2 = ["boston", "lm_imm", "lm_del", "digitF", "digitFL", "digitB", "digitBL"]
V3 = ["mint", "craft_imm", "craft_del", "numberF", "numberFL", "numberB", "numberBL"]
OUT = RESULTS / "v3_align"
TREES = ("xgb", "lgbm", "rf")


def load():
    """x 反标准化回原始分；缺失置 NaN。返回每个划分的 DataFrame、标签、代别。"""
    data, names, mod = load_inputs("NACC")
    clin = json.load(open(DATA / "prior/NACC/meta.json"))["clinical"]
    pz = np.load(DATA / "prior/NACC/prior.npz")
    R = {}
    for s in SPLITS:
        X = pd.DataFrame(data[s]["x"], columns=names).astype(float)
        M = pd.DataFrame(pz[f"miss_{s}"], columns=clin).astype(bool)
        for c in clin:
            X.loc[M[c], c] = np.nan
        new = X.craft_imm.notna() & X.lm_memtime.isna()
        old = X.craft_imm.isna() & X.lm_imm.notna()
        R[s] = dict(X=X, y=data[s]["y"], gen=np.where(new, "new", np.where(old, "old", "x")), patient=data[s]["patient"])
    return R, clin, names


def descriptions():
    d = {r["field"]: r["description"] for r in json.load(open(DATA / "kb/fields_NACC.json"))}
    for f in ("craft_imm", "craft_del"):   # 原说明写成 verbatim 0-44，数据实际是 paraphrase 计分（0-25）
        d[f] = d[f].replace("(verbatim units), raw score 0-44 (observed 0-25 here)", "(paraphrase story units recalled), raw score 0-25")
    return {k: v.replace(" (UDS v3)", "") for k, v in d.items()}


def prep():
    D = descriptions()
    for name, src, tgt in (("o2n", V2, V3), ("n2o", V3, V2)):
        old = [f for f in D if f not in tgt and f != ("Fwords" if name == "o2n" else "lm_memtime")]
        rs = np.random.RandomState(0); rs.shuffle(old)
        q = {"new": [{"field": f, "description": D[f]} for f in tgt], "old": [{"field": f, "description": D[f]} for f in old]}
        json.dump(q, open(DATA / f"kb/align_{name}.json", "w"), indent=1)
        print(name, len(old), "个候选")


def battery_raw(R):
    """14 个换代测验的原始分（可用值），与 R 同行。"""
    import soft_prior as sp
    raw = sp.raw_frame("NACC"); data, _, _ = load_inputs("NACC"); out = {}
    for s in SPLITS:
        q = raw.loc[[r.split(":", 2)[2] for r in data[s]["record"]]].reset_index(drop=True)
        out[s] = pd.DataFrame({f: [sp.usable(v, "NACC") for v in q[f]] for f in V2 + V3}, dtype=float)
        out[s] = out[s].where(out[s] >= 0)
    return out


def linmap(v, r):
    return r[2] + (v - r[0]) / (r[1] - r[0]) * (r[3] - r[2])


def qmap(v, a, b):
    """把 v 从分布 a（目标代无标签训练病人）映到分布 b（来源代）。"""
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    q = (np.searchsorted(a, v, "left") + np.searchsorted(a, v, "right")) / 2 / len(a)
    return np.where(np.isnan(v), np.nan, np.quantile(b, np.clip(q, 0, 1)))


def fill(Bt, votes, reg, src):
    """votes: {新测验: (旧测验, 换算后的数组)}；多个新测验指向同一旧测验取平均，没有着落的用回归填补。"""
    out = reg.copy()
    for f in src:
        c = [v for (g, v) in votes.values() if g == f]
        if c:
            m = np.nanmean(np.vstack([np.vstack(c), np.full(len(reg), np.nan)[None]]), axis=0)
            out[f] = np.where(np.isnan(m), reg[f], m)
    return out


def build(direction, llm="Qwen3.5-9B", confirm=False):
    """confirm=True：V4-A 独立确认，评估目标代训练划分的病人，校准改用目标代验证 + 测试病人的无标签分数。"""
    R, clin, names = load(); B = battery_raw(R)
    src, tgt, gs, gt = (V2, V3, "old", "new") if direction == "o2n" else (V3, V2, "new", "old")
    tr = R["train"]; S, T = tr["gen"] == gs, tr["gen"] == gt
    miss = tr["X"][clin].isna()
    shared = [c for c in names if c not in V2 + V3 and (c.startswith("mri_") or (miss.loc[S, c].mean() < .5 and miss.loc[T, c].mean() < .5))]
    mu = tr["X"].loc[S, shared].mean()
    if confirm:
        R["pool"] = {k: (pd.concat([R["val"][k], R["test"][k]], ignore_index=True) if k == "X" else np.concatenate([R["val"][k], R["test"][k]])) for k in R["val"]}
        B["pool"] = pd.concat([B["val"], B["test"]], ignore_index=True)
    EV = ("confirm",) if confirm else ("val", "test")
    parts = {"src_train": ("train", gs), "src_val": ("val", gs), "tgt_un": ("train", gt), "val": ("val", gt), "test": ("test", gt)}
    if confirm:
        parts = {"src_train": ("train", gs), "src_val": ("val", gs), "tgt_un": ("pool", gt), "confirm": ("train", gt)}
    sh, bat_s, bat_t, y, pat = {}, {}, {}, {}, {}
    for k, (s, g) in parts.items():
        m = R[s]["gen"] == g; X = R[s]["X"].loc[m, shared]
        sh[k] = np.hstack([X.fillna(mu).to_numpy(), X[[c for c in shared if c in clin]].isna().to_numpy(float)])
        bat_s[k], bat_t[k] = B[s].loc[m, src].reset_index(drop=True), B[s].loc[m, tgt].reset_index(drop=True)
        if k != "tgt_un":
            y[k], pat[k] = R[s]["y"][m], R[s]["patient"][m]
    bm = bat_s["src_train"].mean()
    pack = lambda k, b, flag: np.hstack([sh[k], b.fillna(bm).to_numpy(), flag])
    F = {"full": {k: pack(k, bat_s[k], bat_s[k].isna().to_numpy(float)) for k in ("src_train", "src_val")},
         "drop": {k: sh[k] for k in ("src_train", "src_val", *EV)}}
    # 回归填补：来源代病人上用共有字段预测每个旧测验
    sc = (sh["src_train"].mean(0), sh["src_train"].std(0) + 1e-6); zs = lambda k: (sh[k] - sc[0]) / sc[1]
    regs = {f: Ridge(alpha=100.).fit(zs("src_train")[bat_s["src_train"][f].notna()], bat_s["src_train"][f].dropna()) for f in src}
    reg = {k: pd.DataFrame({f: regs[f].predict(zs(k)) for f in src}) for k in EV}
    A = json.load(open(DATA / f"kb/align1to1_{llm}.json"))[direction]
    # 无知识、靠无标签目标病人猜对应：与共有数值字段的相关谱最接近的旧测验
    num = [c for c in shared if c in clin]
    prof = lambda k, b, m, u="train": pd.DataFrame({f: [pd.Series(b[f].to_numpy()).corr(pd.Series(R[u]["X"].loc[m, c].to_numpy()), method="spearman") for c in num] for f in b}).fillna(0)
    un = "pool" if confirm else "train"
    ps, pt = prof("src_train", bat_s["src_train"], S), prof("tgt_un", bat_t["tgt_un"], R[un]["gen"] == gt, un)
    guess = {f: min(src, key=lambda g: float(((pt[f] - ps[g]) ** 2).sum())) for f in tgt}
    arms = {"miss": {}, "mean": {}, "reg": {}, "know": {}, "know_q": {}, "datacorr": {}, "crosswalk": {}}
    zero = lambda k: np.zeros((len(sh[k]), len(src)))
    for k in EV:
        n = len(sh[k]); blank = pd.DataFrame(np.nan, index=range(n), columns=src)
        arms["miss"][k] = pack(k, blank, np.ones((n, len(src))))
        arms["mean"][k] = pack(k, blank, zero(k))
        arms["reg"][k] = pack(k, reg[k], zero(k))
        ok = {f: a for f, a in A.items() if a["match"] in src and a["range"][1] > a["range"][0]}
        arms["know"][k] = pack(k, fill(bat_t[k], {f: (a["match"], linmap(bat_t[k][f].to_numpy(), a["range"])) for f, a in ok.items()}, reg[k], src), zero(k))
        Q = lambda f, g: qmap(bat_t[k][f].to_numpy(), bat_t["tgt_un"][f].to_numpy(), bat_s["src_train"][g].to_numpy())
        arms["know_q"][k] = pack(k, fill(bat_t[k], {f: (a["match"], Q(f, a["match"])) for f, a in ok.items()}, reg[k], src), zero(k))
        arms["datacorr"][k] = pack(k, fill(bat_t[k], {f: (g, Q(f, g)) for f, g in guess.items()}, reg[k], src), zero(k))
        arms["crosswalk"][k] = pack(k, bat_s[k], bat_s[k].isna().to_numpy(float))

    def shuffled(k, seed, calib=False):   # 同样的范围换算，对应关系随机错位
        rs = np.random.RandomState(500 + seed); r = {f: a["range"] for f, a in ok.items()}; fs = list(r)
        true = [ok[f]["match"] for f in fs]
        while True:
            pm = list(rs.permutation(true))
            if all(a != b for a, b in zip(pm, true)):
                break
        rng_old = {ok[f]["match"]: r[f][2:] for f in fs}
        if calib:
            return pack(k, fill(bat_t[k], {f: (g, qmap(bat_t[k][f].to_numpy(), bat_t["tgt_un"][f].to_numpy(), bat_s["src_train"][g].to_numpy())) for f, g in zip(fs, pm)}, reg[k], src), zero(k))
        return pack(k, fill(bat_t[k], {f: (g, linmap(bat_t[k][f].to_numpy(), (*r[f][:2], *rng_old[g]))) for f, g in zip(fs, pm)}, reg[k], src), zero(k))

    # DemRKG 式 0/1 实体：LLM 第一轮（只读说明）的方向与切点
    kb = {r["field"]: r for r in json.load(open(DATA / "kb/kb_Qwen3.5-9B_NACC.json"))}
    ents = sorted({kb[f]["seed_entity"] for f in V2 + V3 if f in kb})

    def ent(k, b):
        E = np.zeros((len(b), len(ents)))
        for f in b:
            l = kb[f]["llm"]; hit = (b[f] > l["cutoff"]) if l["direction"].startswith("higher") else (b[f] < l["cutoff"])
            E[:, ents.index(kb[f]["seed_entity"])] = np.maximum(E[:, ents.index(kb[f]["seed_entity"])], hit.to_numpy(float))
        return np.hstack([sh[k], E])
    F["ent"] = {**{k: ent(k, bat_s[k]) for k in ("src_train", "src_val")}, **{k: ent(k, bat_t[k]) for k in EV}}
    info = {"n": {k: len(v) for k, v in y.items()}, "shared": len(num), "llm": {f: a["match"] for f, a in A.items()}, "datacorr": guess}
    return F, arms, shuffled, y, pat, info


def export(out, confirm="", llm="Qwen3.5-9B"):
    """导出去标识特征给服务器：只有特征数组和标签，不含病人号、记录号、列名。"""
    for direction in ("o2n", "n2o"):
        F, arms, shuffled, y, pat, info = build(direction, llm, bool(confirm))
        d = OUT / direction; d.mkdir(parents=True, exist_ok=True)
        json.dump(info, open(d / f"info_{llm}{confirm and '_confirm'}.json", "w"), indent=1, ensure_ascii=False)
        Z = {f"y_{k}": v for k, v in y.items()}
        for fs in F:
            Z.update({f"{fs}__{k}": F[fs][k] for k in ("src_train", "src_val")})
            for k in (("confirm",) if confirm else ("val", "test")):
                if fs == "full":
                    Z.update({f"arm__full__{k}__{a}": v[k] for a, v in arms.items()})
                    Z.update({f"arm__full__{k}__shuffle_{s}": shuffled(k, s) for s in SEEDS})
                    Z.update({f"arm__full__{k}__shuffleq_{s}": shuffled(k, s, True) for s in SEEDS})
                else:
                    Z[f"arm__{fs}__{k}__{fs}"] = F[fs][k]
        np.savez_compressed(f"{out}/{direction}.npz", **{k: v.astype(np.float32) if v.dtype == float else v for k, v in Z.items()})
        print(direction, info, flush=True)


FAMILIES = (("主判定", "know_q", ("drop", "reg")), ("知识内容", "know_q", ("datacorr", "shuffleq")),
            ("原主方法", "know", ("drop", "reg")), ("参考", "know_q", ("miss", "ent", "know", "crosswalk")))


def pair(t):
    fam, d, a, b, met, y, pat, pa, pb = t
    r = paired_comparison(y, pat, pa, pb, met, 2000, np.random.default_rng(2026))
    return dict(family=fam, direction=d, a=a, b=b, metric=met, **{k: v for k, v in r.items() if np.isscalar(v)})


def summary(split, llm="Qwen3.5-9B"):
    rows, tasks = [], []
    for d in ("o2n", "n2o"):
        P = {}
        R, _, _ = load(); R["confirm"] = R["train"]; m = R[split]["gen"] == ("new" if d == "o2n" else "old"); y, pat = R[split]["y"][m], R[split]["patient"][m]
        for fs in ("full", "drop", "ent"):
            for name in TREES:   # 服务器输出，三种树模型取概率均值
                z = np.load(OUT / d / f"pred_{'confirm_' if split == 'confirm' else ''}{d}_{fs}_{name}.npz")
                for a in z.files:
                    if a.endswith("__" + split):
                        P[a.split("__")[0]] = P.get(a.split("__")[0], 0) + z[a] / 3
        if d == "n2o":
            P.pop("crosswalk")   # 旧病人的新测验全缺，没有官方换算值
        for a, p in P.items():
            m = pd.DataFrame([metrics(y, q) for q in p])
            rows.append(dict(direction=d, arm=a, f1=m.f1.mean(), f1_sd=m.f1.std(), auc=m.auc.mean(), auc_sd=m.auc.std()))
        for fam, a, bs in FAMILIES:
            tasks += [(fam, d, a, b, met, y, pat, P[a], P[b]) for b in bs if b in P for met in ("f1", "auc")]
    with Pool(8) as pool:
        pairs = pool.map(pair, tasks)
    A, B = pd.DataFrame(rows), pd.DataFrame(pairs)
    B["holm_p"] = np.nan
    for fam, g in B.groupby("family"):
        p = g.p_value.sort_values(); B.loc[p.index, "holm_p"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    tag = f"{split}" + ("" if llm == "Qwen3.5-9B" else f"_{llm}")
    A.to_csv(OUT / f"指标_{tag}.csv", index=False); B.to_csv(OUT / f"配对_{tag}.csv", index=False)
    if split != "val":   # 与上一阶段（验证 → 测试 → 独立确认）的方向核对
        v = pd.read_csv(OUT / f"配对_{'val' if split == 'test' else 'test'}.csv").set_index(["family", "direction", "b", "metric"]).difference
        B["val_diff"] = [v[k] for k in zip(B.family, B.direction, B.b, B.metric)]
        B["成立"] = (B.holm_p < .05) & (B.difference > 0) & (B.val_diff > 0)
        B.to_csv(OUT / f"配对_{tag}.csv", index=False)
    print(A.round(4).to_string()); print(B.round(4).to_string())


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep":
        prep()
    elif c == "export":
        export(*sys.argv[2:])
    else:
        summary(*sys.argv[2:])
