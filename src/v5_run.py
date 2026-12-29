"""V5 服务器作业。用法：python v5_run.py mix <o2n|n2o> <30|3> | dose <o2n|n2o> <子集号...>（开发，只用 NACC）"""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from v5_core import *
FAQ = [f"faq_{x}" for x in ("BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE", "MEALPREP", "EVENTS", "PAYATTN", "REMDATES", "TRAVEL")]
NPI = [f"npiq_{x}" for x in ("DEL", "HALL", "AGIT", "DEPD", "ANX", "ELAT", "APA", "DISN", "IRR", "MOT", "NITE", "APP")]
G = {"D": ["age", "gender"], "E": ["education"], "A": ["apoe"], "N": ["gds"] + NPI, "F": FAQ, "T": ["trailA", "trailB"], "L": ["animal"]}
ALL = [c for g in "DEANTLF" for c in G[g]]
SUB = ["D", "DA", "DEA", "DEAN", "DEAL", "DEAT", "DEAF", "DEANL", "DEANT", "DEATL", "DEANTL", "DEAFL", "DEAFN", "DEANTLF"]      # 共有字段从少到多
MIX = {"ADNI式": (.25, .57, .18), "AIBL式": (.69, .17, .14), "均衡": (1/3, 1/3, 1/3), "痴呆多": (.30, .25, .45), "NC极多": (.85, .10, .05), "自然": None}


def data(d):
    z = np.load(f"in/{d}.npz"); return pd.DataFrame(z["X"].astype(float), columns=z["cols"]), z["y"], z["split"], z["gen"] if "gen" in z.files else None


def score(y, P):
    return np.mean([f1_score(y, p.argmax(1), average="macro") for p in P]), np.mean([roc_auc_score(y, p, multi_class="ovr") for p in P])


def nacc(bank, d, sh, seeds):
    X, y, sp, gen = data("NACC"); gs, gt, s, t = ("old", "new", V2, V3) if d == "o2n" else ("new", "old", V3, V2); a, b = (gen == gs) & (sp != "test"), gen == gt
    return Scenario(bank, d, X[a], y[a], sp[a] == "val", X[b], sh, s, t, json.load(open("in/know.json"))[d], seeds), y[b]


def prior_pred(sc, idx, arm, pi):
    """给不用知识的对照同样的构成信息，保证比较公平。"""
    p = sc.base(idx, arm)[0]; r = sc.cal["drop" if arm == "drop" else "full"](p) * (np.asarray(pi) / sc.ps); return r / r.sum(-1, keepdims=True)


def mix(d, k):
    sc, y = nacc(Bank(), d, ALL if k == "30" else ["age", "gender", "apoe"], SEEDS[:3]); rows = []
    for mn, m in MIX.items():
        for rep in range(3 if m else 1):
            idx = np.arange(len(y))
            if m:
                N = min(600, int(min((y == c).sum() / m[c] for c in range(3)) * .9)); rs = np.random.RandomState(10 + rep); idx = np.concatenate([rs.choice(np.where(y == c)[0], int(N * m[c]), replace=False) for c in range(3)])
            z = y[idx]; true = np.bincount(z, minlength=3) / len(z); out = {}
            out["drop"], out["reg"], out["know_plain"] = sc.base(idx, "drop")[0], sc.base(idx, "reg")[0], sc.run(sc.A, idx, "plain")[0]
            out["know_em"] = sc.run(sc.A, idx, "cmc", alpha=.1)[0]
            for e in (0, .3, .6, .9):      # 构成信息的误差：向来源比例收缩（1 = 完全不知道）
                pi = (1 - e) * true + e * sc.ps; p, r, _ = sc.run(sc.A, idx, "oracle", prior=pi); out[f"know_mix_e{e}"], out[f"know_mix_e{e}+PA"] = p, r
            for j in range(3):             # 随机偏差：对数比例加 0.3 的噪声
                pi = true * np.exp(np.random.RandomState(j).normal(0, .3, 3)); pi /= pi.sum(); out[f"know_mix_noise{j}+PA"] = sc.run(sc.A, idx, "oracle", prior=pi)[1]
            p, r, _ = sc.run(sc.guess, idx, "oracle", prior=true); out["guess_mix+PA"] = r
            out["drop_mix"], out["reg_mix"] = prior_pred(sc, idx, "drop", true), prior_pred(sc, idx, "reg", true)
            for a, p in out.items():
                f, u = score(z, p); rows.append(dict(dir=d, shared=k, mix=mn, rep=rep, n=len(z), arm=a, f1=f, auc=u))
    pd.DataFrame(rows).to_csv(f"out/mix_{d}_{k}.csv", index=False)


def dose(d, ks):
    rows = []; bank = Bank()
    for k in ks:
        k = int(k); sh = [c for g in SUB[k] for c in G[g]]; sc, y = nacc(bank, d, sh, SEEDS[:3]); idx = np.arange(len(y)); r = dict(dir=d, sub=SUB[k], n_shared=len(sh), src_f1_full=sc.oof["full"][0], src_f1_drop=sc.oof["drop"][0], src_auc_full=sc.oof["full"][1], src_auc_drop=sc.oof["drop"][1], r2=sc.r2)
        for a, p in (("drop", sc.base(idx, "drop")[0]), ("reg", sc.base(idx, "reg")[0]), ("know", sc.run(sc.A, idx, "plain")[0])):
            r[f"f1_{a}"], r[f"auc_{a}"] = score(y, p)
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"out/dose_{d}_{ks[0]}.csv", index=False)


def ext(t, ks):
    """外部迁移 × 共有字段子集：只存概率，不算指标。t: ADNI | AIBL | rADNI | rAIBL"""
    from v5_final import setup
    bank = Bank(); P, info = {}, {}
    for k in ks:
        sub = SUB[int(k)]; sc, idx, _ = setup(bank, t, [c for g in sub for c in G[g]], SEEDS[:3]); info[sub] = dict(voi_auc=sc.oof["full"][1] - sc.oof["drop"][1], voi_f1=sc.oof["full"][0] - sc.oof["drop"][0], r2=sc.r2)
        P[f"{sub}__reg"], P[f"{sub}__know"] = sc.base(idx, "reg")[0], sc.run(sc.A, idx, "plain")[0]
    np.savez_compressed(f"out/ext_{t}_{ks[0]}.npz", **P); json.dump(info, open(f"out/ext_{t}_{ks[0]}.json", "w"))


if __name__ == "__main__":
    c, *a = sys.argv[1:]; mix(*a) if c == "mix" else (ext if c == "ext" else dose)(a[0], a[1:])
