"""V5 开发：只用 NACC 两代病人，按不同类别比例重抽样目标人群，比较各种校准。不看 ADNI / AIBL。用法：python v5_dev.py"""
import sys, numpy as np, pandas as pd
from common import RESULTS, metrics
from v5_core import *
from xcohort import SHARED
MIX = {"自然": None, "ADNI式": (.25, .57, .18), "AIBL式": (.69, .17, .14), "均衡": (1/3, 1/3, 1/3), "痴呆多": (.30, .25, .45), "NC极多": (.85, .10, .05)}
if __name__ == "__main__":
    X, y, pat, sp, gen = load_nacc(); bank = Bank(); rows = []; F = {"30项": SHARED["ADNI"], "3项": SHARED["AIBL"]}
    for d, gs, gt, src, tgt in (("o2n", "old", "new", V2, V3), ("n2o", "new", "old", V3, V2)):
        for fn, sh in F.items():
            a, t = (gen == gs) & (sp != "test"), gen == gt
            sc = Scenario(bank, f"{d}{fn}", X[a], y[a], sp[a] == "val", X[t], sh, src, tgt, knowledge(d), SEEDS[:3]); yt = y[t]
            for mn, mix in MIX.items():
                n = len(yt); idx = np.arange(n)
                if mix is not None:
                    N = min(700, int(min((yt == c).sum() / mix[c] for c in range(3)))); rs = np.random.RandomState(1); idx = np.concatenate([rs.choice(np.where(yt == c)[0], int(N * mix[c]), replace=False) for c in range(3)])
                z = yt[idx]; true = np.bincount(z, minlength=3) / len(z)
                out = {"drop": sc.base(idx, "drop"), "reg": sc.base(idx, "reg"), "know_plain": sc.run(sc.A, idx, "plain"), "know_cmc": sc.run(sc.A, idx, "cmc"),
                       "know_cmc_a.1": sc.run(sc.A, idx, "cmc", alpha=.1), "know_oracle": sc.run(sc.A, idx, "oracle", prior=true), "guess_cmc": sc.run(sc.guess, idx, "cmc")}
                for k, (p, r, pi) in out.items():
                    for tag, q in (("", p), ("+PA", r)):
                        m = pd.DataFrame([metrics(z, v) for v in q]).mean(); rows.append(dict(dir=d, shared=fn, mix=mn, n=len(z), arm=k + tag, f1=m.f1, auc=m.auc, pi_err=np.nan if pi is None else np.abs(pi - true).max()))
                print(d, fn, mn, len(z), "估计比例误差", {k: None if v[2] is None else round(float(np.abs(v[2] - true).max()), 3) for k, v in out.items()}, flush=True)
    D = pd.DataFrame(rows); (RESULTS / "v5").mkdir(exist_ok=True); D.to_csv(RESULTS / "v5/dev.csv", index=False)
    for m in ("f1", "auc"):
        print(m); print(D.pivot_table(index="arm", columns=["shared", "dir", "mix"], values=m, sort=False).round(3).T.to_string()); print(D.groupby(["shared", "arm"], sort=False)[m].mean().unstack(0).round(4).to_string())
