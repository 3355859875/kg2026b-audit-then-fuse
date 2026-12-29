"""V5 冻结后的一次性评估。服务器：python v5_final.py run <ADNI|AIBL|rADNI|rAIBL>（只存概率，不算指标）；本机：python v5_final.py summary <概率目录>。

ADNI / AIBL：NACC 新病人训练，诊断外部队列，人群构成用论文公开的招募人数。
rADNI / rAIBL：反方向，用外部队列训练，诊断 NACC 新病人；没有公开构成，只用无标签估计。
"""
import json, sys
import numpy as np, pandas as pd
PUBLISHED = {"ADNI": (200, 400, 200), "AIBL": (768, 133, 211)}     # NC / MCI / 痴呆：ADNI-1 设计招募数；AIBL 基线（Ellis 2009）


def setup(bank, t, sh, seeds):
    from v5_core import V2, V3, Scenario
    from v5_run import data
    X, y, sp, gen = data("NACC"); new = gen == "new"; ext = t.lstrip("r"); K = json.load(open("in/know.json")); E, ye, se, _ = data(ext); tests = V2 if ext == "ADNI" else ["lm_imm", "lm_del"]
    if t[0] == "r":
        A = {f: g for f, g in K["o2n"].items() if g in tests}; a = se != "test"
        return Scenario(bank, t, E[a], ye[a], se[a] == "val", X[new], sh, tests, list(A), A, seeds), np.arange(new.sum()), None
    A = {f: g for f, g in K["n2o"].items() if f in tests}; a = new & (sp != "test")
    return Scenario(bank, t, X[a], y[a], sp[a] == "val", E, sh, V3, tests, A, seeds), np.arange(len(ye)), np.array(PUBLISHED[ext]) / sum(PUBLISHED[ext])


def run(t):
    from v5_core import SEEDS, Bank
    from v5_run import ALL, prior_pred
    sc, idx, pi = setup(Bank(), t, ALL if "ADNI" in t else ["age", "gender", "apoe"], SEEDS); A = sc.A
    P = {"drop": sc.base(idx, "drop")[0], "reg": sc.base(idx, "reg")[0], "know_plain": sc.run(sc.A, idx, "plain")[0], "guess_plain": sc.run(sc.guess, idx, "plain")[0]}
    P["know_em"], P["know_em+PA"], em = sc.run(sc.A, idx, "cmc", alpha=.1)
    sm = lambda M, mode, **k: sc.run(M, idx, mode, **k)
    fs, ts = list(A), list(A.values()); S = {"plain": [], "mix": []}
    for s in range(10):         # 每个种子一套打乱的对应
        rs = np.random.RandomState(500 + SEEDS[s])
        while True:
            pm = list(rs.permutation(sc.src)[:len(fs)])
            if all(p != q for p, q in zip(pm, ts)):
                break
            if len(sc.src) == 2:
                pm = ts[::-1]; break
        M = dict(zip(fs, pm)); S["plain"].append(sm(M, "plain")[0][s])
        if pi is not None:
            S["mix"].append(sm(M, "oracle", prior=pi)[1][s])
    P["shuffle_plain"] = np.stack(S["plain"])
    if pi is not None:
        P["know_mix_noPA"], P["know_mix"], _ = sm(sc.A, "oracle", prior=pi); P["guess_mix"] = sm(sc.guess, "oracle", prior=pi)[1]; P["shuffle_mix"] = np.stack(S["mix"]); P["drop_mix"], P["reg_mix"] = prior_pred(sc, idx, "drop", pi), prior_pred(sc, idx, "reg", pi)
    np.savez_compressed(f"out/final_{t}.npz", **P); json.dump(dict(em=list(em), src=list(sc.ps), src_auc_full=sc.oof["full"][1], src_auc_drop=sc.oof["drop"][1], src_f1_full=sc.oof["full"][0], src_f1_drop=sc.oof["drop"][0], guess=sc.guess), open(f"out/final_{t}.json", "w")); print("完成", t)


if __name__ == "__main__":
    run(sys.argv[2])
