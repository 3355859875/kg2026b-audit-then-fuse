"""V6 开发读数（本机，只看 NACC）。用法：python v6_dev.py <概率目录>"""
import glob, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from v5_core import load_nacc
X, y, _, sp, gen = load_nacc(); rows = []
for f in glob.glob(f"{sys.argv[1]}/node_*2*_*.npz"):
    d, k, c, n, r = f.split("node_")[1][:-4].split("_"); yy = y[gen == ("new" if d == "o2n" else "old")]
    for a, p in np.load(f).items():
        rows.append(dict(dir=d, k=k, n=int(n), c=int(c), arm=a, f1=np.mean([f1_score(yy, q.argmax(1), average="macro") for q in p]), auc=np.mean([roc_auc_score(yy, q, multi_class="ovr") for q in p])))
D = pd.DataFrame(rows)
if rows: print(D.groupby(["dir", "k", "n"]).c.nunique().to_dict())
order = ["drop", "reg", "shuffle", "global", "guess", "pair", "bridge", "bridge_idf", "node", "comm", "exact"]
if rows: print(D.pivot_table(index="arm", columns=["dir", "k", "n"], values=["f1", "auc"]).reindex([a for a in order if a in set(D.arm)] + sorted(set(D.arm) - set(order))).round(3).to_string())
R = []
for f in glob.glob(f"{sys.argv[1]}/few_*2*_*.npz"):
    d, k, _ = f.split("few_")[1][:-4].split("_"); yy = y[gen == ("new" if d == "o2n" else "old")]; z = np.load(f)
    for a in z.files:
        if a != "hit":
            n, m, r = a.split("__"); p = z[a]; R.append(dict(dir=d, k=k, arm=n, n=int(m), r=int(r), f1=np.mean([f1_score(yy, q.argmax(1), average="macro") for q in p]), auc=np.mean([roc_auc_score(yy, q, multi_class="ovr") for q in p])))
if R:
    print(pd.DataFrame(R).pivot_table(index=["dir", "k", "arm"], columns="n", values=["f1", "auc"]).round(3).to_string())
if len(sys.argv) > 2:      # 保存开发汇总
    if rows: D.groupby(["dir", "k", "n", "arm"])[["f1", "auc"]].mean().round(4).to_csv(f"{sys.argv[2]}/node_NACC.csv")
    if R: pd.DataFrame(R).groupby(["dir", "k", "n", "arm"])[["f1", "auc"]].mean().round(4).to_csv(f"{sys.argv[2]}/few_NACC.csv")
