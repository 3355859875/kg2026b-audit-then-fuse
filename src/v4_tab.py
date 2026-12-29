"""V4-C 探针（服务器）：TabPFN v2、三种树模型、二者平均，在训练划分 5 折交叉验证和验证集上比较。不碰测试集。"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier
from v3_models import make
from v4_stack import P
d = sys.argv[1]; z = np.load(f"in/{d}.npz"); c = ~z["is_mri"]; y, yv = z["y_train"], z["y_val"]
f = lambda s: np.hstack([z[f"x_{s}"][:, c]] + ([z[f"miss_{s}"]] if f"miss_{s}" in z.files else [])); X, V = f("train"), f("val")
tree = lambda A, b, C: sum(make(m, g, r).fit(A, b).predict_proba(C) for m, g in P.items() for r in range(2)) / 6
tab = lambda A, b, C: TabPFNClassifier(model_path="tabpfn-v2-clf.ckpt", device="cuda", random_state=0, n_estimators=8).fit(A, b).predict_proba(C)
O = {k: np.zeros((len(y), 3)) for k in ("树", "TabPFN")}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=77).split(X, y):
    O["树"][te], O["TabPFN"][te] = tree(X[tr], y[tr], X[te]), tab(X[tr], y[tr], X[te])
W = {"树": tree(X, y, V), "TabPFN": tab(X, y, V)}
for q in (O, W):
    q["平均"] = (q["树"] + q["TabPFN"]) / 2
for k in O:
    print(d, k, "交叉验证 AUC %.4f F1 %.4f | 验证 AUC %.4f F1 %.4f" % (roc_auc_score(y, O[k], multi_class="ovr"), f1_score(y, O[k].argmax(1), average="macro"), roc_auc_score(yv, W[k], multi_class="ovr"), f1_score(yv, W[k].argmax(1), average="macro")), flush=True)
