"""V4 探针（服务器）：TabPFN v2 与三种树模型在验证集上的对比，只看训练 / 验证划分。"""
import sys, numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from tabpfn import TabPFNClassifier
for d in sys.argv[1:]:
    z = np.load(f"in/{d}.npz"); k = ~z["is_mri"]; y, yv = z["y_train"], z["y_val"]
    for tag, cols in (("临床", k), ("临床+随机投影", np.ones_like(k))):
        f = lambda s: np.hstack([z[f"x_{s}"][:, cols], z[f"miss_{s}"]]) if f"miss_{s}" in z.files else z[f"x_{s}"][:, cols]
        P = np.mean([TabPFNClassifier(model_path="tabpfn-v2-clf.ckpt", device="cuda", random_state=s, n_estimators=8).fit(f("train"), y).predict_proba(f("val")) for s in range(3)], 0)
        print(d, tag, f("train").shape, "val AUC %.4f F1 %.4f" % (roc_auc_score(yv, P, multi_class="ovr"), f1_score(yv, P.argmax(1), average="macro")), flush=True)
