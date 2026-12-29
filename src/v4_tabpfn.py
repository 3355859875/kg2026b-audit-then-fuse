"""V4-C（服务器）：TabPFN v2 在临床表 + 缺失标记上，10 个种子，输出验证 / 测试概率。测试只存盘，不算指标。用法：python v4_tabpfn.py NACC ADNI AIBL"""
import sys, numpy as np
from tabpfn import TabPFNClassifier
from v3_models import SEEDS
for d in sys.argv[1:]:
    z = np.load(f"in/{d}.npz"); c = ~z["is_mri"]
    f = lambda s: np.hstack([z[f"x_{s}"][:, c]] + ([z[f"miss_{s}"]] if f"miss_{s}" in z.files else []))
    P = {"val": [], "test": []}
    for s in SEEDS:
        m = TabPFNClassifier(model_path="tabpfn-v2-clf.ckpt", device="cuda", random_state=s, n_estimators=8).fit(f("train"), z["y_train"])
        for k in P:
            P[k].append(m.predict_proba(f(k)))
    np.savez_compressed(f"out/pred_tabpfn_{d}.npz", **{k: np.stack(v) for k, v in P.items()}); print("完成", d, flush=True)
