"""S5（服务器后台）：读 align_xver.py export 导出的去标识特征，训练并只输出目标代验证病人的汇总；测试预测只存盘不计算指标。"""
import itertools, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from v3_models import GRIDS, SEEDS, make

TREES = ("xgb", "lgbm", "rf")


def job(a):
    d, fs, name = a
    z = np.load(f"in/{d}.npz"); y, yv = z["y_src_train"], z["y_src_val"]
    X, V = z[f"{fs}__src_train"], z[f"{fs}__src_val"]
    grid = [dict(zip(GRIDS[name], v)) for v in itertools.product(*GRIDS[name].values())]
    sc = [np.mean([roc_auc_score(yv, make(name, g, s).fit(X, y).predict_proba(V), multi_class="ovr") for s in SEEDS[:3]]) for g in grid]
    g = grid[int(np.argmax(sc))]; P = {}
    for i, s in enumerate(SEEDS):
        m = make(name, g, s).fit(X, y)
        for k in [q[2:] for q in z.files if q.startswith("y_") and not q.startswith("y_src")]:
            pre = f"arm__{fs}__{k}__"
            for key in z.files:
                if key.startswith(pre):
                    a2 = key[len(pre):]
                    if a2.startswith("shuffle"):          # 每个种子用自己的一套打乱
                        a2, n = a2.split("_")
                        if int(n) != s:
                            continue
                    P.setdefault(f"{a2}__{k}", np.zeros((10, len(z[f'y_{k}']), 3)))[i] = m.predict_proba(z[key])
    np.savez_compressed(f"out/pred_{d}_{fs}_{name}.npz", **P)
    json.dump({**g, "src_val_auc": float(max(sc))}, open(f"out/best_{d}_{fs}_{name}.json", "w"))
    print("完成", d, fs, name, round(max(sc), 4), flush=True)


if __name__ == "__main__":     # 每项单独一个进程：同一进程混用几种库的 OpenMP 会崩
    os.makedirs("out", exist_ok=True)
    job(sys.argv[1:4])
