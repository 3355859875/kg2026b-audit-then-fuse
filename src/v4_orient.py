"""V4-B 影像检查：逐张判断 64³ 裁剪的方向（48 种轴置换 × 翻转里与模板最像的一种）和类型（普通强度图 / 0–1 图），并读 NIfTI 头里的方向与体素大小。

判断规则只用影像本身；诊断标签只在最后用来看“方向 / 类型是否与诊断相关”，且只看训练和验证划分。
用法（在 src/ 下）：.venv/bin/python v4_orient.py <v4_export 输出目录>
"""
import itertools, sys
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib, numpy as np, pandas as pd
from common import RESULTS, SPLITS, load_inputs
from mri_cache import index_files

OPS = [(p, f) for p in itertools.permutations(range(3)) for f in itertools.product((1, -1), repeat=3)]
ap = lambda v, o: v.transpose(o[0])[::o[1][0], ::o[1][1], ::o[1][2]]
z1 = lambda a: (a - a.mean(-1, keepdims=True)) / (a.std(-1, keepdims=True) + 1e-6)


def small(m):
    n = len(m); return np.concatenate([m[i:i + 256].astype(np.float32).reshape(-1, 16, 4, 16, 4, 16, 4).mean((2, 4, 6)) for i in range(0, n, 256)])


def main(src):
    M = {d: {s: small(np.load(f"{src}/{d}.npz")[f"mri_{s}"]) for s in SPLITS} for d in ("NACC", "ADNI", "AIBL")}
    t = z1(M["NACC"]["train"].reshape(-1, 4096)); ref = t.mean(0)
    for _ in range(3):                              # 只用与平均图相近的多数图重估模板
        ref = t[(t @ z1(ref[None])[0]) / 4096 > .6].mean(0)
    T = z1(np.stack([ap(ref.reshape(16, 16, 16), o).ravel() for o in OPS]))      # 模板的 48 种朝向
    rows = []
    for d in M:
        data, _, _ = load_inputs(d); idx = index_files(d)
        for s in SPLITS:
            C = z1(M[d][s].reshape(-1, 4096)) @ T.T / 4096; b = C.argmax(1)
            rec = [r.split(":", 2)[2] for r in data[s]["record"]]; rg = np.load(f"{src}/{d}.npz")[f"range_{s}"]
            with ThreadPoolExecutor(8) as ex:
                H = list(ex.map(lambda r: (lambda h: ("".join(nib.aff2axcodes(h.affine)), tuple(np.round(h.header.get_zooms()[:3], 2)), str(h.get_data_dtype())))(nib.load(idx[r])), rec))
            for i in range(len(rec)):
                rows.append(dict(ds=d, split=s, i=i, op=int(b[i]), corr=C[i, b[i]], corr_id=C[i, 0], hdr=H[i][0], zoom=str(H[i][1]), dtype=H[i][2],
                                 kind="0-1图" if rg[i, 0] >= 0 and rg[i, 1] <= 1.001 else "强度图", neg=rg[i, 0] < 0, y=data[s]["y"][i] if s != "test" else -1))
    R = pd.DataFrame(rows); R["perm"] = [str(OPS[o][0]) for o in R.op]; R["flip"] = [str(OPS[o][1]) for o in R.op]
    R["ok"] = R["corr"] > .5; R.to_csv(f"{src}/orient.csv", index=False)       # 逐记录，不进项目目录
    dev = R[R.split != "test"]
    print(R.groupby(["ds", "kind"]).agg(n=("i", "size"), 匹配上=("ok", "mean"), 相关中位=("corr", "median"), 原方向相关=("corr_id", "median")).round(2))
    for c in ("hdr", "zoom", "dtype"):
        print(R.groupby(["ds", "kind"])[c].value_counts().groupby(level=[0, 1]).head(5).to_string())
    print("匹配上的图：最佳朝向分布"); print(R[R.ok].groupby(["ds", "kind", "perm", "flip"]).size().sort_values(ascending=False).head(16).to_string())
    print("与诊断的关系（训练 + 验证，行占比）"); print(pd.crosstab([dev.ds, dev.kind, dev.ok], dev.y))


if __name__ == "__main__":
    main(sys.argv[1])
