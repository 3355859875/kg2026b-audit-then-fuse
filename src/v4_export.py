"""V4-B：把 64³ MRI 裁剪、临床表和训练用辅助标签按 inputs.npz 的顺序打包给 GPU 服务器。只含数组，不含病人号、记录号、文件名。

aux 只在训练时当辅助目标，从不作输入：年龄、性别、cdrSum、mmse（缺失为 NaN）。
用法（在 src/ 下）：~/.local/bin/uv run --with nibabel python v4_export.py <输出目录> NACC ADNI AIBL
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

from common import DATA, SPLITS, load_inputs
from mri_cache import index_files
from soft_prior import raw_frame, usable


def load(path):
    a = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    rng = (float(a.min()), float(a.max()), float(a.mean()), float(a.std()))
    return ((a - a.mean()) / (a.std() + 1e-6)).clip(-10, 10).astype(np.float16), rng


def main(out, *ds):
    for d in ds:
        data, names, mod = load_inputs(d); idx = index_files(d); Z = {}
        pz = np.load(DATA / "prior" / d / "prior.npz") if (DATA / "prior" / d / "prior.npz").exists() else None
        if d == "AIBL":
            raw = pd.concat([pd.read_csv(p) for p in sorted((__import__("common").T4_DATA / "cohorts" / d).glob("*.csv")) if p.name in ("NC.csv", "MCI.csv", "AD.csv")])
            raw.columns = [c.lstrip("\ufeff") for c in raw.columns]; raw = raw.set_index(raw["filename"].astype(str).str.strip())
        else:
            raw = raw_frame(d)
        for s in SPLITS:
            rec = [r.split(":", 2)[2] for r in data[s]["record"]]
            with ProcessPoolExecutor(8) as ex:
                v = list(ex.map(load, [idx[r] for r in rec], chunksize=16))
            Z[f"mri_{s}"] = np.stack([a for a, _ in v]); Z[f"range_{s}"] = np.array([b for _, b in v], np.float32)
            q = raw.loc[rec]; num = lambda c: pd.to_numeric(q[c], errors="coerce").where(lambda z: (z >= 0) & (z < 88)).to_numpy(np.float32) if c in q else np.full(len(q), np.nan, np.float32)
            Z[f"aux_{s}"] = np.stack([pd.to_numeric(q["age"], errors="coerce").to_numpy(np.float32), num("gender"), num("cdrSum"), num("mmse"), num("cdr")], 1)
            Z[f"x_{s}"], Z[f"y_{s}"] = data[s]["x"], data[s]["y"]
            if pz is not None:
                Z[f"miss_{s}"] = pz[f"miss_{s}"]
            assert len(np.unique(data[s]["patient"])) == len(rec)
            print(d, s, Z[f"mri_{s}"].shape, "辅助标签可用率", np.isfinite(Z[f"aux_{s}"]).mean(0).round(2), flush=True)
        Z["is_mri"] = np.array([m == "mri" for m in mod])
        np.savez(f"{out}/{d}.npz", **Z)


if __name__ == "__main__":
    main(*sys.argv[1:])
