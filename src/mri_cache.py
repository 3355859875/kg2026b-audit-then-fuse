"""把 Task4 取下的 MRI 中心 64³ 裁剪按 inputs.npz 的记录顺序读进来，降采样成 32³（2×2×2 平均池化）存缓存。

输出 ../data/mri/<D>_32.npz：train / val / test 三个 (n, 32, 32, 32) float32 数组（每个体积按自身均值 / 标准差标准化）。
用法（在 src/ 下）：~/.local/bin/uv run python mri_cache.py NACC ADNI
"""
import os
import sys

import nibabel as nib
import numpy as np

from common import DATA, SPLITS, T4_DATA, load_inputs


def index_files(dataset):
    idx = {}
    for root, _, files in os.walk(T4_DATA / "cohorts" / dataset):
        for f in files:
            if f.endswith(".nii"):
                assert f not in idx, f"重复文件名 {f}"
                idx[f] = os.path.join(root, f)
    return idx


def load(path):
    a = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    assert a.shape == (64, 64, 64), (path, a.shape)
    a = a.reshape(32, 2, 32, 2, 32, 2).mean((1, 3, 5))
    return (a - a.mean()) / (a.std() + 1e-6)


def main():
    for d in sys.argv[1:]:
        data, _, _ = load_inputs(d)
        idx = index_files(d)
        out = {}
        for s in SPLITS:
            names = [r.split(":", 2)[2] for r in data[s]["record"]]
            missing = [n for n in names if n not in idx]
            assert not missing, f"{d} {s} 缺 MRI：{missing[:3]}"
            out[s] = np.stack([load(idx[n]) for n in names])
            print(d, s, out[s].shape, flush=True)
        DATA.joinpath("mri").mkdir(exist_ok=True)
        np.savez(DATA / "mri" / f"{d}_32.npz", **out)


if __name__ == "__main__":
    main()
