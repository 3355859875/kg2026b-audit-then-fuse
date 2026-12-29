"""M4：在 MRI 中心裁剪（32³ 缓存）上训练小型 3D CNN，产出交叉拟合的 MRI 类别 logit，替换仓库的随机投影特征。

仓库的 64 维 MRI 特征来自没训练过的 3D CNN（随机投影），单独的验证 AUC 只有 0.54–0.56；
同样的裁剪用简单强度统计就能到 0.66–0.72，说明信号在，只是没被学出来。

防泄漏做法（stacking 的标准交叉拟合）：
  1. 在完整训练集上训练，按验证集 AUC 选轮数 E*（验证集是选择集，测试集不参与）；
  2. 训练集 5 折：每折用其余 4 折训练 E* 轮，给这一折出 logit（每条训练记录的特征都来自没见过它的模型）；
  3. 验证集 / 测试集用 5 个折模型 logit 的平均（与训练集特征同分布）。
输出 3 维类别 logit（不同折模型的嵌入空间不对齐，logit 语义一致）。

用法（在 src/ 下）：~/.local/bin/uv run python mri_cnn.py NACC ADNI
输出 ../data/mri/<D>_cnn_oof.npz（train / val / test logit）和 <D>_cnn_info.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

from common import DATA, SPLITS, load_inputs

SEED, MAX_EP, BATCH, LR, WD, FOLDS = 0, 40, 32, 1e-3, 1e-4, 5


class CNN3D(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o, pool=True):
            return [nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU()] + ([nn.MaxPool3d(2)] if pool else [])
        self.f = nn.Sequential(*blk(1, 8), *blk(8, 16), *blk(16, 32), *blk(32, 64, False), nn.AdaptiveAvgPool3d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_cls))

    def forward(self, x):
        return self.head(self.f(x.unsqueeze(1)))


def train(xtr, ytr, epochs, seed, xval=None, yval=None):
    torch.manual_seed(seed)
    model = CNN3D(int(ytr.max()) + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator().manual_seed(seed)
    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(ytr), BATCH):
            b = perm[i:i + BATCH]
            x = xtr[b]
            flip = torch.rand(len(b), generator=g) < 0.5        # 左右翻转增强
            x = torch.where(flip[:, None, None, None], x.flip(1), x)
            loss = F.cross_entropy(model(x), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if xval is not None:
            curve.append(roc_auc_score(yval.numpy(), F.softmax(logits(model, xval), 1).numpy(), multi_class="ovr"))
    return model, curve


@torch.no_grad()
def logits(model, x, bs=128):
    model.eval()
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "6")))
    for d in sys.argv[1:]:
        t0 = time.time()
        z = np.load(DATA / "mri" / f"{d}_32.npz")
        data, _, _ = load_inputs(d)
        X = {s: torch.from_numpy(z[s]) for s in SPLITS}
        Y = {s: torch.from_numpy(data[s]["y"]) for s in SPLITS}
        _, curve = train(X["train"], Y["train"], MAX_EP, SEED, X["val"], Y["val"])
        best = int(np.argmax(curve)) + 1
        print(d, "全训练集模型 验证 AUC 曲线", np.round(curve, 3).tolist(), "选 E* =", best, flush=True)
        oof = torch.zeros(len(Y["train"]), int(Y["train"].max()) + 1)
        ev = {s: [] for s in ("val", "test")}
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
        for k, (tr, ho) in enumerate(skf.split(np.zeros(len(Y["train"])), Y["train"].numpy())):
            tr, ho = torch.from_numpy(tr), torch.from_numpy(ho)
            m, _ = train(X["train"][tr], Y["train"][tr], best, SEED + k + 1)
            oof[ho] = logits(m, X["train"][ho])
            for s in ev:
                ev[s].append(logits(m, X[s]))
            print(d, f"折 {k + 1}/{FOLDS} 完成 {time.time() - t0:.0f}s", flush=True)
        out = {"train": oof.numpy(), **{s: torch.stack(v).mean(0).numpy() for s, v in ev.items()}}
        auc = {s: float(roc_auc_score(Y[s].numpy(), F.softmax(torch.from_numpy(out[s]), 1).numpy(), multi_class="ovr"))
               for s in ("train", "val")}
        np.savez(DATA / "mri" / f"{d}_cnn_oof.npz", **out)
        info = {"dataset": d, "epochs_selected": best, "val_curve_full_model": [round(c, 4) for c in curve],
                "auc_oof_train": round(auc["train"], 4), "auc_val_fold_avg": round(auc["val"], 4),
                "seconds": round(time.time() - t0, 1), "seed": SEED, "folds": FOLDS, "lr": LR, "wd": WD, "batch": BATCH,
                "params": sum(p.numel() for p in CNN3D(3).parameters())}
        (DATA / "mri" / f"{d}_cnn_info.json").write_text(json.dumps(info, indent=1))
        print(d, info, flush=True)


if __name__ == "__main__":
    main()
