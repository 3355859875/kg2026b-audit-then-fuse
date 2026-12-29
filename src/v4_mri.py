"""V4-B（GPU 服务器）：64³ MRI 裁剪上的 3D ResNet，5 折交叉拟合。

- 折只在训练划分内分；每折模型对留出折、验证集、测试集输出特征。验证 / 测试保留每个折模型各自的输出，不先平均，
  这样下游在训练和预测时看到的都是“单个没见过该病人的模型”的特征，分布一致。
- 主目标是诊断；辅助目标（只在训练时用，不作输入）：cdrSum、mmse、年龄。年龄头给出“脑龄”。
- 测试集输出只存盘，本脚本不计算任何测试指标。
用法：CUDA_VISIBLE_DEVICES=1 python v4_mri.py <标签> --folds 0 1 2 [--joint] [--aux] [--epochs 40]
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

p = argparse.ArgumentParser(); p.add_argument("tag"); p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--joint", action="store_true"); p.add_argument("--aux", action="store_true"); p.add_argument("--lut", type=float, default=0.0, help="随机灰度映射的概率（含反相），让网络看形状而不是明暗"); p.add_argument("--epochs", type=int, default=40)
p.add_argument("--width", type=int, default=32); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0); p.add_argument("--bs", type=int, default=48)
a = a_ = p.parse_args(); dev = "cuda"; torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision("high")


class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.f = nn.Sequential(nn.Conv3d(i, o, 3, st, 1, bias=False), nn.BatchNorm3d(o), nn.ReLU(True), nn.Conv3d(o, o, 3, 1, 1, bias=False), nn.BatchNorm3d(o))
        s.d = nn.Sequential(nn.Conv3d(i, o, 1, st, bias=False), nn.BatchNorm3d(o)) if st > 1 or i != o else nn.Identity()

    def forward(s, x):
        return F.relu(s.f(x) + s.d(x))


class Net(nn.Module):
    def __init__(s, w):
        super().__init__()
        s.b = nn.Sequential(nn.Conv3d(1, w, 5, 2, 2, bias=False), nn.BatchNorm3d(w), nn.ReLU(True), Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1),
                            Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1), Block(4 * w, 8 * w, 2), nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.4))
        s.h = nn.ModuleList([nn.Linear(8 * w, 3) for _ in range(2)]); s.aux = nn.Linear(8 * w, 3)

    def forward(s, x, d):
        z = s.b(x.unsqueeze(1).float()); o = torch.where(d[:, None] == 0, s.h[0](z), s.h[1](z))
        return o, s.aux(z)


def remap(x):
    """每张图换一条随机的分段线性灰度曲线（按分位数定节点，一半概率反相），模拟不同成像对比。"""
    n = len(x); f = x.reshape(n, -1); q = torch.quantile(f[:, ::37], torch.linspace(0, 1, 9, device=dev), dim=1).T.contiguous()
    v = torch.sort(torch.rand(n, 9, device=dev), 1)[0]; w = torch.rand(n, 9, device=dev); k = (torch.rand(n, 1, device=dev) < .5).float(); v = k * v + (1 - k) * w
    v = torch.where(torch.rand(n, 1, device=dev) < .5, 1 - v, v); i = torch.searchsorted(q, f.contiguous()).clamp(1, 8)
    a, b, c, d = q.gather(1, i - 1), q.gather(1, i), v.gather(1, i - 1), v.gather(1, i); y = c + (d - c) * ((f - a) / (b - a + 1e-5)).clamp(0, 1)
    y = (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1e-4)
    return torch.where((torch.rand(n, 1, device=dev) < a_.lut), y, f).view_as(x)


def augment(x):
    n = len(x); x = x.float()
    if a_.lut > 0:
        x = remap(x)
    if torch.rand(1) < .5:
        x = x.flip(2)                       # 左右翻转（第 2 轴左右对称）
    th = torch.eye(3, 4, device=dev).repeat(n, 1, 1)
    th[:, :3, :3] += torch.randn(n, 3, 3, device=dev) * .04; th[:, :, 3] = torch.randn(n, 3, device=dev) * .05
    x = F.grid_sample(x.unsqueeze(1), F.affine_grid(th, (n, 1, 64, 64, 64), align_corners=False), padding_mode="border", align_corners=False)[:, 0]
    x = x * (1 + .1 * torch.randn(n, 1, 1, 1, device=dev)) + .1 * torch.randn(n, 1, 1, 1, device=dev)
    return x + .05 * torch.randn_like(x)


D = {}
for i, d in enumerate(["NACC"] + (["ADNI"] if a.joint else [])):
    z = np.load(f"in/{d}.npz"); e = {}
    for s in ("train", "val", "test"):
        A = z[f"aux_{s}"]; e[s] = dict(x=torch.from_numpy(z[f"mri_{s}"]).to(dev), aux=np.stack([np.log1p(A[:, 2]), A[:, 3], A[:, 0]], 1))
        if s != "test":
            e[s]["y"] = z[f"y_{s}"]
    e["fold"] = np.zeros(len(e["train"]["y"]), int)
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(e["fold"], e["train"]["y"])):
        e["fold"][v] = k
    D[d] = e
mu = np.nanmean(D["NACC"]["train"]["aux"], 0); sd = np.nanstd(D["NACC"]["train"]["aux"], 0)


def predict(m, x, di):
    m.eval(); O = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), 128):
            b = x[i:i + 128].float(); dd = torch.full((len(b),), di, device=dev)
            o = [m(v, dd) for v in (b, b.flip(2))]          # 翻转平均
            O.append(torch.cat([(o[0][0] + o[1][0]).float() / 2, (o[0][1] + o[1][1]).float() / 2], 1).cpu())
    return torch.cat(O).numpy()


auc = lambda y, o: roc_auc_score(y, torch.softmax(torch.from_numpy(o[:, :3]), 1).numpy(), multi_class="ovr")
os.makedirs(f"out/{a.tag}", exist_ok=True)
for k in a.folds:
    torch.manual_seed(1000 * a.seed + k); np.random.seed(1000 * a.seed + k); t0 = time.time()
    X, Y, A, S = [], [], [], []
    for i, d in enumerate(D):
        tr = np.flatnonzero(D[d]["fold"] != k); X.append(D[d]["train"]["x"][torch.from_numpy(tr).to(dev)]); Y.append(D[d]["train"]["y"][tr]); A.append((D[d]["train"]["aux"][tr] - mu) / sd); S += [i] * len(tr)
    X = torch.cat(X); Y = torch.from_numpy(np.concatenate(Y)).to(dev); A = torch.from_numpy(np.concatenate(A)).float().to(dev); S = torch.tensor(S, device=dev)
    cw = torch.stack([(lambda c: c.sum() / (3 * c))(torch.bincount(Y[S == i], minlength=3).float()).sqrt() for i in range(len(D))])
    m = Net(a.width).to(dev); ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.99), use_buffers=True)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=.05); st = len(X) // a.bs; sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * st, pct_start=.2)
    ho = np.flatnonzero(D["NACC"]["fold"] == k); hx = D["NACC"]["train"]["x"][torch.from_numpy(ho).to(dev)]; hy = D["NACC"]["train"]["y"][ho]; log = []
    for ep in range(a.epochs):
        m.train(); pm = torch.randperm(len(X), device=dev)
        for i in range(st):
            b = pm[i * a.bs:(i + 1) * a.bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o, u = m(augment(X[b]), S[b])
            l = (F.cross_entropy(o.float(), Y[b], reduction="none", label_smoothing=.05) * cw[S[b], Y[b]]).mean()
            if a.aux:
                ok = torch.isfinite(A[b]); l = l + .3 * F.smooth_l1_loss(u.float()[ok], A[b][ok])
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step(); sch.step(); ema.update_parameters(m)
        if ep % 5 == 4:
            log.append([ep + 1, float(l), auc(hy, predict(ema, hx, 0))]); print(a.tag, k, log[-1], f"{time.time() - t0:.0f}s", flush=True)
    out = {"oof_idx": ho, "oof": predict(ema, hx, 0), **{s: predict(ema, D["NACC"][s]["x"], 0) for s in ("val", "test")}}
    if a.joint:
        h2 = np.flatnonzero(D["ADNI"]["fold"] == k); out.update(adni_idx=h2, adni_oof=predict(ema, D["ADNI"]["train"]["x"][torch.from_numpy(h2).to(dev)], 1), **{f"adni_{s}": predict(ema, D["ADNI"][s]["x"], 1) for s in ("val", "test")})
    np.savez(f"out/{a.tag}/fold{k}_s{a.seed}.npz", **out); json.dump(log, open(f"out/{a.tag}/fold{k}_s{a.seed}.json", "w"))
    print("折完成", a.tag, k, "val AUC %.4f" % auc(D["NACC"]["val"]["y"], out["val"]), f"{time.time() - t0:.0f}s", flush=True)
