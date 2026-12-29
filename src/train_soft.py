"""S2a：柔性知识嵌入（软激活 + 知识先验 + 一致性正则）与 MRI-Clinic 数据处理。

模型沿用 S1 的 token 化 Transformer（每个临床字段、每个知识实体、MRI、CLS 各一个 token），不再用图结构偏置
（S1 已说明结构先验无效）。变化在“实体 token 怎么被激活”：

  --act pub           发布版 DemRKG 病人实体（0/1），等于 S1 的 none 模型
  --act hard          复刻规则的 0/1 激活：a_k = OR_f 1[m_f > 0]（m_f 是 soft_prior.py 算的到阈值的有符号距离）
  --act soft          软激活：p_f = σ((m_f − δ_f) / τ_f)，a_k = 1 − Π_f (1 − p_f)（noisy-OR）；
                      δ_f、τ_f 可学，δ_f 初值 0（= 知识给的阈值），损失里加一致性正则 λ · mean(δ_f²)。
                      λ → ∞ 且 τ → 0 退化为 hard（一刀切），λ = 0 是只用知识给的方向、阈值自由
  --act soft_noprior  不用知识的方向和阈值：p_f = σ(w_f · z_f + b_f)，z_f 是该字段的标准化输入，w_f、b_f 从 0 学
  --act noent         不用知识实体（只有字段、MRI、CLS token）

  --miss              每个字段 token 加缺失标记嵌入（原始值为空或 -4 / -1）；仓库预处理把缺失替换成 0，与真实的 0 混在一起
  --mri proj|none|cnn MRI token 用仓库的 64 维随机投影特征 / 去掉 / mri_cnn.py 交叉拟合的 3 维 logit

评估口径同 S1：固定轮数、取最后一轮；--eval-epochs 存中间轮次预测，只用于按验证集选配置。

用法（在 src/ 下）：
  ~/.local/bin/uv run python train_soft.py NACC --act soft --lam 1 --tag s2a_tune/soft_l1
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import DATA, RESULTS, SEEDS, SPLITS, load_inputs, metrics
from train_vkg import Block


def prior_dir(dataset, prior="seed"):
    """seed = soft_prior.py 的种子表先验；其他名字 = build_llm_prior.py 产出的 LLM 先验（data/prior_llm/<D>/<名字>/）。"""
    return DATA / "prior" / dataset if prior == "seed" else DATA / "prior_llm" / dataset / prior


def load_arrays(dataset, mri="proj", prior="seed", ent_emb=None):
    data, names, modality = load_inputs(dataset)
    cnn = np.load(DATA / "mri" / f"{dataset}_cnn_oof.npz") if mri == "cnn" else None
    pz = np.load(prior_dir(dataset, prior) / "prior.npz")
    meta = json.loads((prior_dir(dataset, prior) / "meta.json").read_text())
    clin_idx = [j for j, m in enumerate(modality) if m != "mri"]
    mri_idx = [j for j, m in enumerate(modality) if m == "mri"]
    assert [names[j] for j in clin_idx] == meta["clinical"]
    ents = meta["entities"]
    eidx = {e: i for i, e in enumerate(ents)}
    field_ent = np.array([eidx[e] for e in meta["field_entity"]])
    field_col = np.array([meta["clinical"].index(f) for f in meta["fields"]])  # 映射字段在临床 token 里的位置
    arrs = {}
    for s in SPLITS:
        x = data[s]["x"]
        if dataset == "AIBL":  # 仓库对 AIBL 不做标准化（NACC / ADNI 做了），这里用训练集均值方差补上
            mu, sdv = data["train"]["x"].mean(0), data["train"]["x"].std(0)
            x = (x - mu) / np.where(sdv > 0, sdv, 1)
        m = pz[f"margin_{s}"]
        valid = ~np.isnan(m)
        pub = np.zeros((len(x), len(ents)), np.float32)
        for i, row in enumerate(data[s]["entities"]):
            for e in row:
                if e in eidx:  # 发布版实体只对种子表先验有意义（--act pub）；LLM 知识库的实体集不同，跳过
                    pub[i, eidx[e]] = 1
        arrs[s] = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in {
            "xc": x[:, clin_idx], "mri": (cnn[s].astype(np.float32) if cnn is not None else x[:, mri_idx]),
            "margin": np.nan_to_num(m).astype(np.float32),
            "valid": valid.astype(np.float32), "miss": pz[f"miss_{s}"], "pub": pub, "y": data[s]["y"]}.items()}
    info = {"n_clin": len(clin_idx), "n_mri": (cnn["train"].shape[1] if cnn is not None else len(mri_idx)),
            "n_ent": len(ents), "n_field": len(meta["fields"]),
            "field_ent": torch.from_numpy(field_ent), "field_col": torch.from_numpy(field_col), "entities": ents,
            "fields": meta["fields"]}
    if ent_emb:  # 实体文本嵌入（kb_agent.py 用 Qwen3-Embedding 算的实体名向量；合并过的实体取成员均值）
        z = np.load(DATA / "kb" / f"ent_text_{ent_emb}_{dataset}.npz")
        lut = dict(zip(z["names"].tolist(), z["emb"]))
        members = meta.get("entity_members", {})
        info["ent_text"] = torch.from_numpy(np.stack([np.mean([lut[m] for m in members.get(e, [e])], 0)
                                                      for e in ents]).astype(np.float32))
    return arrs, info


class SoftKGFormer(nn.Module):
    def __init__(self, info, n_cls, act, miss, mri, tau0=0.3, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.act, self.use_miss, self.use_mri = act, miss, mri != "none"
        n_c, n_e, n_f = info["n_clin"], info["n_ent"], info["n_field"]
        self.register_buffer("field_ent", info["field_ent"], persistent=False)
        self.register_buffer("field_col", info["field_col"], persistent=False)
        self.n_e = n_e
        self.feat_w = nn.Parameter(torch.randn(n_c, d) * 0.02)
        self.feat_id = nn.Parameter(torch.randn(n_c, d) * 0.02)
        self.miss_emb = nn.Parameter(torch.randn(n_c, d) * 0.02) if miss else None
        self.ent_text = info.get("ent_text")
        if act != "noent" and self.ent_text is not None:
            self.register_buffer("ent_text_buf", self.ent_text, persistent=False)
            self.ent_proj = nn.Linear(self.ent_text.shape[1], d)            # 冻结的文本向量 → 可学投影
            self.ent_act = nn.Parameter(torch.randn(n_e, d) * 0.02)
        elif act != "noent":
            self.ent_id = nn.Parameter(torch.randn(n_e, d) * 0.02)
            self.ent_act = nn.Parameter(torch.randn(n_e, d) * 0.02)
        if act == "soft":
            self.delta = nn.Parameter(torch.zeros(n_f))                     # 阈值偏移，0 = 知识给的阈值
            self.log_tau = nn.Parameter(torch.full((n_f,), float(np.log(tau0))))
        if act == "soft_noprior":
            self.w = nn.Parameter(torch.zeros(n_f))
            self.b = nn.Parameter(torch.zeros(n_f))
        self.mri = nn.Sequential(nn.Linear(info["n_mri"], d), nn.GELU(), nn.Linear(d, d)) if self.use_mri else None
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_cls)

    def field_prob(self, b):
        if self.act == "soft":
            tau = self.log_tau.exp().clamp_min(0.02)
            return torch.sigmoid((b["margin"] - self.delta) / tau) * b["valid"]
        if self.act == "soft_noprior":
            z = b["xc"][:, self.field_col]
            return torch.sigmoid(self.w * z + self.b) * b["valid"]
        return (b["margin"] > 0).float() * b["valid"]                           # hard

    def activation(self, b):
        if self.act == "pub":
            return b["pub"]
        p = self.field_prob(b)
        # noisy-OR：a_k = 1 − Π_{f→k}(1 − p_f)，在 log 空间按实体求和
        log_off = torch.log1p(-p.clamp(max=1 - 1e-6))
        agg = torch.zeros(p.shape[0], self.n_e, device=p.device).index_add_(1, self.field_ent, log_off)
        return 1 - agg.exp()

    def forward(self, b):
        B = b["xc"].shape[0]
        f = b["xc"].unsqueeze(-1) * self.feat_w + self.feat_id
        if self.use_miss:
            f = f + b["miss"].unsqueeze(-1) * self.miss_emb
        parts = [self.cls.expand(B, -1, -1)]
        if self.use_mri:
            parts.append(self.mri(b["mri"]).unsqueeze(1))
        parts.append(f)
        if self.act != "noent":
            a = self.activation(b)
            eid = self.ent_proj(self.ent_text_buf) if self.ent_text is not None else self.ent_id
            parts.append(eid + a.unsqueeze(-1) * self.ent_act)
        h = torch.cat(parts, 1)
        for blk in self.blocks:
            h = blk(h, None)
        return self.head(self.ln(h[:, 0]))

    def reg(self):
        return (self.delta ** 2).mean() if self.act == "soft" else torch.zeros(())


def batch(arr, idx):
    return {k: v[idx] for k, v in arr.items()}


@torch.no_grad()
def predict(model, arr, bs=512):
    model.eval()
    n = len(arr["y"])
    probs = torch.cat([F.softmax(model(batch(arr, slice(i, i + bs))), 1) for i in range(0, n, bs)])
    return arr["y"].numpy(), probs.numpy()


def run_seed(args, arrs, info, seed, vdir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_cls = int(arrs["train"]["y"].max()) + 1
    model = SoftKGFormer(info, n_cls, args.act, args.miss, args.mri, tau0=args.tau0, d=args.d, layers=args.layers,
                         heads=args.heads, dropout=args.dropout)
    prior_names = {"delta", "log_tau", "w", "b"}
    groups = [{"params": [p for n, p in model.named_parameters() if n not in prior_names]},
              {"params": [p for n, p in model.named_parameters() if n in prior_names], "weight_decay": 0.0,
               "lr": args.prior_lr or args.lr}]  # 知识参数（阈值偏移、温度）可用单独的学习率
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    tr = arrs["train"]
    if args.train_frac < 1:  # 按类别分层抽训练子集；子集只由 (比例, 种子) 决定，所有方案相同
        y = tr["y"].numpy()
        rs = np.random.RandomState(10_000 + seed)
        keep = np.concatenate([rs.choice(np.flatnonzero(y == c), max(2, int(round(args.train_frac * (y == c).sum()))),
                                         replace=False) for c in np.unique(y)])
        tr = batch(tr, torch.from_numpy(np.sort(keep)))
    n = len(tr["y"])
    g = torch.Generator().manual_seed(seed)
    hist, evals, t0 = [], {}, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, args.batch):
            bt = batch(tr, perm[i:i + args.batch])
            loss = F.cross_entropy(model(bt), bt["y"]) + args.lam * model.reg()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(bt["y"])
        rec = {"epoch": ep, "train_loss": tot / n}
        if ep % args.log_every == 0 or ep in args.eval_epochs or ep == args.epochs:
            for s in SPLITS:
                yy, pp = predict(model, arrs[s])
                rec[f"{s}_loss"] = float(F.nll_loss(torch.log(torch.from_numpy(pp).clamp_min(1e-12)), torch.from_numpy(yy)))
                m = metrics(yy, pp)
                rec.update({f"{s}_{k}": float(v) for k, v in m.items()})
                if ep in args.eval_epochs or ep == args.epochs:
                    np.savez(vdir / f"pred_{s}_seed_{seed}_ep{ep}.npz", y=yy, prob=pp)
                    evals.setdefault(ep, {}).update({f"{s}_{k}": float(v) for k, v in m.items()})
        hist.append(rec)
    with (vdir / f"history_seed_{seed}.csv").open("w", newline="") as f:
        keys = sorted({k for r in hist for k in r}, key=lambda k: (k != "epoch", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(hist)
    res = {"seed": seed, "epoch": args.epochs, "seconds": round(time.time() - t0, 1), "n_train": n,
           "params": sum(p.numel() for p in model.parameters()), **evals[args.epochs],
           "by_epoch": {str(k): v for k, v in evals.items()}}
    if args.act == "soft":
        res["delta"] = dict(zip(info["fields"], model.delta.detach().numpy().round(4).tolist()))
        res["tau"] = dict(zip(info["fields"], model.log_tau.exp().detach().numpy().round(4).tolist()))
        # 训练集上软激活与知识硬激活的差（知识-数据冲突的原始量），存每个实体的均值
        with torch.no_grad():
            model.eval()
            soft = model.activation(tr)
            hard = 1 - torch.zeros_like(soft).index_add_(1, model.field_ent, torch.log1p(
                -((tr["margin"] > 0).float() * tr["valid"]).clamp(max=1 - 1e-6))).exp()
            res["conflict_train"] = dict(zip(info["entities"], (soft - hard).abs().mean(0).numpy().round(4).tolist()))
    if args.act == "soft_noprior":
        res["w"] = dict(zip(info["fields"], model.w.detach().numpy().round(4).tolist()))
    (vdir / f"metrics_seed_{seed}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{args.dataset} {vdir.name} seed={seed} {res['seconds']}s val_auc={res['val_auc']:.4f} "
          f"val_f1={res['val_f1']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--act", required=True, choices=["pub", "hard", "soft", "soft_noprior", "noent"])
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--tau0", type=float, default=0.3)
    p.add_argument("--miss", action="store_true")
    p.add_argument("--mri", default="proj", choices=["proj", "none", "cnn"],
                   help="proj = 仓库随机投影 64 维；cnn = mri_cnn.py 交叉拟合的 3 维 logit；none = 不要 MRI token")
    p.add_argument("--tag", required=True, help="结果放 ../results/<tag>/<数据集>/<名字>/")
    p.add_argument("--name", default=None, help="方案目录名，默认由参数拼出")
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--train-frac", type=float, default=1.0, help="只用这一比例的训练集（分层抽样），验证 / 测试集不变")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--eval-epochs", type=int, nargs="*", default=[])
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--prior-lr", type=float, default=None, help="知识参数 δ、τ（soft_noprior 的 w、b）的学习率，默认同 --lr")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--prior", default="seed", help="知识先验：seed（种子表）或 data/prior_llm/<D>/ 下的名字（S2b）")
    p.add_argument("--ent-emb", default=None, help="实体文本嵌入来源模型名（如 Qwen3.5-9B），默认自由学习的实体向量")
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    arrs, info = load_arrays(args.dataset, args.mri, args.prior, args.ent_emb)
    name = args.name or "_".join([args.act] + ([f"l{args.lam:g}"] if args.act == "soft" else [])
                                 + ([f"plr{args.prior_lr:g}"] if args.prior_lr else [])
                                 + (["miss"] if args.miss else []) + ({"proj": [], "none": ["nomri"], "cnn": ["mricnn"]}[args.mri])
                                 + ([f"P-{args.prior}"] if args.prior != "seed" else [])
                                 + (["etext"] if args.ent_emb else []))
    vdir = RESULTS / args.tag / args.dataset / name
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "config.json").write_text(json.dumps({k: v for k, v in vars(args).items()}, ensure_ascii=False, indent=1))
    for s in args.seeds:
        if (vdir / f"metrics_seed_{s}.json").exists():
            continue
        run_seed(args, arrs, info, s, vdir)
    print("DONE", args.dataset, args.tag, name, flush=True)


if __name__ == "__main__":
    main()
