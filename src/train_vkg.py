"""S1：知识结构引导的变量图 Transformer（VKG-Former）训练与评估。

输入信息与 Task4 的 DemRKGL 完全相同：标准化后的 x（EHR + MRI 64 维 + BIO）+ 病人激活的实体集合。
区别只在知识怎么用：每个临床字段、每个实体、每个中介隐节点各是一个 token，
变量知识图上的最短路距离作为注意力偏置（Graphormer 式，每个头一张可学习的距离偏置表），
可选再把注意力限制在 k 跳以内（--mask-hops）。CLS 和 MRI token 与所有 token 相连。

方案（--variants）：
  path    S1 变量图（build_vgraph.py，只用 PrimeKG 路径）
  random  同一节点集合、同一度序列的随机图（double edge swap，每个训练种子一张）
  none    不用图：同样的 token，普通 Transformer（无偏置、无屏蔽）

评估口径与 Task4 一致：训练固定轮数，取最后一轮模型；另在 --eval-epochs 存中间轮次的验证 / 测试预测，
只用于按验证集选轮数和超参，测试集不参与任何选择。

用法（在 src/ 下）：
  ~/.local/bin/uv run python train_vkg.py NACC --variants path random none --tag s1_main
"""
import argparse
import csv
import json
import os
import time

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from torch import nn

from common import DATA, RESULTS, SEEDS, SPLITS, load_inputs, metrics

N_BUCKETS = 7  # 距离 0,1,2,3,>=4,不可达,与 CLS/MRI 的特殊连接


def load_graph(dataset, mediators, builder="path"):
    return json.loads((DATA / "vgraph" / dataset / f"graph_{builder}_m{mediators}.json").read_text())


def rewire(n_nodes, edges, seed):
    """保持度序列的随机重连（简单无向图）。"""
    g = nx.Graph()
    g.add_nodes_from(range(n_nodes))
    g.add_edges_from((a, b) for a, b in edges if a != b)
    m = g.number_of_edges()
    nx.double_edge_swap(g, nswap=10 * m, max_tries=200 * m, seed=seed)
    return list(g.edges())


def bucket_matrix(n_nodes, edges, mask_hops):
    """返回 token 级的距离桶 (T, T) 和允许注意力的布尔矩阵 (T, T)，T = n_nodes + 2（CLS、MRI 在前）。"""
    T = n_nodes + 2
    if edges:
        a = np.array([e[0] for e in edges] + [e[1] for e in edges])
        b = np.array([e[1] for e in edges] + [e[0] for e in edges])
        adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_nodes, n_nodes)).tocsr()
        spd = shortest_path(adj, unweighted=True, directed=False)
    else:
        spd = np.full((n_nodes, n_nodes), np.inf)
        np.fill_diagonal(spd, 0)
    bk = np.where(np.isinf(spd), 5, np.minimum(spd, 4)).astype(np.int64)
    allow = np.ones((n_nodes, n_nodes), bool) if mask_hops <= 0 else (spd <= mask_hops)
    full_b = np.full((T, T), 6, np.int64)
    full_b[2:, 2:] = bk
    full_b[0, 0] = full_b[1, 1] = 0
    full_a = np.ones((T, T), bool)
    full_a[2:, 2:] = allow
    return torch.from_numpy(full_b), torch.from_numpy(full_a)


class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)
        self.attn_drop = dropout

    def forward(self, x, bias):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.attn_drop if self.training else 0.0)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.ln2(x)))


class VKGFormer(nn.Module):
    def __init__(self, n_f, n_e, n_m, mri_dim, n_cls, buckets, allow, use_graph, d=64, layers=2, heads=4, dropout=0.1,
                 bias_init=None):
        super().__init__()
        self.n_f, self.n_e, self.n_m = n_f, n_e, n_m
        self.feat_w = nn.Parameter(torch.randn(n_f, d) * 0.02)
        self.feat_id = nn.Parameter(torch.randn(n_f, d) * 0.02)
        self.ent_id = nn.Parameter(torch.randn(n_e, d) * 0.02)
        self.ent_act = nn.Parameter(torch.randn(n_e, d) * 0.02)
        self.med = nn.Parameter(torch.randn(max(n_m, 1), d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mri = nn.Sequential(nn.Linear(mri_dim, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_cls)
        self.use_graph = use_graph
        self.register_buffer("buckets", buckets, persistent=False)
        self.register_buffer("neg", torch.where(allow, 0.0, float("-inf")), persistent=False)
        # 每层每个头一张距离偏置表；默认初始为 0，--bias-init 给出距离桶 0..5 的初值（图先验初始化）；不用图时固定为 0
        init = torch.zeros(layers, heads, N_BUCKETS)
        if use_graph and bias_init is not None:
            init[:, :, :len(bias_init)] = torch.tensor(bias_init)
        self.bias_table = nn.Parameter(init, requires_grad=use_graph)

    def tokens(self, xf, mri, act):
        B = xf.shape[0]
        f = xf.unsqueeze(-1) * self.feat_w + self.feat_id
        e = self.ent_id + act.unsqueeze(-1) * self.ent_act
        parts = [self.cls.expand(B, -1, -1), self.mri(mri).unsqueeze(1), f, e]
        if self.n_m:
            parts.append(self.med.unsqueeze(0).expand(B, -1, -1))
        return torch.cat(parts, 1)

    def forward(self, xf, mri, act):
        h = self.tokens(xf, mri, act)
        for li, blk in enumerate(self.blocks):
            bias = None
            if self.use_graph:
                bias = (self.bias_table[li][:, self.buckets] + self.neg).unsqueeze(0)
            h = blk(h, bias)
        return self.head(self.ln(h[:, 0]))


def make_arrays(data, graph):
    nodes = graph["nodes"]
    fcols = [n["col"] for n in nodes if n["kind"] == "F"]
    ents = [n["name"] for n in nodes if n["kind"] == "E"]
    eidx = {e: i for i, e in enumerate(ents)}
    mri_cols = [j for j in range(data["train"]["x"].shape[1]) if j not in set(fcols)]
    out = {}
    for s in SPLITS:
        x = data[s]["x"]
        act = np.zeros((len(x), len(ents)), np.float32)
        for i, row in enumerate(data[s]["entities"]):
            for e in row:
                act[i, eidx[e]] = 1
        out[s] = tuple(torch.from_numpy(a) for a in (x[:, fcols], x[:, mri_cols], act, data[s]["y"]))
    return out, len(fcols), len(ents), sum(n["kind"] == "M" for n in nodes), len(mri_cols)


@torch.no_grad()
def predict(model, arrs, bs=256):
    model.eval()
    xf, mri, act, y = arrs
    probs = torch.cat([F.softmax(model(xf[i:i + bs], mri[i:i + bs], act[i:i + bs]), 1) for i in range(0, len(y), bs)])
    return y.numpy(), probs.numpy()


def run_seed(args, dataset, variant, seed, arrs, dims, graph, vdir):
    n_f, n_e, n_m, mri_dim = dims
    n_nodes = len(graph["nodes"])
    edges = [(a, b) for a, b, _ in graph["edges"]]
    if variant == "random":
        edges = rewire(n_nodes, edges, seed)
    buckets, allow = bucket_matrix(n_nodes, edges if variant != "none" else [], args.mask_hops if variant != "none" else 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = VKGFormer(n_f, n_e, n_m, mri_dim, int(arrs["train"][3].max()) + 1, buckets, allow, variant != "none",
                      d=args.d, layers=args.layers, heads=args.heads, dropout=args.dropout, bias_init=args.bias_init)
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and n != "bias_table"]}]
    if model.bias_table.requires_grad:  # 给了 --bias-init 时偏置表不做权重衰减（保住先验）；否则与第一轮调参一样照常衰减
        decay = args.bias_decay or args.bias_init is None
        groups.append({"params": [model.bias_table], "weight_decay": args.wd if decay else 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    xf, mri, act, y = arrs["train"]
    g = torch.Generator().manual_seed(seed)
    hist, evals = [], {}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(y), generator=g)
        tot = 0.0
        for i in range(0, len(y), args.batch):
            b = perm[i:i + args.batch]
            loss = F.cross_entropy(model(xf[b], mri[b], act[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        rec = {"epoch": ep, "train_loss": tot / len(y)}
        if ep % args.log_every == 0 or ep in args.eval_epochs or ep == args.epochs:
            for s in SPLITS:
                yy, pp = predict(model, arrs[s])
                m = metrics(yy, pp)
                rec[f"{s}_loss"] = float(F.nll_loss(torch.log(torch.from_numpy(pp).clamp_min(1e-12)), torch.from_numpy(yy)))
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
    res = {"dataset": dataset, "variant": variant, "seed": seed, "epoch": args.epochs, "seconds": round(time.time() - t0, 1),
           "n_edges": len(edges), "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           **evals[args.epochs], "by_epoch": {str(k): v for k, v in evals.items()}}
    if variant != "none":
        res["bias_table"] = model.bias_table.detach().numpy().round(4).tolist()
    (vdir / f"metrics_seed_{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"{dataset} {variant} seed={seed} {res['seconds']}s val_auc={res['val_auc']:.4f} val_acc={res['val_accuracy']:.4f}",
          flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--variants", nargs="+", default=["path", "random", "none"])
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--tag", required=True)
    p.add_argument("--mediators", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--eval-epochs", type=int, nargs="*", default=[])
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mask-hops", type=int, default=0, help="0 = 只加距离偏置；k>0 = 只允许 k 跳以内的注意力")
    p.add_argument("--bias-init", type=lambda t: [float(v) for v in t.split(",")], default=None,
                   help="距离桶 0..5（自身,1,2,3,>=4,不可达）的偏置初值，如 0,2,1,0,-1,-2；默认全 0")
    p.add_argument("--bias-decay", action="store_true", help="给了 --bias-init 时也对偏置表做权重衰减")
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    data, _, _ = load_inputs(args.dataset)
    graph = load_graph(args.dataset, args.mediators)
    arrs, n_f, n_e, n_m, mri_dim = make_arrays(data, graph)
    out = RESULTS / args.tag / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "n_f": n_f, "n_e": n_e, "n_m": n_m, "mri_dim": mri_dim,
                                                 "graph_stats": graph["stats"]}, ensure_ascii=False, indent=1))
    for v in args.variants:
        vdir = out / v
        vdir.mkdir(exist_ok=True)
        for s in args.seeds:
            if (vdir / f"metrics_seed_{s}.json").exists():
                continue
            run_seed(args, args.dataset, v, s, arrs, (n_f, n_e, n_m, mri_dim), graph, vdir)
    print("DONE", args.dataset, args.tag, flush=True)


if __name__ == "__main__":
    main()
