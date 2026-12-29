"""V2：AIBL 诊断。用仓库原模型 KGMultiModalTransformer，查清参考项目 KQC 的提升来自知识还是来自输入处理。

训练循环与 Task4 run_task4.py 相同（Adam、200 轮、取最后一轮、同样的种子和打乱顺序）；输入读 Task4 的 inputs.npz。
方案：demrkg（复核用，应与 Task4 一致）、kqc、kqc_reduce、kqc_random、demrkg_std、nokg_std、kqc_std。
用法（在 src/ 下）：~/.local/bin/uv run python aibl_diag.py kqc kqc_std
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import RESULTS, SEEDS, SPLITS, T4_DATA, T4_RESULTS, load_inputs, metrics

sys.path[:0] = [str(T4_DATA / "repo" / "DemRKG-model" / "clinicalKG" / "KAMT_DemRKG" / "AIBL"), str(T4_DATA / "repo" / "DemRKG-model")]
LABEL_NODES = {"Alzheimer disease", "Dementia"}
GENERIC = {"MAPT", "APP", "PSEN1", "PSEN2", "TREM2", "GFAP", "NEFL"}
L = 16


class ZeroKG(nn.Module):
    def forward(self, query, key=None, value=None, key_padding_mask=None, **kw):
        return torch.zeros_like(query), None


def seed_everything(seed):
    from clinicalKG.run.common.kg_ablation import seed_everything as f
    f(seed)


def sequences(variant, data, names):
    """每条记录的实体名列表 → (序列向量, padding 掩码)。kqc 规则照参考项目 build_kqc_mapping.py。"""
    d = T4_DATA / "cohorts" / "AIBL" / "DementiaHKG"
    emb = np.load(d / "AIBL-DementiaHKG-Embeddings.npy").astype(np.float32)
    e2i = json.loads((d / "AIBL-DementiaHKG-Entity2ID.json").read_text())
    mp = json.loads((d / "AIBL-DementiaHKG-Entities.json").read_text())
    ix = {k: names.index(k) for k in ("apoe", "mmse", "cdr")}
    out, table, rs = {}, {}, np.random.RandomState(2026)
    for s in SPLITS:
        seq, mask = np.zeros((len(data[s]["y"]), L, emb.shape[1]), np.float32), np.ones((len(data[s]["y"]), L), bool)
        for i, rec in enumerate(data[s]["record"]):
            nodes = [n for n in mp[rec.split(":", 2)[2].strip()]["input_nodes"] if n != "[PAD]"]
            if variant.startswith("kqc"):
                nodes = [n for n in nodes if n not in LABEL_NODES | GENERIC | {"APOE", "Cognitive impairment"}]
                if variant != "kqc_reduce":
                    x = data[s]["x"][i]
                    if x[ix["apoe"]] >= 1:
                        nodes.append("APOE")
                    if x[ix["mmse"]] <= 24 or x[ix["cdr"]] >= 0.5:
                        nodes.append("Cognitive impairment")
            for k, n in enumerate(nodes[:L]):
                v = emb[e2i[n]]
                if variant == "kqc_random":
                    if n not in table:
                        r = rs.randn(len(v)).astype(np.float32)
                        table[n] = r / np.linalg.norm(r) * np.linalg.norm(v)
                    v = table[n]
                seq[i, k], mask[i, k] = v, False
        mask[mask.all(1), 0] = False  # 没有任何节点的病人：放一个零向量，避免注意力全被屏蔽
        out[s] = (seq, mask)
    return out


@torch.no_grad()
def predict(model, t):
    model.eval()
    return torch.cat([torch.softmax(model(t[0][i:i + 64], t[1][i:i + 64], t[2][i:i + 64]), 1) for i in range(0, len(t[3]), 64)]).numpy()


def main():
    from AIBL_model import KGMultiModalTransformer
    torch.set_num_threads(2)
    info = json.loads(next(T4_RESULTS.glob("AIBL/run_info_primekg_demrkg*.json")).read_text())
    data, names, _ = load_inputs("AIBL")
    for variant in sys.argv[1:]:
        std = variant.endswith("_std")
        seqs = sequences(variant.removesuffix("_std"), data, names)
        mu, sd = data["train"]["x"].mean(0), data["train"]["x"].std(0)
        T = {}
        for s in SPLITS:
            x = data[s]["x"]
            x = ((x - mu) / np.where(sd > 0, sd, 1)).astype(np.float32) if std else x
            T[s] = (torch.from_numpy(x), torch.from_numpy(seqs[s][0]), torch.from_numpy(seqs[s][1]), torch.from_numpy(data[s]["y"]))
        vdir = RESULTS / "v2_aibl" / "AIBL" / variant
        vdir.mkdir(parents=True, exist_ok=True)
        rows, t0 = [], time.time()
        for seed in SEEDS:
            seed_everything(seed)
            dl = DataLoader(TensorDataset(*T["train"]), batch_size=info["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
            model = KGMultiModalTransformer(ehr_dim=2, img_dim=64, bio_dim=5, embed_dim=128, transe_embed_dim=128, max_seq_len=L)
            if variant.startswith("nokg"):
                for n in [n for n, _ in model.named_children() if n.endswith("_kg_attn")]:
                    setattr(model, n, ZeroKG())
            opt = torch.optim.Adam(model.parameters(), lr=info["learning_rate"], weight_decay=info["weight_decay"])
            for _ in range(info["epochs"]):
                model.train()
                for x, q, m, y in dl:
                    opt.zero_grad()
                    nn.functional.cross_entropy(model(x, q, m), y).backward()
                    opt.step()
                torch.empty((), dtype=torch.int64).random_()  # Task4 每轮遍历一次验证集，会消耗一个全局随机数；对齐后逐位可比
            r = {"seed": seed}
            for s in ("val", "test"):
                p = predict(model, T[s])
                np.savez(vdir / f"pred_{s}_seed_{seed}_ep0.npz", y=data[s]["y"], prob=p)
                r.update({f"{s}_{k}": v for k, v in metrics(data[s]["y"], p).items()})
            rows.append(r)
        pd.DataFrame(rows).to_csv(vdir / "summary.csv", index=False)
        print(variant, f"{time.time() - t0:.0f}s 验证集 F1 {np.mean([r['val_f1'] for r in rows]):.4f} AUC {np.mean([r['val_auc'] for r in rows]):.4f}", flush=True)


if __name__ == "__main__":
    main()
