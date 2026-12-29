"""S1：只用 PrimeKG 路径（不用 LLM）构建临床变量知识图。

节点三类：
  F 特征节点：x 里的临床字段（EHR + BIO，不含 MRI 的 64 维随机投影），每个字段按 DemRKG 种子表锚到一个 PrimeKG 节点（可能没有）
  E 实体节点：种子表里出现的全部 PrimeKG 节点（字段锚点 + 核心种子），病人激活的实体都在其中
  M 中介节点：不在 E 里、与至少 2 个 E 节点在 PrimeKG 上直接相连的节点，按“连到的 E 节点数 / log2(2 + 度)”打分取前 M 个
     （度惩罚压掉枢纽节点）。它们没有病人数值，是“未测量的机制隐节点”（如 NOS3、TNF、INS）
边：F–E（字段测量的是该实体）、E∪M 在 PrimeKG 上的诱导子图（去掉 DemRKG 黑名单里的节点类型和关系）。

用法（在 src/ 下）：
  ~/.local/bin/uv run python build_vgraph.py NACC ADNI --mediators 32
输出 ../data/vgraph/<D>/graph_path_m<M>.json 和 mediators_m<M>.csv、build_stats_m<M>.json
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from common import BLACKLIST_RELS, BLACKLIST_TYPES, DATA, PRIMEKG_CSV, load_inputs, seed_table


def load_primekg():
    t0 = time.time()
    kg = pd.read_csv(PRIMEKG_CSV, usecols=["display_relation", "x_index", "x_type", "x_name", "y_index", "y_type", "y_name"],
                     low_memory=False)
    n_raw = len(kg)
    kg = kg[~kg.x_type.isin(BLACKLIST_TYPES) & ~kg.y_type.isin(BLACKLIST_TYPES) & ~kg.display_relation.isin(BLACKLIST_RELS)]
    nodes = pd.concat([kg[["x_index", "x_name", "x_type"]].set_axis(["i", "name", "type"], axis=1),
                       kg[["y_index", "y_name", "y_type"]].set_axis(["i", "name", "type"], axis=1)]).drop_duplicates("i")
    nodes = nodes.set_index("i")
    print(f"PrimeKG 读入 {n_raw} 行，去黑名单后 {len(kg)} 行，{len(nodes)} 个节点，{time.time() - t0:.0f}s", flush=True)
    return kg, nodes, {"rows_raw": n_raw, "rows_filtered": int(len(kg)), "nodes": int(len(nodes))}


def build(dataset, kg, nodes, n_mediators):
    data, names, modality = load_inputs(dataset)
    seeds = seed_table(dataset)
    by_name = defaultdict(list)
    for i, n in nodes["name"].items():
        by_name[n].append(i)

    # E：种子表里的全部节点（保持种子表顺序，去重）
    ent_names = list(dict.fromkeys(seeds.node))
    missing = [n for n in ent_names if n not in by_name]
    assert not missing, f"种子节点不在 PrimeKG：{missing}"
    multi = {n: len(by_name[n]) for n in ent_names if len(by_name[n]) > 1}
    ent_idx = [by_name[n][0] for n in ent_names]

    # 病人激活的实体必须都在 E 里
    act = {e for s in data.values() for row in s["entities"] for e in row}
    assert act <= set(ent_names), f"激活实体不在种子表：{act - set(ent_names)}"

    # F：x 里的临床字段（不含 MRI）
    feat = [(j, n) for j, (n, m) in enumerate(zip(names, modality)) if m != "mri"]
    f2node = dict(zip(seeds.feature, seeds.node))
    feat_anchor = [f2node.get(n) for _, n in feat]

    # 无向邻接（去重）与度
    x, y = kg.x_index.to_numpy(), kg.y_index.to_numpy()
    rel = kg.display_relation.to_numpy()
    u, v = np.minimum(x, y), np.maximum(x, y)
    pairs = pd.DataFrame({"u": u, "v": v, "rel": rel}).drop_duplicates(["u", "v"])
    deg = pd.concat([pairs.u, pairs.v]).value_counts()

    # M：与 >=2 个 E 节点直接相连的非 E 节点
    eset = set(ent_idx)
    e_mask_u, e_mask_v = pairs.u.isin(eset), pairs.v.isin(eset)
    touch = pd.concat([pairs.loc[e_mask_u & ~e_mask_v, ["v", "u"]].set_axis(["cand", "e"], axis=1),
                       pairs.loc[e_mask_v & ~e_mask_u, ["u", "v"]].set_axis(["cand", "e"], axis=1)])
    cnt = touch.groupby("cand").e.nunique()
    cnt = cnt[cnt >= 2]
    cand = pd.DataFrame({"n_anchor": cnt, "degree": deg.reindex(cnt.index).to_numpy()})
    cand["score"] = cand.n_anchor / np.log2(2 + cand.degree)
    cand["name"] = nodes.loc[cand.index, "name"].to_numpy()
    cand["type"] = nodes.loc[cand.index, "type"].to_numpy()
    cand = cand.sort_values(["score", "n_anchor"], ascending=False)
    med = cand.head(n_mediators)
    med_idx = med.index.tolist()

    # 节点表：F, E, M
    node_list = ([{"kind": "F", "name": n, "col": j, "anchor": a} for (j, n), a in zip(feat, feat_anchor)]
                 + [{"kind": "E", "name": n, "primekg_index": int(i)} for n, i in zip(ent_names, ent_idx)]
                 + [{"kind": "M", "name": r["name"], "primekg_index": int(i), "type": r["type"]} for i, r in med.iterrows()])
    pos = {("E", n): k for k, n in enumerate(ent_names, start=len(feat))}
    kg_pos = {int(i): k for k, i in enumerate(ent_idx + med_idx, start=len(feat))}

    edges = []
    for k, a in enumerate(feat_anchor):
        if a is not None and ("E", a) in pos:
            edges.append((k, pos[("E", a)], "measures"))
    sub = pairs[pairs.u.isin(kg_pos) & pairs.v.isin(kg_pos)]
    for r in sub.itertuples(index=False):
        edges.append((kg_pos[int(r.u)], kg_pos[int(r.v)], r.rel))

    n_f, n_e, n_m = len(feat), len(ent_names), len(med_idx)
    rel_count = pd.Series([e[2] for e in edges]).value_counts().to_dict()
    stats = {"dataset": dataset, "n_features": n_f, "n_features_anchored": int(sum(a is not None for a in feat_anchor)),
             "n_entities": n_e, "n_entities_activated": len(act), "n_mediators": n_m,
             "n_mediator_candidates": int(len(cand)), "n_edges": len(edges), "edge_types": rel_count,
             "same_name_multi_nodes": multi,
             "edges_E_E": int(sum(1 for a, b, _ in edges if n_f <= a < n_f + n_e and n_f <= b < n_f + n_e)),
             "edges_E_M": int(sum(1 for a, b, _ in edges if (a >= n_f + n_e) != (b >= n_f + n_e) and min(a, b) >= n_f)),
             "edges_M_M": int(sum(1 for a, b, _ in edges if a >= n_f + n_e and b >= n_f + n_e))}
    graph = {"dataset": dataset, "builder": "path", "nodes": node_list, "edges": edges, "stats": stats}
    out = DATA / "vgraph" / dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / f"graph_path_m{n_mediators}.json").write_text(json.dumps(graph, ensure_ascii=False, indent=1))
    cand.head(200).to_csv(out / f"mediator_candidates_m{n_mediators}.csv", index_label="primekg_index")
    (out / f"build_stats_m{n_mediators}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    print("中介节点:", ", ".join(f"{r['name']}({r['type']},{r.n_anchor}/{r.degree})" for _, r in med.iterrows()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+")
    p.add_argument("--mediators", type=int, nargs="+", default=[32])
    a = p.parse_args()
    kg, nodes, kstats = load_primekg()
    for d in a.datasets:
        for m in a.mediators:
            build(d, kg, nodes, m)


if __name__ == "__main__":
    main()
