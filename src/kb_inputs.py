"""S2b 第 1 步（本机）：给图智能体准备输入。

对每个映射字段：字段说明（field_dict.py）、种子表锚定的 PrimeKG 节点、该节点在 PrimeKG 上的一跳邻域
（只取 phenotype_phenotype 边，即 HPO 层级里的上位 / 下位表型；疾病类锚点取 disease_disease 边），
以及种子表的手写规则（只用于事后对比，不进提示词）。另导出 PrimeKG 全部表型和疾病节点名，供服务器上做向量检索。

用法（在 src/ 下）：~/.local/bin/uv run python kb_inputs.py
输出 ../data/kb/fields_<D>.json、../data/kb/kg_terms.csv
"""
import json

import pandas as pd

from common import DATA, PRIMEKG_CSV
from field_dict import describe
from soft_prior import ADNI_RULES, DEFAULT_RULE, NACC_FALLBACK, NACC_HIGHER, NACC_LOWER

KB = DATA / "kb"


def seed_rule(dataset, f):
    """种子表 / 仓库代码里的手写规则，写成（方向，原始切点，说明）。"""
    if dataset == "ADNI":
        s, c = ADNI_RULES.get(f, DEFAULT_RULE)
        return {"direction": "higher_worse" if s > 0 else "lower_worse", "cutoff": c, "kind": "fixed"}
    if f in NACC_LOWER + NACC_HIGHER:
        s, c = NACC_FALLBACK[f]
        return {"direction": "higher_worse" if f in NACC_HIGHER else "lower_worse", "cutoff": c,
                "kind": "norm_z1.5 (fallback cutoff shown)"}
    return {"direction": "higher_worse", "cutoff": 4.5 if f == "gds" else DEFAULT_RULE[1], "kind": "fixed"}


def main():
    kg = pd.read_csv(PRIMEKG_CSV, usecols=["relation", "x_type", "x_name", "y_type", "y_name"], low_memory=False)
    terms = pd.concat([kg[["x_type", "x_name"]].set_axis(["type", "name"], axis=1),
                       kg[["y_type", "y_name"]].set_axis(["type", "name"], axis=1)])
    terms = terms[terms.type.isin(["effect/phenotype", "disease"])].drop_duplicates("name")
    terms.to_csv(KB / "kg_terms.csv", index=False)
    hier = kg[kg.relation.isin(["phenotype_phenotype", "disease_disease"])]
    nb = {}
    for x, y in zip(hier.x_name, hier.y_name):
        nb.setdefault(x, set()).add(y)
        nb.setdefault(y, set()).add(x)
    for d in ("NACC", "ADNI"):
        meta = json.loads((DATA / "prior" / d / "meta.json").read_text())
        rows = []
        for f, e in zip(meta["fields"], meta["field_entity"]):
            rows.append({"field": f, "description": describe(d, f), "seed_entity": e,
                         "seed_neighbors": sorted(nb.get(e, set()))[:40], "seed_rule": seed_rule(d, f)})
        (KB / f"fields_{d}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(d, len(rows), "fields; neighbors per seed:", [len(r["seed_neighbors"]) for r in rows][:12])
    print("terms", len(terms), terms.type.value_counts().to_dict())


if __name__ == "__main__":
    main()
