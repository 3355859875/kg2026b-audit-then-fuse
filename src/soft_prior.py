"""S2a：把 DemRKG 的 0/1 阈值激活规则改写成“到阈值的有符号距离”（知识先验），并给出缺失标记。

DemRKG 的病人映射（仓库 `<D>_KAMT_DemRKG_build.ipynb` 阶段 3）对每个映射字段做硬判断：
  NACC：认知测验按训练集 NC 组的年龄 × 教育分组常模算 z 分，越低越差的 z < -1.5、越高越差的 z > 1.5 为异常；
        分组缺失时用经验阈值（命名 / 流畅性 < 15、逻辑记忆 <= 8、trailA > 78、trailB > 273、数字广度 < 5）；
        gds >= 5；其余映射字段（NPI-Q、FAQ、病史）> 0。原始值为空或为 -4 / -1 / 88 / 99 时跳过。
  ADNI：原始值上的固定阈值（mmse <= 24、moca < 26、cdr > 0 …），其余 > 0；空或 -4 / -1 时跳过。
一个实体被激活 = 映射到它的任一字段异常。

本脚本对每个（记录，映射字段）算有符号距离 m（> 0 表示异常；z 分规则用 z 的单位，原始阈值规则用“原始差 / 该字段训练集标准差”），
硬激活 = 1[m > 0] 与上面的规则逐条等价；不可判断（空值、跳过的编码）记 NaN。
另给出每个临床字段的缺失标记（原始值为空或为 -4 / -1）。仓库预处理把空值和无法转换的值先替换成 0.0，
中位数填补器因此从未生效，模型输入里缺失与真实的 0 混在一起。

用法（在 src/ 下）：~/.local/bin/uv run python soft_prior.py NACC ADNI
输出 ../data/prior/<D>/prior.npz 和 check.json（硬激活与发布版病人实体的一致率）
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import DATA, SPLITS, T4_DATA, feature_names, load_inputs, seed_table

FILES = {"NACC": ["NACC_normal.csv", "NACC_mci.csv", "NACC_ad.csv"], "ADNI": ["normal.csv", "mci.csv", "AD.csv"]}
NACC_LOWER = ['boston', 'mint', 'animal', 'Fwords', 'lm_imm', 'craft_imm', 'lm_del', 'craft_del', 'digitB', 'digitBL',
              'digitF', 'digitFL', 'numberB', 'numberBL', 'numberF', 'numberFL']
NACC_HIGHER = ['trailA', 'trailB']
# 经验阈值写成“异常一侧的方向 s 和切点 c”：s=+1 表示 x > c 异常，s=-1 表示 x < c 异常（整数分数的 <= / < 换成半格切点）
NACC_FALLBACK = {**{k: (-1, 14.5) for k in ['boston', 'mint', 'animal', 'Fwords']},
                 **{k: (-1, 8.5) for k in ['lm_imm', 'craft_imm', 'lm_del', 'craft_del']},
                 'trailA': (1, 78.5), 'trailB': (1, 273.5),
                 **{k: (-1, 4.5) for k in ['digitB', 'digitBL', 'digitF', 'digitFL', 'numberB', 'numberBL', 'numberF', 'numberFL']}}
ADNI_RULES = {"mmse": (-1, 24.5), "moca": (-1, 25.5), "cdr": (1, 0.25), "cdrSum": (1, 0.25), "boston": (-1, 14.5),
              "animal": (-1, 14.5), "vege": (-1, 14.5), "lm_imm": (-1, 8.5), "lm_del": (-1, 8.5), "trailA": (1, 78.5),
              "trailB": (1, 273.5), "digitB": (-1, 4.5), "digitF": (-1, 4.5), "digitBL": (-1, 4.5), "digitFL": (-1, 4.5),
              "gds": (1, 4.5)}
DEFAULT_RULE = (1, 0.5)  # 其余映射字段 x > 0（NPI-Q / FAQ / 病史都是整数编码，用半格切点）
SKIP = {"NACC": ['', 'nan', '-4', '-1', '88', '99', '88.0', '99.0'], "ADNI": ['', 'nan', '-4', '-1']}


def raw_frame(dataset):
    df = pd.concat([pd.read_csv(T4_DATA / "cohorts" / dataset / f, low_memory=False) for f in FILES[dataset]])
    df.columns = [c.lstrip("﻿") for c in df.columns]
    return df.set_index(df["filename"].astype(str).str.strip())


def usable(val, dataset):
    """与仓库判断完全相同：空 / 跳过编码 / 无法转浮点 → None。"""
    if pd.isna(val) or str(val).strip().lower() in SKIP[dataset]:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def nacc_norms(df_train_nc):
    """训练集 NC 组的年龄 × 教育分组常模（与仓库相同：样本 < 30 的组用全局 NC 统计）。"""
    d = df_train_nc.copy()
    for c in ["age", "education"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["age_group"] = pd.cut(d["age"], bins=[0, 65, 75, 120], labels=['<65', '65-75', '>75'])
    d["edu_group"] = pd.cut(d["education"], bins=[0, 12, 30], labels=['<=12', '>12'])
    norms = {}
    for col in NACC_LOWER + NACC_HIGHER:
        d[col] = pd.to_numeric(d[col], errors="coerce")
        valid = d[~d[col].isin([88, 99, 88.0, 99.0, -4, -1])]
        glob = {"mean": valid[col].mean(), "std": valid[col].std()}
        stats = valid.groupby(["age_group", "edu_group"], observed=False)[col].agg(["mean", "std", "count"]).to_dict(orient="index")
        norms[col] = {k: (v if pd.notna(v["count"]) and v["count"] >= 30 else glob) for k, v in stats.items()}
    return norms


def groups_of(row):
    age, edu = pd.to_numeric(row.get("age"), errors="coerce"), pd.to_numeric(row.get("education"), errors="coerce")
    ag = pd.cut([age], bins=[0, 65, 75, 120], labels=['<65', '65-75', '>75'])[0]
    eg = pd.cut([edu], bins=[0, 12, 30], labels=['<=12', '>12'])[0]
    return ag, eg


def build(dataset):
    data, names, modality = load_inputs(dataset)
    raw = raw_frame(dataset)
    seeds = seed_table(dataset)
    mapping = seeds[seeds.category.isin(["Clinical_Mapping", "Phenotype"])]
    fields = [f for f in dict.fromkeys(mapping.feature) if f in raw.columns]
    f2e = dict(zip(mapping.feature, mapping.node))
    entities = list(dict.fromkeys(f2e[f] for f in fields))
    clin = [n for n, m in zip(names, modality) if m != "mri"]

    rec = {s: [r.split(":", 2)[2] for r in data[s]["record"]] for s in SPLITS}
    R = {s: raw.loc[rec[s]] for s in SPLITS}
    # 原始阈值规则的尺度：该字段训练集上可用值的标准差
    sd = {}
    for f in fields:
        v = [usable(x, dataset) for x in R["train"][f]]
        v = np.array([x for x in v if x is not None])
        sd[f] = float(v.std()) if len(v) > 1 and v.std() > 0 else 1.0
    norms = nacc_norms(R["train"][data["train"]["y"] == 0]) if dataset == "NACC" else None

    def margin(f, val, row):
        if dataset == "ADNI":
            sgn, c = ADNI_RULES.get(f, DEFAULT_RULE)
            return sgn * (val - c) / sd[f]
        if f not in NACC_LOWER + NACC_HIGHER:
            c = 4.5 if f == "gds" else DEFAULT_RULE[1]
            return (val - c) / sd[f]
        ag, eg = groups_of(row)
        st = norms[f].get((ag, eg)) if pd.notna(ag) and pd.notna(eg) else None
        if st and pd.notna(st["mean"]) and pd.notna(st["std"]):
            z = (val - st["mean"]) / max(st["std"], 1e-5)
            return (-1.5 - z) if f in NACC_LOWER else (z - 1.5)
        sgn, c = NACC_FALLBACK[f]
        return sgn * (val - c) / sd[f]

    out, check = {}, {}
    for s in SPLITS:
        M = np.full((len(rec[s]), len(fields)), np.nan, np.float32)
        for i, (_, row) in enumerate(R[s].iterrows()):
            for j, f in enumerate(fields):
                v = usable(row[f], dataset)
                if v is not None:
                    M[i, j] = margin(f, v, row)
        miss = np.zeros((len(rec[s]), len(clin)), np.float32)
        for j, c in enumerate(clin):
            col = R[s][c]
            num = pd.to_numeric(col, errors="coerce")
            miss[:, j] = (col.isna() | num.isin([-4, -1])).to_numpy()
        out[f"margin_{s}"], out[f"miss_{s}"] = M, miss
        # 硬激活复刻 vs 发布版病人实体
        hard = [{f2e[f] for j, f in enumerate(fields) if M[i, j] > 0} for i in range(len(rec[s]))]
        pub = [set(e) for e in data[s]["entities"]]
        same = sum(h == p for h, p in zip(hard, pub))
        check[s] = {"records": len(pub), "same_entity_set": same, "rate": round(same / len(pub), 4)}
    meta = {"fields": fields, "field_entity": [f2e[f] for f in fields], "entities": entities, "clinical": clin,
            "field_sd": sd, "check": check}
    d = DATA / "prior" / dataset
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "prior.npz", **out)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    miss_rate = {c: float(np.concatenate([out[f"miss_{s}"][:, j] for s in SPLITS]).mean()) for j, c in enumerate(clin)}
    print(dataset, "映射字段", len(fields), "实体", len(entities), "硬激活复刻一致率", check,
          "缺失率>0 的字段", sum(v > 0 for v in miss_rate.values()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+")
    for d in p.parse_args().datasets:
        build(d)


if __name__ == "__main__":
    main()
