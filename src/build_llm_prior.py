"""S2b 第 3 步（本机）：把图智能体的输出（kb_agent.py）变成 train_soft.py 能用的知识先验，格式同 soft_prior.py。

三种知识库（消融用，判定规则见作业 README「S2b」）：
  llm_rule     锚点沿用种子表，只把方向和切点换成 LLM 给的（单独看“阈值先验”）
  llm_full     锚点和规则都用 LLM 的（细化锚定：例如逻辑记忆 → 短时记忆受损，而不是笼统的记忆受损）
  llm_compact  llm_full 再去冗余：训练集上硬激活率 < 0.5% 的实体去掉；激活模式 phi 相关 ≥ 0.8 的实体对贪心合并
               （保留映射字段多的那个名字，成员记进 entity_members，文本嵌入取成员均值）。阈值在看结果前定。

有符号距离：m = s · (x − c) / sd_f，s = +1（越高越差）/ −1（越低越差），c = LLM 切点，sd_f = 训练集标准差。
LLM 先验全部来自量表的通用临床切点，不用训练集常模（种子表 NACC 的 z 分规则用了训练集 NC 组常模）。
LLM 未给出有效结果的字段沿用种子规则，并计数。

用法（在 src/ 下）：~/.local/bin/uv run python build_llm_prior.py --model Qwen3.5-9B
输出 ../data/prior_llm/<D>/<知识库>[_<模型>]/prior.npz、meta.json；../data/kb/对比_<模型>.csv（LLM 规则 vs 种子规则）
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import DATA, SPLITS, load_inputs
from soft_prior import raw_frame, usable

KB = DATA / "kb"
MIN_RATE, PHI_MERGE = 0.005, 0.8


def entity_activation(M, field_ent, ents):
    hard = (np.nan_to_num(M, nan=-1) > 0)
    return np.stack([hard[:, [j for j, e in enumerate(field_ent) if e == k]].any(1) for k in ents], 1)


def compact(M_train, field_ent):
    """去冗余：返回 字段 → 新实体 的映射、成员表、过程记录。"""
    fe = list(field_ent)
    log = []
    while True:
        ents = [e for e in dict.fromkeys(fe) if e is not None]          # 已去掉的字段标 None，不算实体
        A = entity_activation(M_train, fe, ents).astype(float)
        rate = A.mean(0)
        low = [e for e, r in zip(ents, rate) if r < MIN_RATE]
        if low:
            log.append({"drop_rare": low, "rates": [round(float(r), 4) for e, r in zip(ents, rate) if r < MIN_RATE]})
            fe = [None if e in low else e for e in fe]
            continue
        C = np.corrcoef(A.T)
        np.fill_diagonal(C, 0)
        C = np.nan_to_num(C)
        i, j = np.unravel_index(np.argmax(C), C.shape)
        if C[i, j] < PHI_MERGE:
            break
        a, b = ents[i], ents[j]
        keep, gone = (a, b) if fe.count(a) >= fe.count(b) else (b, a)
        log.append({"merge": [keep, gone], "phi": round(float(C[i, j]), 3)})
        fe = [keep if e == gone else e for e in fe]
    return fe, log


def build(dataset, model, kbname):
    rows = json.loads((KB / f"kb_{model}_{dataset}.json").read_text())
    seed_meta = json.loads((DATA / "prior" / dataset / "meta.json").read_text())
    seed_npz = np.load(DATA / "prior" / dataset / "prior.npz")
    assert [r["field"] for r in rows] == seed_meta["fields"]
    data, _, _ = load_inputs(dataset)
    raw = raw_frame(dataset)
    rec = {s: [r.split(":", 2)[2] for r in data[s]["record"]] for s in SPLITS}
    fields, sd = seed_meta["fields"], seed_meta["field_sd"]
    fallback = 0
    M = {}
    for s in SPLITS:
        R = raw.loc[rec[s]]
        m = np.full((len(R), len(fields)), np.nan, np.float32)
        for j, r in enumerate(rows):
            L = r["llm"]
            if L is None:  # 没有有效 LLM 结果：直接用种子先验那一列
                m[:, j] = seed_npz[f"margin_{s}"][:, j]
                fallback += s == "train"
                continue
            sgn = 1.0 if L["direction"] == "higher_worse" else -1.0
            for i, v in enumerate(R[r["field"]]):
                x = usable(v, dataset)
                if x is not None:
                    m[i, j] = sgn * (x - L["cutoff"]) / sd[r["field"]]
        M[s] = m
    if kbname == "llm_rule":
        fe = list(seed_meta["field_entity"])
        log = []
    else:
        fe = [r["llm"]["anchor"] if r["llm"] and r["llm"]["anchor"] else r["seed_entity"] for r in rows]
        log = []
        if kbname == "llm_compact":
            fe, log = compact(M["train"], fe)
    keep = [j for j, e in enumerate(fe) if e is not None]
    members = {}
    for e0, e in zip([r["llm"]["anchor"] if kbname != "llm_rule" and r["llm"] and r["llm"]["anchor"] else r["seed_entity"]
                      for r in rows], fe):
        if e is not None:
            members.setdefault(e, set()).add(e0)
    ents = list(dict.fromkeys(fe[j] for j in keep))
    out = {f"margin_{s}": M[s][:, keep] for s in SPLITS}
    out.update({f"miss_{s}": seed_npz[f"miss_{s}"] for s in SPLITS})
    meta = {"fields": [fields[j] for j in keep], "field_entity": [fe[j] for j in keep], "entities": ents,
            "clinical": seed_meta["clinical"], "field_sd": {fields[j]: sd[fields[j]] for j in keep},
            "entity_members": {k: sorted(v) for k, v in members.items()}, "compact_log": log, "llm_model": model,
            "llm_fallback_fields": fallback}
    tag = kbname if model == "Qwen3.5-9B" else f"{kbname}_{model}"
    d = DATA / "prior_llm" / dataset / tag
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "prior.npz", **out)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    A = entity_activation(M["train"][:, keep], meta["field_entity"], ents)
    print(dataset, tag, "字段", len(keep), "实体", len(ents), "训练集平均激活实体数", round(float(A.sum(1).mean()), 2),
          "回退字段", fallback, "去冗余", log if log else "-", flush=True)


def compare(model):
    out = []
    for d in ("NACC", "ADNI"):
        for r in json.loads((KB / f"kb_{model}_{d}.json").read_text()):
            L, S = r["llm"] or {}, r["seed_rule"]
            out.append({"dataset": d, "field": r["field"], "seed_entity": r["seed_entity"], "llm_anchor": L.get("anchor"),
                        "seed_direction": S["direction"], "llm_direction": L.get("direction"),
                        "seed_cutoff": S["cutoff"], "seed_kind": S["kind"], "llm_cutoff": L.get("cutoff"),
                        "llm_confidence": L.get("confidence"), "direction_agree": L.get("direction_agree"),
                        "anchor_agree": L.get("anchor_agree"), "cutoff_spread": L.get("cutoff_spread"),
                        "anchor_in_retrieved": L.get("anchor") in r.get("retrieved", []), "definition": L.get("definition")})
    df = pd.DataFrame(out)
    df.to_csv(KB / f"对比_{model}.csv", index=False)
    v = df.dropna(subset=["llm_direction"])
    print(model, "方向与种子一致", int((v.seed_direction == v.llm_direction).sum()), "/", len(v),
          "| 锚点与种子相同", int((v.seed_entity == v.llm_anchor).sum()), "/", len(v),
          "| 切点相同", int(np.isclose(v.seed_cutoff, v.llm_cutoff.astype(float)).sum()), "/", len(v), flush=True)


def evidence(model):
    """给核验轮（kb_agent.py --verify）准备的训练集证据：只用训练集。
    rho = 字段原始值与诊断等级（0 NC / 1 MCI / 2 痴呆）的 Spearman 相关；nc_flag / dem_flag = 按 LLM 规则判异常的
    NC 组 / 痴呆组比例。"""
    from scipy.stats import spearmanr
    for d in ("NACC", "ADNI"):
        rows = json.loads((KB / f"kb_{model}_{d}.json").read_text())
        data, _, _ = load_inputs(d)
        raw = raw_frame(d).loc[[r.split(":", 2)[2] for r in data["train"]["record"]]]
        y = data["train"]["y"]
        ev = {}
        for r in rows:
            x = np.array([np.nan if (u := usable(v, d)) is None else u for v in raw[r["field"]]])
            ok = ~np.isnan(x)
            e = {"n": int(ok.sum()), "rho": round(float(spearmanr(x[ok], y[ok])[0]), 3)}
            L = r["llm"]
            if L:
                ab = (x > L["cutoff"]) if L["direction"] == "higher_worse" else (x < L["cutoff"])
                e.update({f"{g}_flag": round(float(ab[ok & (y == k)].mean()), 3) for g, k in (("nc", 0), ("mci", 1), ("dem", 2))})
            ev[r["field"]] = e
        (KB / f"evidence_{model}_{d}.json").write_text(json.dumps(ev, indent=1))
        print(d, "证据已写", len(ev))


def guard(model, rho_min=0.1):
    """方向约束（核验轮之后的硬规则，只用训练集）：LLM 给的方向与“字段–诊断等级”Spearman 相关的符号相反
    且 |rho| >= rho_min 时，翻转方向、保留切点。产出 kb_<model>-guarded_<D>.json。"""
    import shutil
    for d in ("NACC", "ADNI"):
        rows = json.loads((KB / f"kb_{model}_{d}.json").read_text())
        ev = json.loads((KB / f"evidence_Qwen3.5-9B_{d}.json").read_text())
        flips = []
        for r in rows:
            L, rho = r["llm"], ev[r["field"]]["rho"]
            if L and rho == rho and abs(rho) >= rho_min:
                want = "higher_worse" if rho > 0 else "lower_worse"
                if L["direction"] != want:
                    r["llm"] = {**L, "direction": want, "guard_flipped": True}
                    flips.append((r["field"], round(rho, 3), L["cutoff"]))
        (KB / f"kb_{model}-guarded_{d}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        shutil.copy(KB / f"ent_text_{model}_{d}.npz", KB / f"ent_text_{model}-guarded_{d}.npz")
        print(d, "方向约束翻转", len(flips), flips)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen3.5-9B")
    p.add_argument("--kbs", nargs="+", default=["llm_rule", "llm_full", "llm_compact"])
    p.add_argument("--evidence", action="store_true", help="只写核验轮用的训练集证据")
    p.add_argument("--guard", action="store_true", help="对 --model 的知识库加方向约束，产出 <model>-guarded")
    a = p.parse_args()
    if a.guard:
        guard(a.model)
        return
    if a.evidence:
        evidence(a.model)
        return
    compare(a.model)
    for d in ("NACC", "ADNI"):
        for k in a.kbs:
            build(d, a.model, k)


if __name__ == "__main__":
    main()
