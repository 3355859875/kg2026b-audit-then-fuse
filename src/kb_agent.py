"""S2b 第 2 步（GPU 服务器，GPU）：图智能体（GraphRAG + LLM）为每个映射字段构建知识先验。

流程（每个字段）：
  1. 检索：候选实体 = 种子表锚点 + 它在 PrimeKG 上的一跳层级邻居（kb_inputs.py 已取好）
     + 用 Qwen3-Embedding 对 PrimeKG 全部表型 / 疾病名做向量检索的前 K 个（查询 = 字段说明）。
  2. 生成：LLM 读字段说明和候选实体，输出 JSON：方向、原始量表上的异常切点、最具体的锚定实体、置信度、实体定义、依据。
     不给 LLM 看种子表的手写规则，事后再对比。
  3. 自一致：每个字段采样 N 次，方向取多数，切点取多数方向样本的中位数，锚点取多数；一致率记下来。
  4. 实体文本嵌入：对所有出现过的实体名（种子表 + LLM 锚点）算 Qwen3-Embedding 向量，供 train_soft.py --ent-emb text 用。

用法（服务器 ~/kg_s2b/ 下）：
  ~/.venv/bin/python kb_agent.py --model Qwen3.5-9B --datasets NACC ADNI --samples 5
输出 out/kb_<模型>_<D>.json（逐字段：候选、每次采样、汇总）、out/ent_text_<模型>_<D>.npz
"""
import argparse
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

HOME = Path.home()
MODELS = HOME / "models"
OUT = Path("out")
EMB_INSTRUCT = "Instruct: Given a description of a clinical assessment item, retrieve the phenotype or disease concept it measures\nQuery:"

PROMPT = """We are building a knowledge-guided classifier that diagnoses older adults as normal cognition, mild cognitive impairment, or dementia (cohort: {cohort}; typical participant about 72 years old with about 15 years of education).

Clinical field: `{field}`
Description: {description}

Candidate knowledge-graph entities (from PrimeKG, retrieved by graph neighborhood and semantic search):
{candidates}

Tasks:
1. direction: does a higher value indicate worse status ("higher_worse") or does a lower value ("lower_worse")?
2. cutoff: a number on the raw scale described above. A record is abnormal when value > cutoff (higher_worse) or value < cutoff (lower_worse). Follow common clinical practice for a typical older adult; use a half-integer for integer-valued scales.
3. anchor: the single candidate entity that this field most specifically measures or indicates. Copy its name exactly from the list.
4. confidence: a number from 0 to 1, how well established this cutoff is in clinical practice.
5. definition: one sentence defining the anchor entity in clinical terms.

Reply with exactly one JSON object and nothing else:
{{"direction": "...", "cutoff": 0.0, "anchor": "...", "confidence": 0.0, "definition": "...", "rationale": "at most 25 words"}}"""


VERIFY = """You previously proposed a knowledge rule for a clinical field. Check it against evidence from the training data of the {cohort} cohort and revise it if needed.

Clinical field: `{field}`
Description: {description}

Candidate knowledge-graph entities:
{candidates}

Your previous answer:
{previous}

Training-data evidence (training split only):
- Spearman correlation between the field value and diagnosis severity (0 = normal, 1 = MCI, 2 = dementia): {rho} (positive means higher values go with more severe diagnosis), n = {n}
- Under your rule, the fraction flagged abnormal is {nc} in normal-cognition participants, {mci} in MCI, {dem} in dementia.

A sound rule should point in the same direction as the evidence and should flag only a small fraction of normal-cognition participants while flagging more in MCI and dementia. Also re-check that the anchor entity is what this field actually measures.

Reply with exactly one JSON object and nothing else:
{{"direction": "...", "cutoff": 0.0, "anchor": "...", "confidence": 0.0, "definition": "...", "rationale": "at most 25 words"}}"""


class Embedder:
    def __init__(self, path, device):
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModel.from_pretrained(path, dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            h = self.model(**b).last_hidden_state[:, -1]           # 左填充，最后一个位置就是末 token（官方 last-token pooling）
            out.append(F.normalize(h.float(), dim=-1).cpu())
        return torch.cat(out).numpy()


class LLM:
    def __init__(self, path, device):
        self.proc = AutoProcessor.from_pretrained(path)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        self.device = device

    def chat(self, prompt):
        msgs = [{"role": "system", "content": "You are a clinical neuropsychologist and biomedical knowledge-graph curator."},
                {"role": "user", "content": prompt}]
        kw = {"enable_thinking": False} if "enable_thinking" in (self.tok.chat_template or "") else {}
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    @torch.no_grad()
    def generate(self, prompts, n, seed, max_new=320, bs=12):
        texts = [self.chat(p) for p in prompts for _ in range(n)]
        outs = []
        torch.manual_seed(seed)
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], return_tensors="pt", padding=True).to(self.device)
            g = self.model.generate(**b, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
            outs += self.tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
        return [outs[k * n:(k + 1) * n] for k in range(len(prompts))]


def parse(text, cands):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
        d = str(j["direction"]).strip().lower()
        if d not in ("higher_worse", "lower_worse"):
            return None
        a = str(j["anchor"]).strip()
        low = {c.lower(): c for c in cands}
        return {"direction": d, "cutoff": float(j["cutoff"]), "anchor": low.get(a.lower(), a),
                "anchor_in_list": a.lower() in low, "confidence": float(j.get("confidence", 0.5)),
                "definition": str(j.get("definition", "")), "rationale": str(j.get("rationale", ""))}
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


def aggregate(samples):
    ok = [s for s in samples if s]
    if not ok:
        return None
    d, nd = Counter(s["direction"] for s in ok).most_common(1)[0]
    same = [s for s in ok if s["direction"] == d]
    anchors = Counter(s["anchor"] for s in same if s["anchor_in_list"])
    a, na = anchors.most_common(1)[0] if anchors else (None, 0)
    defs = [s["definition"] for s in same if s["anchor"] == a]
    return {"direction": d, "cutoff": statistics.median(s["cutoff"] for s in same), "anchor": a,
            "confidence": float(np.mean([s["confidence"] for s in same])), "n_valid": len(ok),
            "direction_agree": nd / len(ok), "anchor_agree": na / len(ok),
            "cutoff_spread": float(np.ptp([s["cutoff"] for s in same])), "definition": defs[0] if defs else ""}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen3.5-9B")
    p.add_argument("--datasets", nargs="+", default=["NACC", "ADNI"])
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--topk", type=int, default=12)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0, help="冒烟：每个数据集只跑前几个字段")
    p.add_argument("--verify", action="store_true",
                   help="核验轮：读 out/kb_<模型>_<D>.json 和 kb/evidence_<模型>_<D>.json（训练集证据），让 LLM 修订，输出 kb_<模型>-verified_<D>.json")
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    emb = Embedder(MODELS / "Qwen3-Embedding-0.6B", a.device)
    terms = pd.read_csv("kb/kg_terms.csv")
    cache = OUT / "kg_terms_emb.npy"
    if cache.exists():
        T = np.load(cache)
    else:
        T = emb(terms.name.tolist())
        np.save(cache, T)
    print("术语向量", T.shape, f"{time.time() - t0:.0f}s", flush=True)
    llm = LLM(MODELS / a.model, a.device)
    print("LLM 已加载", a.model, f"{time.time() - t0:.0f}s", flush=True)
    if a.verify:
        return verify(a, emb, llm, t0)
    for d in a.datasets:
        rows = json.loads(Path(f"kb/fields_{d}.json").read_text())
        if a.limit:
            rows = rows[:a.limit]
        Q = emb([EMB_INSTRUCT + r["description"] for r in rows])
        sims = Q @ T.T
        prompts = []
        for r, s in zip(rows, sims):
            top = [terms.name.iloc[i] for i in np.argsort(-s)[:a.topk]]
            cands = list(dict.fromkeys([r["seed_entity"]] + r["seed_neighbors"][:12] + top))
            r["candidates"], r["retrieved"] = cands, top
            prompts.append(PROMPT.format(cohort=d, field=r["field"], description=r["description"],
                                         candidates="\n".join(f"- {c}" for c in cands)))
        gens = llm.generate(prompts, a.samples, seed=2026)
        for r, g in zip(rows, gens):
            r["samples"] = [parse(x, r["candidates"]) for x in g]
            r["raw"] = g
            r["llm"] = aggregate(r["samples"])
            print(d, r["field"], "→", r["llm"] and {k: r["llm"][k] for k in ("direction", "cutoff", "anchor", "direction_agree")},
                  "| 种子:", r["seed_entity"], r["seed_rule"]["direction"], r["seed_rule"]["cutoff"], flush=True)
        (OUT / f"kb_{a.model}_{d}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        ents = sorted({r["seed_entity"] for r in rows} | {r["llm"]["anchor"] for r in rows if r["llm"] and r["llm"]["anchor"]})
        np.savez(OUT / f"ent_text_{a.model}_{d}.npz", names=np.array(ents), emb=emb(ents))
        print(d, "完成", f"{time.time() - t0:.0f}s", "无效采样",
              sum(s is None for r in rows for s in r["samples"]), "/", len(rows) * a.samples, flush=True)


def fmt(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def verify(a, emb, llm, t0):
    for d in a.datasets:
        rows = json.loads((OUT / f"kb_{a.model}_{d}.json").read_text())
        ev = json.loads(Path(f"kb/evidence_{a.model}_{d}.json").read_text())
        prompts = []
        for r in rows:
            L, e = r["llm"] or {}, ev[r["field"]]
            prev = json.dumps({k: L.get(k) for k in ("direction", "cutoff", "anchor", "confidence")})
            prompts.append(VERIFY.format(cohort=d, field=r["field"], description=r["description"],
                                         candidates="\n".join(f"- {c}" for c in r["candidates"]), previous=prev,
                                         rho=fmt(e.get("rho")), n=e["n"], nc=fmt(e.get("nc_flag")),
                                         mci=fmt(e.get("mci_flag")), dem=fmt(e.get("dem_flag"))))
        gens = llm.generate(prompts, a.samples, seed=2027)
        for r, g in zip(rows, gens):
            r["first_pass"] = r["llm"]
            r["samples"] = [parse(x, r["candidates"]) for x in g]
            r["raw"] = g
            r["llm"] = aggregate(r["samples"]) or r["first_pass"]
            f0 = r["first_pass"] or {}
            print(d, r["field"], f0.get("direction"), f0.get("cutoff"), f0.get("anchor"), "→",
                  r["llm"] and (r["llm"]["direction"], r["llm"]["cutoff"], r["llm"]["anchor"]), flush=True)
        name = f"{a.model}-verified"
        (OUT / f"kb_{name}_{d}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        ents = sorted({r["seed_entity"] for r in rows} | {r["llm"]["anchor"] for r in rows if r["llm"] and r["llm"]["anchor"]})
        np.savez(OUT / f"ent_text_{name}_{d}.npz", names=np.array(ents), emb=emb(ents))
        print(d, "核验完成", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
