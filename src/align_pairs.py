"""S5（GPU 服务器）：逐对判断两个测验是否等价（取 Yes 的概率），再一对一匹配；分数范围由 LLM 从说明里读出。只读量表说明，没有病人数据。

用法：CUDA_VISIBLE_DEVICES=1 ~/.venv/bin/python align_pairs.py Qwen3.5-9B Qwen3.5-4B Qwen3.5-2B
"""
import collections, gc, json, re, sys
from pathlib import Path
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
from kb_agent import LLM

PAIR = """Test A: {a}
Test B: {b}

Two versions of a cognitive test battery used different instruments. Could Test B be the counterpart of Test A in the other version? They must measure the same ability with the same task type, the same condition (immediate vs delayed; forward vs backward) and the same kind of score (number of correct trials vs longest span). They need not be the same instrument.
Answer with one word, Yes or No."""
RNG = """Variable: {a}
What are the minimum and maximum possible raw scores stated in this description? Reply with JSON only: {{"min": x, "max": x}}"""

for name in sys.argv[1:]:
    llm = LLM(str(Path.home() / "models" / name), "cuda"); tok = llm.tok; res = {}
    ids = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws})
    Y, N = ids(["Yes", " Yes", "yes"]), ids(["No", " No", "no"])

    @torch.no_grad()
    def p_yes(prompts, bs=16):
        out = []
        for i in range(0, len(prompts), bs):
            b = tok([llm.chat(p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True).to("cuda")
            l = llm.model(**b, logits_to_keep=1).logits[:, -1].float()
            out += torch.sigmoid(torch.logsumexp(l[:, Y], 1) - torch.logsumexp(l[:, N], 1)).tolist()
        return out
    for d in ("o2n", "n2o"):
        q = json.load(open(f"kb/align_{d}.json")); new, old = q["new"], q["old"]
        f = p_yes([PAIR.format(a=n["description"], b=o["description"]) for n in new for o in old])
        r = p_yes([PAIR.format(a=o["description"], b=n["description"]) for n in new for o in old])
        P = ((np.array(f) + np.array(r)) / 2).reshape(len(new), len(old))      # 两种顺序取平均
        lo = np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6)))
        I, J = linear_sum_assignment(-lo)
        need = new + [old[j] for j in J]; rg = {}
        for x, g in zip(need, llm.generate([RNG.format(a=x["description"]) for x in need], 5, seed=2029, max_new=60, bs=8)):
            v = [tuple(map(float, (m.group(1), m.group(2)))) for s in g if (m := re.search(r'"min":\s*(-?[\d.]+).*?"max":\s*(-?[\d.]+)', s, re.S))]
            rg[x["field"]] = collections.Counter(v).most_common(1)[0][0] if v else None
        res[d] = {}
        for i, j in zip(I, J):
            a, b = new[i]["field"], old[j]["field"]; top = np.argsort(-P[i])[:3]
            ok = rg[a] and rg[b]
            res[d][a] = {"match": b if ok else "none", "p_yes": float(P[i, j]), "range": [*rg[a], *rg[b]] if ok else None,
                         "top3": [[old[k]["field"], round(float(P[i, k]), 4)] for k in top]}
            print(name, d, a, "->", b, round(float(P[i, j]), 3), rg[a], rg[b], "| top3", res[d][a]["top3"], flush=True)
    json.dump(res, open(f"out/align1to1_{name}.json", "w"), indent=1)
    del llm; gc.collect(); torch.cuda.empty_cache()
