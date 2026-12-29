"""V6（服务器，模型拆到两张卡，各留余量）：给每项认知测验建“测验 → 认知功能节点”的软边。只读量表说明和 PrimeKG 节点名，没有病人数据、没有标签。

节点：图智能体第一轮为这 14 项测验检索到的 PrimeKG 候选实体的并集。边权：LLM 对“这项测验主要测的就是这个节点描述的能力吗”取 Yes 的概率。
另问每对测验是否测同一种能力（不经过节点），作为“不用图”的对照。用法：python v6_graph.py Qwen3.5-9B
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from kb_agent import LLM

T = "boston lm_imm lm_del digitF digitFL digitB digitBL mint craft_imm craft_del numberF numberFL numberB numberBL".split()
EDGE = """Cognitive test: {a}
Knowledge-graph concept (PrimeKG phenotype): {k}

Is this concept the main cognitive function that is impaired when a person scores poorly on this test? Answer Yes only if the test is primarily designed to measure that function.
Answer with one word, Yes or No."""
PAIR = """Test A: {a}
Test B: {b}

Do Test A and Test B primarily measure the same cognitive function (for example both episodic memory, both attention and working memory, or both naming), even if the format, the delay or the scoring differs?
Answer with one word, Yes or No."""

if __name__ == "__main__":
    name = sys.argv[1]; kb = {r["field"]: r for r in json.load(open("kb/kb_Qwen3.5-9B_NACC.json"))}; D = {f: kb[f]["description"] for f in T}
    nodes = sorted({c for f in T for c in kb[f]["candidates"]}); llm = LLM.__new__(LLM); path = str(Path.home() / "models" / name); llm.tok = tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    llm.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto", max_memory={0: "10GiB", 1: "11GiB"}).eval(); t0 = time.time()
    ids = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws}); Y, N = ids(["Yes", " Yes", "yes"]), ids(["No", " No", "no"])

    @torch.no_grad()
    def p_yes(ps, bs=16):
        o = []
        for i in range(0, len(ps), bs):
            b = tok([llm.chat(p) for p in ps[i:i + bs]], return_tensors="pt", padding=True).to("cuda:0"); l = llm.model(**b, logits_to_keep=1).logits[:, -1].float()
            o += torch.sigmoid(torch.logsumexp(l[:, Y], 1) - torch.logsumexp(l[:, N], 1)).tolist(); print(i, len(ps), f"{time.time() - t0:.0f}s", flush=True)
        return o
    E = np.array(p_yes([EDGE.format(a=D[f], k=k) for f in T for k in nodes])).reshape(len(T), -1); P = np.array(p_yes([PAIR.format(a=D[f], b=D[g]) for f in T for g in T])).reshape(len(T), -1)
    json.dump(dict(model=name, tests=T, nodes=nodes, edge=E.round(5).tolist(), pair=((P + P.T) / 2).round(5).tolist()), open(f"out/graph_{name}.json", "w"), indent=0)
    for i, f in enumerate(T):
        print(f, [(nodes[j], round(E[i, j], 2)) for j in np.argsort(-E[i])[:5]], "| 同功能:", [T[j] for j in range(len(T)) if (P + P.T)[i, j] / 2 > .5 and j != i])
