"""S5（GPU 服务器）：LLM 只读量表说明，为换代后的测验找对应的旧测验和分数范围。

输入 kb/align_{o2n,n2o}.json（align_xver.py prep 生成，只有字段说明，没有任何病人数据），输出 out/align_<模型>.json。
用法：CUDA_VISIBLE_DEVICES=1 ~/.venv/bin/python align_agent.py --model Qwen3.5-9B
"""
import argparse, collections, json, re, time
from pathlib import Path
from kb_agent import LLM

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--path", required=True); a = ap.parse_args()
PROMPT = """A memory clinic changed its test battery. A diagnostic model was trained with the OLD variables; new patients only have the NEW variable.

NEW variable: {new}

OLD variables:
{old}

Which ONE old variable measures the same ability in the same way (same task type, same recall delay / direction / scoring unit), so that the new score can stand in for it? Answer "none" if there is no equivalent.
Also give the minimum and maximum possible raw score of both variables, from the descriptions.
Reply with JSON only: {{"match": "<number or none>", "new_min": x, "new_max": x, "old_min": x, "old_max": x}}"""
llm = LLM(a.path, "cuda"); res, t0 = {}, time.time()
for d in ("o2n", "n2o"):
    q = json.load(open(f"kb/align_{d}.json"))
    old = "\n".join(f"{i + 1}. {o['description']}" for i, o in enumerate(q["old"]))
    prompts = [PROMPT.format(new=n["description"], old=old) for n in q["new"]]
    gens = llm.generate(prompts, 5, seed=2028, bs=4)
    res[d] = {}
    for n, g in zip(q["new"], gens):
        votes = []
        for s in g:
            m = re.search(r"\{.*?\}", s if isinstance(s, str) else str(s), re.S)
            try:
                j = json.loads(m.group(0)); k = str(j["match"]).strip().rstrip(".")
                votes.append((q["old"][int(k) - 1]["field"] if k.isdigit() else "none", *[float(j[x]) for x in ("new_min", "new_max", "old_min", "old_max")]))
            except Exception:
                votes.append(None)
        ok = [v for v in votes if v]
        best = collections.Counter(v[0] for v in ok).most_common(1)[0] if ok else ("none", 0)
        rng = collections.Counter(v[1:] for v in ok if v[0] == best[0]).most_common(1)[0][0] if ok else None
        res[d][n["field"]] = {"match": best[0], "votes": best[1], "range": rng, "raw": votes}
        print(d, n["field"], "->", best, rng, flush=True)
res["seconds"] = time.time() - t0
Path("out").mkdir(exist_ok=True); json.dump(res, open(f"out/align_{a.model}.json", "w"), indent=1)
