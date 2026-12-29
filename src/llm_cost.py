"""S3 工作量统计（GPU 服务器）：用各模型自己的分词器精确统计 LLM 的 token 消耗，并读取参数量。

- 知识库构建（kb_agent.py）：按同样的模板重建提示（含 chat 模板），每个字段 × 采样次数；输出 token 用保存下来的原始生成文本计。
- 核验轮：同上，用 VERIFY 模板（只有 9B）。
- 直接诊断（llm_diag.py）：每条记录一次前向，只算输入 token（只取下一个 token 的分布，不生成）。
参数量从 safetensors 索引里读（总参数，含视觉塔；另给语言模型部分）。

用法（服务器 ~/kg_s2b/ 下）：~/.venv/bin/python llm_cost.py → out/llm_cost.json
"""
import json
from pathlib import Path

from safetensors import safe_open
from transformers import AutoTokenizer

from kb_agent import PROMPT, VERIFY, fmt

M = Path.home() / "models"
OUT = Path("out")


def chat_len(tok, text, system=True):
    msgs = ([{"role": "system", "content": "You are a clinical neuropsychologist and biomedical knowledge-graph curator."}]
            if system else []) + [{"role": "user", "content": text}]
    kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    return len(tok.encode(text, add_special_tokens=False))


def params(path):
    tot = lm = 0
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                n = 1
                for s in h.get_slice(k).get_shape():
                    n *= s
                tot += n
                lm += n if "visual" not in k else 0
    return tot, lm


def main():
    res = {}
    for m in ("Qwen3.5-9B", "Qwen3.5-4B", "Qwen3.5-2B"):
        tok = AutoTokenizer.from_pretrained(M / m)
        tot, lm = params(M / m)
        r = {"params_total": tot, "params_language": lm}
        for stage, suffix in (("kb", ""), ("verify", "-verified")):
            fin, fout, calls = 0, 0, 0
            for d in ("NACC", "ADNI"):
                f = OUT / f"kb_{m}{suffix}_{d}.json"
                if not f.exists():
                    continue
                rows = json.loads(f.read_text())
                ev = json.loads(Path(f"kb/evidence_{m}_{d}.json").read_text()) if stage == "verify" else None
                for row in rows:
                    cands = "\n".join(f"- {c}" for c in row["candidates"])
                    if stage == "kb":
                        prompt = PROMPT.format(cohort=d, field=row["field"], description=row["description"], candidates=cands)
                    else:
                        L, e = row["first_pass"] or {}, ev[row["field"]]
                        prev = json.dumps({k: L.get(k) for k in ("direction", "cutoff", "anchor", "confidence")})
                        prompt = VERIFY.format(cohort=d, field=row["field"], description=row["description"], candidates=cands,
                                               previous=prev, rho=fmt(e.get("rho")), n=e["n"], nc=fmt(e.get("nc_flag")),
                                               mci=fmt(e.get("mci_flag")), dem=fmt(e.get("dem_flag")))
                    n_in = chat_len(tok, prompt)
                    for g in row["raw"]:
                        fin += n_in
                        fout += len(tok.encode(g, add_special_tokens=False))
                        calls += 1
            if calls:
                r[stage] = {"calls": calls, "input_tokens": fin, "output_tokens": fout}
        din, dcalls = 0, 0
        if (OUT / f"diag_{m}_NACC.npz").exists():
            for d in ("NACC", "ADNI"):
                z = json.loads(Path(f"kb/diag_{d}.json").read_text())
                for s in z.values():
                    for t in s["text"]:
                        din += chat_len(tok, t, system=False)
                        dcalls += 1
            r["diag"] = {"calls": dcalls, "input_tokens": din, "output_tokens": 0}
        res[m] = r
        print(m, json.dumps(r), flush=True)
    (OUT / "llm_cost.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
