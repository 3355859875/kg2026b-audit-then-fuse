"""S2b 横向基线：LLM 直接诊断（零样本，不训练）。

把每条记录的临床字段写成文字（人口学、APOE e4、所有映射字段及其量表说明；与模型输入同一组字段，
NACC 不含 mmse / moca / cdr），问 LLM “A 正常 / B MCI / C 痴呆”，取生成提示后下一个 token 在 A、B、C
上的概率（Qwen3.5 关闭思考后答案 token 可能带前导空格，“A”和“ A”两个 id 的概率合并），归一化后当作三类概率，
与模型同口径算 macro F1 / OvR AUC。MRI 随机投影特征没法写成文字，不给。

本机准备输入：~/.local/bin/uv run python llm_diag.py prep          → ../data/kb/diag_<D>.json
服务器运行：  ~/.venv/bin/python llm_diag.py run --model Qwen3.5-9B  → out/diag_<模型>_<D>.npz（val、test 概率）
"""
import json
import sys
from pathlib import Path

import numpy as np

QUESTION = """Below is a research visit record of an older adult from the {cohort} cohort. Missing items are omitted.

{record}

Based on this record, what is the most likely clinical diagnosis?
A. Normal cognition
B. Mild cognitive impairment
C. Dementia
Answer with a single letter."""


def prep():
    from common import DATA, load_inputs
    from field_dict import describe
    from soft_prior import raw_frame, usable
    for d in ("NACC", "ADNI"):
        data, _, _ = load_inputs(d)
        meta = json.loads((DATA / "prior" / d / "meta.json").read_text())
        raw = raw_frame(d)
        out = {}
        for s in ("val", "test"):
            R = raw.loc[[r.split(":", 2)[2] for r in data[s]["record"]]]
            texts = []
            for _, row in R.iterrows():
                lines = [f"- Age: {row['age']}", f"- Sex: {row['gender']}", f"- Education (years): {row['education']}"]
                ap = usable(row["apoe"], d)
                if ap is not None:
                    lines.append(f"- Number of APOE e4 alleles: {int(ap)}")
                for f in meta["fields"]:
                    v = usable(row[f], d)
                    if v is not None:
                        lines.append(f"- {describe(d, f)} Value: {v:g}")
                texts.append(QUESTION.format(cohort=d, record="\n".join(lines)))
            out[s] = {"text": texts, "y": data[s]["y"].tolist()}
        (DATA / "kb" / f"diag_{d}.json").write_text(json.dumps(out, ensure_ascii=False))
        print(d, {s: len(v["text"]) for s, v in out.items()}, "示例长度", len(out["test"]["text"][0]))


def run(model_name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    path = Path.home() / "models" / model_name
    proc = AutoProcessor.from_pretrained(path)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
    ids = {L: sorted({tok.encode(L, add_special_tokens=False)[0], tok.encode(" " + L, add_special_tokens=False)[0]})
           for L in "ABC"}
    print("答案 token", ids, flush=True)
    for d in ("NACC", "ADNI"):
        z = json.loads(Path(f"kb/diag_{d}.json").read_text())
        res = {}
        for s, v in z.items():
            prompts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, **kw)
                       for t in v["text"]]
            probs, top = [], []
            with torch.no_grad():
                for i in range(0, len(prompts), 4):
                    b = tok(prompts[i:i + 4], return_tensors="pt", padding=True).to("cuda:0")
                    lp = torch.log_softmax(model(**b, logits_to_keep=1).logits[:, -1].float(), -1)
                    sc = torch.stack([torch.logsumexp(lp[:, ids[L]], -1) for L in "ABC"], 1)
                    probs.append(torch.softmax(sc, 1).cpu())
                    top.append(torch.logsumexp(sc, 1).exp().cpu())     # A/B/C 三个答案合计占下一个 token 的概率
            res[f"{s}_prob"] = torch.cat(probs).numpy()
            res[f"{s}_y"] = np.array(v["y"])
            res[f"{s}_mass"] = torch.cat(top).numpy()
            acc = (res[f"{s}_prob"].argmax(1) == res[f"{s}_y"]).mean()
            print(d, s, "acc", round(float(acc), 4), "答案概率质量中位数", round(float(np.median(res[f"{s}_mass"])), 4), flush=True)
        np.savez(Path("out") / f"diag_{model_name}_{d}.npz", **res)


def evaluate(models=("Qwen3.5-9B", "Qwen3.5-4B", "Qwen3.5-2B")):
    """本机：与模型同口径的指标；对 DemRKGL（Task4，10 个种子）做病人级配对（LLM 是确定性的，复制 10 份对齐形状）。"""
    import pandas as pd
    from analyze_s1 import load_probs
    from common import DATA, RESULTS, SEEDS, load_inputs, metrics
    from fast_paired import paired_comparison
    rows = []
    for d in ("NACC", "ADNI"):
        data, _, _ = load_inputs(d)
        for m in models:
            f = DATA / "kb" / f"diag_{m}_{d}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            for s in ("val", "test"):
                assert np.array_equal(z[f"{s}_y"], data[s]["y"])
                r = {"dataset": d, "model": m, "split": s, **metrics(z[f"{s}_y"], z[f"{s}_prob"]),
                     "answer_mass_median": float(np.median(z[f"{s}_mass"]))}
                _, B = load_probs(None, d, "demrkg", s, None, list(SEEDS))
                A = np.repeat(z[f"{s}_prob"][None], len(SEEDS), 0)
                for k in ("auc", "f1"):
                    pc = paired_comparison(data[s]["y"], data[s]["patient"], A, B, k, 2000, np.random.default_rng(2026))
                    r.update({f"{k}_vs_demrkg": pc["difference"], f"{k}_ci_low": pc["ci_low"], f"{k}_ci_high": pc["ci_high"],
                              f"{k}_p": pc["p_value"]})
                rows.append(r)
    out = RESULTS / "s2b_llm_diag"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "LLM直接诊断.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "eval":
        evaluate()
    else:
        run(sys.argv[sys.argv.index("--model") + 1])
