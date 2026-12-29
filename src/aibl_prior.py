"""V2：AIBL 的知识先验，直接迁移 ADNI 上图智能体建好的条目（mmse、cdr、lm_imm、lm_del），不再调用 LLM。

输出 ../data/prior/AIBL/（缺失标记，baselines.py 用）和 ../data/prior_llm/AIBL/<知识库>/（train_soft.py 用），格式同 soft_prior.py。
用法（在 src/ 下）：~/.local/bin/uv run python aibl_prior.py
"""
import json

import numpy as np
import pandas as pd

from common import DATA, SPLITS, T4_DATA, load_inputs

KB = "llm_full_Qwen3.5-9B-verified-guarded"
FIELDS = ["mmse", "cdr", "lm_imm", "lm_del"]


def main():
    data, names, modality = load_inputs("AIBL")
    clin = [n for n, m in zip(names, modality) if m != "mri"]
    raw = pd.concat([pd.read_csv(T4_DATA / "cohorts" / "AIBL" / f) for f in ("NC.csv", "MCI.csv", "AD.csv")])
    raw = raw.set_index(raw["filename"].astype(str).str.strip())
    rows = {r["field"]: r["llm"] for r in json.loads((DATA / "kb" / "kb_Qwen3.5-9B-verified-guarded_ADNI.json").read_text())}
    R = {s: raw.loc[[r.split(":", 2)[2].strip() for r in data[s]["record"]]] for s in SPLITS}
    val = {s: {f: pd.to_numeric(R[s][f], errors="coerce").mask(lambda v: v.isin([-4, -1])).to_numpy(float) for f in FIELDS}
           for s in SPLITS}
    sd = {f: float(np.nanstd(val["train"][f])) for f in FIELDS}
    out = {}
    for s in SPLITS:
        out[f"margin_{s}"] = np.stack([(1 if rows[f]["direction"] == "higher_worse" else -1) * (val[s][f] - rows[f]["cutoff"]) / sd[f]
                                       for f in FIELDS], 1).astype(np.float32)
        miss = np.zeros((len(R[s]), len(clin)), np.float32)
        for j, c in enumerate(clin):
            miss[:, j] = (R[s][c].isna() | pd.to_numeric(R[s][c], errors="coerce").isin([-4, -1])).to_numpy()
        out[f"miss_{s}"] = miss
    anchors = [rows[f]["anchor"] for f in FIELDS]
    meta = {"fields": FIELDS, "field_entity": anchors, "entities": list(dict.fromkeys(anchors)), "clinical": clin, "field_sd": sd,
            "source": "ADNI 知识库迁移", "llm_model": "Qwen3.5-9B-verified-guarded"}
    for d in (DATA / "prior" / "AIBL", DATA / "prior_llm" / "AIBL" / KB):
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "prior.npz", **out)
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print({f: (rows[f]["direction"], rows[f]["cutoff"], rows[f]["anchor"], round(sd[f], 2)) for f in FIELDS})
    print("训练集缺失率", dict(zip(clin, out["miss_train"].mean(0).round(3).tolist())))


if __name__ == "__main__":
    main()
