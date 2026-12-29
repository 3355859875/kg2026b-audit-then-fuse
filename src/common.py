"""公共定义：路径、各数据集输入特征名、读取 Task4 的划分后输入、评估指标。

S1 复用 Task4 已经准备好的输入（同一份 MRI 裁剪、同一划分、同一组 10 个种子），
保证新模型和 Task4 的 DemRKGL / PrimeKGL / 无知识等基线能逐病人配对比较。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
TASK4 = TASK.parent / "20261126-Task4-DemRKG知识引导测试评估"
T4_DATA = TASK4 / "data"
T4_RESULTS = TASK4 / "results" / "main"
PRIMEKG_CSV = T4_DATA / "primekg" / "kg.csv"
DATA = TASK / "data"
RESULTS = TASK / "results"

# 与仓库 clinicalKG/run/common/config.py 的 10 种子预设一致（Task4 run_info 里记录的就是这一组）
SEEDS = (51, 37, 67, 71, 109, 27, 11, 23, 97, 83)
SPLITS = ("train", "val", "test")

# 各数据集 notebook 里的列选择（CSV 列下标）。x = [EHR | MRI 64 维 | BIO]，与 Task4 inputs.npz 的列顺序一致。
COLS = {
    "NACC": {"csv": "NACC_normal.csv", "ehr": [3, 4, 5, 6, 7] + list(range(60, 108)), "bio": [8] + list(range(18, 60))},
    "ADNI": {"csv": "normal.csv", "ehr": [2, 3, 4, 5, 6, 57, 58, 59, 60, 61, 62, 63, 64, 65],
             "bio": [7, 20, 21, 22, 66, 67] + list(range(24, 57))},
    "AIBL": {"csv": "NC.csv", "ehr": [3, 4], "bio": [5, 18, 19, 20, 21]},
    "PPMI": {"csv": "control.csv", "ehr": [4, 5, 82, 83], "bio": list(range(12, 45)) + [78, 79, 80, 84]},
}
MRI_DIM = 64
# DemRKG 种子表里的黑名单（四个数据集相同）
BLACKLIST_TYPES = {"drug", "exposure"}
BLACKLIST_RELS = {"indication", "contraindication", "off-label use"}


def feature_names(dataset):
    """返回 x 每一列的名字和所属模态（ehr / mri / bio）。"""
    c = COLS[dataset]
    header = pd.read_csv(T4_DATA / "cohorts" / dataset / c["csv"], nrows=0).columns.tolist()
    header = [h.lstrip("﻿") for h in header]
    names = [header[i] for i in c["ehr"]] + [f"mri_{k}" for k in range(MRI_DIM)] + [header[i] for i in c["bio"]]
    modality = ["ehr"] * len(c["ehr"]) + ["mri"] * MRI_DIM + ["bio"] * len(c["bio"])
    return names, modality


def load_inputs(dataset):
    """读取 Task4 保存的划分后输入：标准化后的 x、标签、病人号、激活实体。"""
    z = np.load(T4_RESULTS / dataset / "inputs.npz")
    out = {}
    for s in SPLITS:
        out[s] = {"x": z[f"x_{s}"].astype(np.float32), "y": z[f"y_{s}"].astype(np.int64),
                  "patient": z[f"patient_{s}"], "record": z[f"record_{s}"],
                  "entities": [[e for e in row.split("|") if e] for row in z[f"entities_{s}"]]}
    names, modality = feature_names(dataset)
    assert out["train"]["x"].shape[1] == len(names), (dataset, out["train"]["x"].shape, len(names))
    return out, names, modality


def seed_table(dataset):
    t = pd.read_csv(T4_DATA / "graph" / "KG_graph" / "DemRKGL" / dataset / f"{dataset}_Seed_DementiaHKG.csv")
    t.columns = ["feature", "node", "category"]
    return t[t.category != "Rule"].reset_index(drop=True)


def auc_mode(dataset):
    return "ovr"


def metrics(labels, probs, mode="ovr"):
    """与仓库 kg_ablation.metrics 完全相同的定义（macro 平均，OvR AUC）。"""
    pred = probs.argmax(axis=1)
    return {"accuracy": accuracy_score(labels, pred),
            "precision": precision_score(labels, pred, average="macro", zero_division=0),
            "recall": recall_score(labels, pred, average="macro", zero_division=0),
            "f1": f1_score(labels, pred, average="macro", zero_division=0),
            "auc": roc_auc_score(labels, probs, multi_class=mode, average="macro")}
