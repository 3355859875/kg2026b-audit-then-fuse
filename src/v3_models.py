"""S5 服务器用的模型定义：与 baselines.py 的网格和构造函数相同，不依赖本机路径。"""
import os

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

SEEDS = (51, 37, 67, 71, 109, 27, 11, 23, 97, 83)
GRIDS = {
    "lr": {"C": [0.01, 0.1, 1.0, 10.0]},
    "rf": {"max_depth": [None, 12], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]},
    "xgb": {"n_estimators": [200, 500], "max_depth": [3, 5], "learning_rate": [0.03, 0.1]},
    "lgbm": {"n_estimators": [200, 500], "num_leaves": [15, 31], "learning_rate": [0.03, 0.1]},
}
THREADS = int(os.environ.get("BASE_THREADS", "8"))


def make(name, params, seed):
    if name == "lr":
        return LogisticRegression(max_iter=5000, **params)
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, n_jobs=THREADS, random_state=seed, **params)
    if name == "xgb":
        return XGBClassifier(subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=THREADS, random_state=seed,
                             eval_metric="mlogloss", **params)
    return LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=THREADS, random_state=seed,
                          verbose=-1, **params)
