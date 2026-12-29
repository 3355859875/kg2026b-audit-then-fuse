"""V5：导出去标识的原始值表（只有列值、标签、划分、代别，不含病人号和记录号）给服务器。用法：python v5_export.py <目录>"""
import json, sys
import numpy as np
from common import SPLITS, load_inputs
from v5_core import knowledge, load_nacc
from xcohort import table
o = sys.argv[1]; X, y, _, sp, gen = load_nacc(); np.savez_compressed(f"{o}/NACC.npz", X=X.to_numpy(np.float32), cols=np.array(X.columns, str), y=y, split=sp.astype(str), gen=gen.astype(str))
for d in ("ADNI", "AIBL"):
    X, y, _ = table(d); D, _, _ = load_inputs(d); np.savez_compressed(f"{o}/{d}.npz", X=X.to_numpy(np.float32), cols=np.array(X.columns, str), y=y, split=np.concatenate([[s] * len(D[s]["y"]) for s in SPLITS]).astype(str))
json.dump({k: knowledge(k) for k in ("o2n", "n2o")}, open(f"{o}/know.json", "w"))
