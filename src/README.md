# src：KG 大作业实验代码

依赖用 uv 管理（`pyproject.toml` + `uv.lock`，Python 3.13，默认源清华镜像）。都在 `src/` 下执行，首次运行前 `~/.local/bin/uv sync`。

数据不复制：直接读同课程 Task4 目录（`../../20261126-Task4-DemRKG知识引导测试评估/`）里的 `results/main/<D>/inputs.npz`（划分后、标准化后的输入，记录号、病人号、激活实体）、`data/primekg/kg.csv`（原始 PrimeKG）和 DemRKG 种子表；Task4 基线的逐病人预测也从那里读。

## 文件

| 文件 | 作用 |
| --- | --- |
| `common.py` | 路径、10 个种子、各数据集输入列名、读取 Task4 输入、评估指标（与仓库定义相同） |
| `build_vgraph.py` | S1：只用 PrimeKG 路径构建临床变量知识图（字段节点 + 实体节点 + 中介隐节点），输出 `../data/vgraph/<D>/` |
| `train_vkg.py` | S1：变量图 Transformer（每个字段 / 实体 / 中介一个 token，图距离作注意力偏置，可选 k 跳屏蔽、图先验初始化），方案 `path` / `random` / `none` |
| `analyze_s1.py` | 指标汇总、按种子与按病人的配对统计（bootstrap CI、置换检验、Holm）；`--tune` 只看验证集随轮数的变化 |
| `fast_paired.py` | 病人级配对统计的向量化实现（Task4 已与仓库原函数逐项核对） |
| `tune_s1.sh` / `probe_s1.sh` / `probe_nacc.sh` | S1 调参与探针队列（只看验证集） |
| `main_s1.sh` | S1 主结果：选定配置 × 10 种子 |
| `soft_prior.py` | S2a：把 DemRKG 的 0/1 激活规则改写成到阈值的有符号距离（种子表先验），加缺失标记，输出 `../data/prior/<D>/` |
| `train_soft.py` | S2a / S2b：柔性知识嵌入模型（`--act pub/hard/soft/soft_noprior/noent`，`--miss`，`--mri`，`--train-frac`，`--prior` 选知识库，`--ent-emb` 实体文本嵌入） |
| `mri_cache.py` / `mri_cnn.py` | S2a：MRI 裁剪缓存到 32³；小 3D CNN 的 5 折交叉拟合 logit |
| `tune_s2a*.sh` / `main_s2a.sh` / `lowdata_s2a.sh` | S2a 调参、主结果、少量数据队列 |
| `field_dict.py` | S2b：映射字段的量表说明和编码（LLM 输入，不含阈值） |
| `kb_inputs.py` | S2b：本机准备智能体输入（字段说明、PrimeKG 层级邻居、种子规则），导出 PrimeKG 表型 / 疾病名 |
| `kb_agent.py` | S2b（GPU 服务器）：图智能体，向量检索 + LLM 生成方向 / 切点 / 锚点，自一致；`--verify` 核验轮（喂训练集证据） |
| `build_llm_prior.py` | S2b：智能体输出 → 知识先验（`llm_rule` / `llm_full` / `llm_compact`）；`--evidence` 写核验证据；`--guard` 方向约束 |
| `llm_diag.py` | S2b：LLM 零样本直接诊断（`prep` 本机准备、`run` 服务器、`eval` 本机算指标） |
| `s2b_runs.sh` | S2b：LLM 知识库 × 全量 / 10% 数据 × 10 种子 |
| `baselines.py` / `analyze_s3.sh` | S3：表格强基线（LR / RF / XGBoost / LightGBM，按验证集选参，10 种子，全量与 10%）与横向配对统计 |
| `llm_cost.py` | S3（GPU 服务器）：用各模型分词器精确统计 LLM token、读取参数量 |
| `figures.py` | S3：结果图 F1–F4（PDF + PNG，数字全部读结果文件） |
| `appendix.py` | 附件「实验记录报告」：`datacheck` 重算数据概况（类别、缺失率、MRI 单模态探针）→ `../results/data_check/`；`figs` 出 A1–A5；`tables` 从结果文件生成指标汇总、配对统计、知识库逐字段对照的 LaTeX 表；`md` 把作业 README 的过程表转成 LaTeX |
| `aibl_prior.py` | S4：把 ADNI 知识库的 4 个条目迁移成 AIBL 的知识先验和缺失标记 |
| `aibl_diag.py` | S4：AIBL 诊断，仓库原模型 × 知识清洗 / 随机向量 / 标准化 |
| `v2_fusion.py` | S4：冻结主干残差融合与全部配对统计，输出 `../results/v2/` |
| `figures_report.py` / `figures_v2.py` | 报告用结果图 R1–R4 / R5–R6 |
| `ref_kqc_fusion.py` / `ref_kqc_aibl.py` | S4 之前对参考项目 KQC-GraphRAG 的探索性核对 |
| `align_agent.py` / `align_pairs.py` | S5（GPU 服务器）：LLM 找新旧测验的对应；前者单选（已弃用，留作对照），后者逐对判断 + 一对一匹配 |
| `align_xver.py` | S5：准备 LLM 输入、导出去标识特征、汇总与配对统计 |
| `v3_server.sh` / `v3_server.py` / `v3_models.py` | S5 / S6：服务器后台训练队列 |
| `xcohort.py` / `v4_ext.sh` | S6：NACC 训练、直接诊断外部队列 ADNI / AIBL 的特征导出、队列与统计 |
| `v4_tabpfn.py` / `v4_fusion.py` | S6：TabPFN v2 预测与融合最终版（`val` 只比候选，`test` 只算登记的那一个） |
| `v4_export.py` / `v4_orient.py` | S6：MRI 裁剪打包（只含数组）；逐张检查朝向与图像类型 |
| `v4_mri.py` / `v4_stack.py` | S6：3D ResNet 交叉拟合；影像特征接到临床表上的增量检查 |
| `v4_tab.py` / `v4_tabpfn_probe.py` | S6：TabPFN 与树模型的验证集探针 |
| `v5_core.py` | S7：构成感知校准（加权分位数映射、EM 估计构成、后验校正）与迁移场景 |
| `v5_export.py` / `v5_run.py` / `v5_final.py` | S7：导出去标识数组；服务器上的开发与剂量反应作业；冻结后的一次性评估 |
| `v5_dev.py` / `v5_summary.py` / `figures_v5.py` | S7：第一轮本机开发；登记口径的汇总统计；结果图 R9 |
| `v6_graph.py` | S8：LLM 建“测验 → 功能节点”的边和“是否同功能”的图（只读量表说明） |
| `v6_core.py` / `v6_run.py` / `v6_few.py` | S8：功能坐标与各对照；没有等价测验的作业；病人很少的作业 |
| `v6_dev.sh` / `v6_dev.py` / `v6_final.sh` / `v6_stats.py` | S8：开发作业与读数；冻结后的一次性外部评估；登记口径的统计 |
| `v6_tables.py` / `figures_v6.py` | S8：附表；结果图 R10 |
| `figures_v4.py` | 结果图 R7（知识对齐）、R8（影像类型平均图） |
| `figures_v3.py` | 报告图 R7 |
| `svg2pdf.py` | 手写 SVG 方案图 → 纯矢量 PDF（无界面 Chrome） |

## 怎么跑（S1）

```bash
~/.local/bin/uv run python build_vgraph.py NACC ADNI --mediators 32
bash tune_s1.sh NACC 3e-4          # 调参，结果在 ../results/s1_tune/
~/.local/bin/uv run python analyze_s1.py --tag s1_tune/lr3e-4_mh0 --tune --datasets NACC
bash main_s1.sh                    # 主结果，../results/s1_main_A/
~/.local/bin/uv run python analyze_s1.py --tag s1_main_A --epoch 10 --datasets NACC ADNI
```

## 怎么跑（S2）

```bash
~/.local/bin/uv run python soft_prior.py NACC ADNI          # 种子表先验
bash main_s2a.sh; bash lowdata_s2a.sh                       # S2a 主结果、少量数据
~/.local/bin/uv run python kb_inputs.py                     # S2b 智能体输入，传到 <server>:~/kg_s2b/kb/
# GPU 服务器 ~/kg_s2b/：
#   ~/.venv/bin/python kb_agent.py --model Qwen3.5-9B --samples 5
#   （本机 build_llm_prior.py --evidence 后传回证据）~/.venv/bin/python kb_agent.py --model Qwen3.5-9B --verify
#   CUDA_VISIBLE_DEVICES=1 ~/.venv/bin/python llm_diag.py run --model Qwen3.5-9B
# 取回 out/kb_*.json、out/ent_text_*.npz、out/diag_*.npz 到 ../data/kb/ 后：
~/.local/bin/uv run python build_llm_prior.py --model Qwen3.5-9B-verified --guard
~/.local/bin/uv run python build_llm_prior.py --model Qwen3.5-9B-verified-guarded
bash s2b_runs.sh
~/.local/bin/uv run python llm_diag.py eval
```

## 怎么跑（S3 与报告）

```bash
~/.local/bin/uv run python baselines.py NACC ADNI                  # 表格基线（全量），../results/s3_base/
~/.local/bin/uv run python baselines.py NACC ADNI --train-frac 0.1 # 10%，../results/s3_base_low/f0.1/
bash analyze_s3.sh                                                 # 横向配对统计
# 服务器：~/.venv/bin/python llm_cost.py → out/llm_cost.json，取回 ../data/kb/
~/.local/bin/uv run python figures.py                              # F1–F4
~/.local/bin/uv run python appendix.py datacheck figs tables md    # 附件的图表
cd ../report/latex && latexmk -xelatex 报告.tex
cd ../附件 && latexmk -xelatex 实验记录报告.tex
```

服务器只用 `~/.venv`（transformers 5.23、torch 2.11），模型在 `~/models/`（Qwen3.5-9B / 4B / 2B 已有，Qwen3-Embedding-0.6B 从 ModelScope 下）。没装 vLLM，因为它会替换共用环境的 torch。

长任务放 screen：`screen -dmS <名> bash -c 'bash main_s1.sh'`。`train_vkg.py` 跳过已有 `metrics_seed_*.json` 的种子，中断后重跑同一命令即可续上。

## 输出

- `../results/<tag>/<D>/<方案>/`：`history_seed_*.csv`（逐轮 loss 与指标）、`metrics_seed_*.json`（最后一轮及中间轮次的验证 / 测试指标、学到的偏置表）、`pred_{train,val,test}_seed_<种子>_ep<轮>.npz`
- `../results/<tag>/<D>/config.json`：超参与图统计
- `../results/<tag>/_汇总/`：`指标汇总_ep<轮>.csv`、`逐种子指标_ep<轮>.csv`、`配对统计_ep<轮>.csv`
- `../logs/`：建图、调参、主结果日志

## 怎么跑（S4）

```bash
~/.local/bin/uv run python aibl_prior.py
~/.local/bin/uv run python aibl_diag.py kqc kqc_reduce kqc_random demrkg_std nokg_std kqc_std   # 每个变体约 2–3 分钟，可分开并行
~/.local/bin/uv run python train_soft.py AIBL --act soft --lam 1 --prior-lr 0.03 --miss --prior llm_full_Qwen3.5-9B-verified-guarded --tag v2_aibl
~/.local/bin/uv run python train_soft.py AIBL --act noent --miss --tag v2_aibl
~/.local/bin/uv run python baselines.py AIBL --models rf xgb lgbm
for d in NACC ADNI AIBL; do ~/.local/bin/uv run python v2_fusion.py run $d & done; wait
~/.local/bin/uv run python v2_fusion.py summary; ~/.local/bin/uv run python figures_v2.py
```

## 怎么跑（S5）

```bash
~/.local/bin/uv run python align_xver.py prep                    # 写 ../data/kb/align_{o2n,n2o}.json，传到服务器
# 服务器：python align_pairs.py Qwen3.5-9B，取回 out/align1to1_*.json 到 ../data/kb/
~/.local/bin/uv run python align_xver.py export <临时目录>         # 去标识特征，连同 v3_*.py / v3_server.sh 传到服务器，bash v3_server.sh
# 取回 out/*_o2n_*、out/*_n2o_* 到 ../results/v3_align/{o2n,n2o}/
~/.local/bin/uv run python align_xver.py summary val; ~/.local/bin/uv run python align_xver.py summary test
```

## 怎么跑（S6）

```bash
# 独立确认：流程同 S5，换成 confirm
~/.local/bin/uv run python align_xver.py export <临时目录> confirm   # 服务器 bash v3_server.sh 后取回预测
~/.local/bin/uv run python align_xver.py summary confirm
# 外部队列
~/.local/bin/uv run python xcohort.py export <临时目录>              # 服务器 bash v4_ext.sh
~/.local/bin/uv run python xcohort.py summary <预测目录>
# 融合最终版（服务器装 tabpfn，权重 tabpfn-v2-clf.ckpt）：python v4_tabpfn.py NACC ADNI AIBL，取回后
~/.local/bin/uv run python v4_fusion.py val; ~/.local/bin/uv run python v4_fusion.py test
# 影像
~/.local/bin/uv run --with nibabel python v4_export.py <影像目录> NACC ADNI AIBL
~/.local/bin/uv run --with nibabel python v4_orient.py <影像目录>
# 服务器：python v4_mri.py aux --folds 0 1 2 3 4 --aux；python v4_stack.py aux
~/.local/bin/uv run python figures_v4.py <影像目录>
```

## 怎么跑（S7）

```bash
~/.local/bin/uv run python v5_export.py <临时目录>        # 传到服务器 in/
# 服务器，开发（只用 NACC）：python v5_run.py mix <o2n|n2o> <30|3>；python v5_run.py dose <o2n|n2o> <子集号...>
# 服务器，冻结后：python v5_final.py run <ADNI|AIBL|rADNI|rAIBL>；python v5_run.py ext <同上> <子集号...>
~/.local/bin/uv run python v5_summary.py <概率目录>; ~/.local/bin/uv run python figures_v5.py

# S8（输入与 S7 相同，另需 in/graph.json = data/kb/graph_Qwen3.5-9B.json）
# 服务器，开发（只用 NACC）：bash v6_dev.sh few; bash v6_dev.sh node；冻结后：bash v6_final.sh; python v6_stats.py final/out final/sum
~/.local/bin/uv run python v6_tables.py; ~/.local/bin/uv run python figures_v6.py
```
