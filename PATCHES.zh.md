# Lim et al. (2024) 最小补丁流水线：补丁说明

<p align="right"><a href="PATCHES.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

## 1. 概况与文件

本目录在作者原文件上打最小补丁，得到两套可运行的流水线：

- **有 bug 版（AUTHOR）**：作者的原特征、作者的 notebook，只加执行补丁 N0 和 N11。
- **无 bug 版（DEBUG）**：提取层加 E1–E11，notebook 加 N0–N11。

另有一条可选的敏感性路径（`LIM_MGPT_EOS=1`）：在 mGPT 的 WT 词界集合中加入 EOS。它没有改变任何比较的分类。

notebook 补丁由 `tools/build_notebooks.py` 生成：每处替换都必须恰好匹配一次，并先核对作者 notebook 的哈希。提取层的补丁就在 `src_debug/` 里；`tests/test_patches.py` 核对它与作者原码的差异文件是否完整。

| 路径 | 内容 |
|---|---|
| `author/author_src/` | 作者原提取代码，未作任何改动：作者仓库 commit `2265d5c` 中的 `src/`。`src_debug/` 和 `author/src/` 沿用第一作者给我们的那份代码中的一个循环变量名（`nmt_attention.py` 中是 `src_oologits`，而不是 `src_oologit`），不影响结果；diff 中可以看到这一处 |
| `author/result-analysis.ipynb` | 在本地运行过的作者 notebook（sha256 `3c7e1fcf…`）。与公开版相比，多了 6 个安装和导入包的单元，运行输出也不同；分析代码相同。输出中本地路径里的用户名已替换为 `USER` |
| `author/src/train_util.py`, `author/data/translog.json`, `author/reference/*.tsv` | 作者原文件，与公开版相同 |
| `author/src/`（其余四个文件） | 作者的提取代码，加上运行所需的改动（E1、E2 中的本地模型）和 E4。本仓库没有任何脚本或结果用到它 |
| `src_debug/` | 作者的提取代码加 E1–E11，以及分析 notebook 和运行它的脚本；`train_util.py` 和 `data_correction.py` 未改 |
| `tools/build_notebooks.py` → `src_debug/result-analysis_debug.ipynb`、`notebooks/result-analysis.buggy.ipynb` | notebook 补丁 |
| `patches/extraction_author_to_debug.diff` | 作者原码到 `src_debug` 的全部提取层改动（E1–E11） |
| `patches/extraction_v10_to_v11_E11.diff` | 只含 E11 的改动 |
| `patches/notebook_{buggy,debug}.diff` | 两个 notebook 相对作者原 notebook 的改动 |
| `src_debug/run_notebook.py` | 按依赖顺序执行 notebook 单元：CV 模式执行单个任务，summary 模式做汇总 |
| `checks/check_extraction.py`、`checks/check_results.py` | 验收：特征和结果与报告所用的对比 |
| `checks/compare_runs.py` | 有 bug 与无 bug 对比、EOS 敏感性、与 `lim_final.py` 交叉核验；`lim_final.py` 是为本项目另写的一套修正后分析的独立实现（不在本仓库中，其运行结果保存在本地） |
| `tests/` | 本地测试（见第 5 节） |
| `mogon/` | Slurm 作业与运行手册（`mogon/RUNBOOK.zh.md`） |

## 2. 提取层补丁 E1–E11

| 补丁 | 登记表措施 | 改动 |
|---|---|---|
| E1 | 19 提取兼容 | `.logit` → `.logits` |
| E2 | 19 提取兼容 | 从本地路径加载模型，补上语言码映射。收到 `--max` 时报错退出：该参数被接受但从未实现，去掉它不改变输出 |
| E3 | 10 会话筛选 | 排除条件的 `and` → `or`（必须 study 和 session 都匹配才排除） |
| E4 | 13 零句段索引 | 过滤 `STseg=0` 或 `TTseg=0` 的行 |
| E5 | 9 因果 surprisal | `prefix_lm`：mGPT 的输入前加 BOS，mask 相应加长一位，使第 i 个位置的 logits 预测第 i 个 token（作者用每个 token 自身位置的 logits 打分）；`xmi` 随之改变 |
| E6 | 12 交叉注意力 padding | 传入目标 query mask，只保留正文 query |
| E7 | 14 源侧 context | 去掉语言标记位置 |
| E8 | 11 目标侧位置 | `read_ids = tgt_ids + 1`，正文 key 取 `2…last+1`；y2cont 的上文为空时保留 NaN |
| E9 | 8 目标句标签 | `data_util.py` 约第 409 行：`get_sentence_label_value(tgt_sent_id, label, source=False)`，目标句标签改从 TTseg 行读取。对这里使用的三个粒度不起作用 |
| E10 | 7 WT 解码 | 见下 |
| E11 | — | zh/ja 目标文本不加人工词界标记，见下 |

**E10：whitespace-trailing（WT）词 surprisal。** 定义为：

WT = raw − cost(词前边界) + cost(词后边界)

其中边界的代价是在该位置上落到“词界集合”的负对数概率。

理由（Oh & Schuler, 2024：Oh, B.-D., & Schuler, W. (2024). Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound for Calculating Word Probabilities. *Proceedings of EMNLP 2024*, 3464–3472）。NLLB 和 mGPT 与大多数子词分词器一样，把空格并入下一个词的开头（`▁`、`Ġ`）。如果像作者的代码那样，把一个词的概率算成其子词概率的乘积：

- “这个词到此结束”（后面接空格）的概率从来没有算过，所有词的概率加起来可以超过 1（论文定理 1）。例如 P(␣mat ron) ≤ P(␣mat) 恒成立，尽管在 *I was a … in France* 里 *matron* 比 *mat* 更合适。
- 词在哪里结束的难度被算到下一个词上：在 *I was a mat in* 里，*mat* 的别扭（模型预期后面接 *ron*）落在了 *in* 上。
- 读者能看到下一个词从哪里开始（自定步速阅读里直接看到，眼动阅读里通过副中央凹看到），而子词求和让模型仍在猜这个词是否还没结束。TrtS、TrtT 都是眼动指标。

WT 解码（论文公式 5；Pimentel & Meister, 2024, *How to Compute the Probability of a Word* 提出了同样的方法）把每个词词首空格的概率移给前一个词。这样词概率的总和为 1（论文附录 A），模型本身不变。本地用 NLLB-600M 核对，得到与论文图 1 相同的排序反转：*mat* 与 *matron* 按子词求和是 14.49 与 14.83 bits，WT 后是 20.49 与 14.96 bits。WT 改的是词 surprisal 的定义，不是修作者代码里的错误。采用它是因为它才是正确的词概率，不是因为拟合更好：Oh & Schuler 发现 WT 对自然阅读时间的拟合更差，Pimentel & Meister 则报告小幅改善。

具体改动：

- `WTScorer` 从项目的 `nmt_attention_wt.py` 移植过来。`WTDataset` 改写 `get_rel_ids`，在子词下标之外同时返回词边界。
- NLLB 的词界集合是 `▁` 开头的子词加 EOS。
- mGPT 的词界集合是 `Ġ` 开头的子词。mGPT 的输入改为带空格：第一个词之后的每个词都写成 `" " + word`。
- `prefix_lm`（E5）在 BOS 后保留全部 id，所以 `logits[L]` 给出最后一个 token 之后的预测。
- 含多个词的单位（片段级）只保留最外侧两个边界的代价，内部边界相互抵消。句首第一个词保留其词前边界的代价（不除以它）。
- 主列 `xent`、`src_surp`、`tgt_surp`、`xmi` 改为 WT 值，归一化方式不变。
- 新增 7 列：
  - `xent_raw`、`xmi_raw`、`src_surp_raw`、`tgt_surp_raw`：原子词求和值，供回归检验；
  - `xmi_eos`、`src_surp_eos`、`tgt_surp_eos`：mGPT 词界集合加入 EOS 的版本，供敏感性路径使用。
- 输出从 32 列变为 39 列。

**E11：zh/ja 目标文本不加人工词界标记**（`tests/test_e11.py`）

- 作者原码 `data_util.py` 的 `tokenize_sequence` 对每个 CRITT 词单独调用 NLLB 分词器，每个词前都会加 `▁`。中文、日文书写时不加空格，所以这是人工的词界。
- E11 对 zh/ja 仍然逐词编码，作者的词对齐（`get_rel_ids`）不变；但第一个词之后的词用关闭 Metaspace 前缀的分词器编码（`nospace_encoder`），只有句首词保留 `▁`，与整句输入一致。
- mGPT（E10 的带空格输入）：zh/ja 不加空格。
- WT：zh/ja 文本里没有词界标记，可移位的边界不存在（Oh & Schuler, 2024 也指出，这个问题未必适用于书写不用空格的语言），所以 zh/ja 的 WT 等于原始子词求和（`WTScorer.score(..., spaced=False)`）。这样也就不涉及 EOS：zh/ja 的 `*_eos` 列等于原始和。
- 本地验证（`tests/test_e11.py`，transformers 4.57 与 5.9 都通过）：Translog 中 2983 个 zh 句、2868 个 ja 句，第一个词之后不再有词首 `▁`，没有词分不到子词；NLLB 子词数 zh 117,529 → 85,524，ja 112,369 → 85,999；da、de 的编码不变。
- 仍然保留的差异：子词边界被迫落在 CRITT 词边界上（例如 ja 的 `こと|に` 不会合成 `ことに`）。与整句自然编码完全相同的句子，zh 约 36%，ja 约 4%。CRITT 词内的真实空格（例如 `マイル x`）保留其 `▁`。
- E11 改变了 `tgt_token_ids`，而它是 paired 样本与发表的 TSV 匹配用的十个身份列之一。因此 `src_debug/make_paired_reference.py` 对目标语言为 zh/ja 的行按其余九列匹配。

## 3. notebook 补丁 N0–N11

两个 notebook 都由 `tools/build_notebooks.py` 从作者原 notebook 生成：

- buggy 版 26 处补丁，sha256 `e6d8e5d9…`；
- debug 版 83 处补丁，sha256 `8d47d99e…`。

两版都在末尾追加 cell 54（N7；buggy 版里只是注释）和 cell 55（N0 导出 `comparisons.tsv`，并断言行数：buggy 版 530 行，debug 版每个范围 106 行，共 742 行）。

| 补丁 | 版本 | 登记表措施 | 位置（cell） | 改动 |
|---|---|---|---|---|
| N0 | 两版 | 19 运行核验 | 0, 7, 10, 14, 15, 16, 17, 21, 33, 41–44；新增 55 | 见下 |
| N11 | 两版 | 17 词性匹配 | 49 | 见下 |
| N1 | debug | 2 缺失值与匹配参照 | 0, 16–18, 41–44 | 见下 |
| N2 | debug | 1 源句分组 | 0, 11, 12 | 源句 ID 改为“源语言 + 完整源句 token 序列”（`canonical_src_seq_id`） |
| N3 | debug | 1 十折覆盖 | 11, 12, 40 | 对排序后的规范 ID 做置换，floor 分折改为 `np.array_split`。语向按合并口径筛选，见下 |
| N4 | debug | 4 收敛与推断资格 | 10 | `lim_fit_mixed`：L-BFGS 拟合收敛、估计值和似然都有限时直接采用。否则依次试 BFGS、Powell；这样得到的拟合还须信息矩阵正定、没有 Hessian 警告、似然不低于 L-BFGS，才被接受。没有可接受的拟合时，用到它的比较都不具备推断资格 |
| N5 | debug | 3 混合模型留出打分 | 15 | 均值改为固定效应加训练得到的 BLUP；未见过的语向或译者，把对应随机截距的方差加进逐行方差 |
| N6 | debug | 5 源句级检验 | 15, 28, 29, 41, 45 | 行级置换检验改为源句组符号检验（19,999 次，seed 44，加一校正） |
| N7 | debug | 6 多重比较 | 新增 54 | 见下 |
| N8 | debug | 15 图 2–4 区间 | 24, 26, 46 | 行级 bootstrap 改为源句组 bootstrap（`errorbar=None` 加 `lim_intervals`） |
| N9 | debug | 18 图 5 误差线 | 33 | 见下 |
| N10 | debug | 16 图 6b 分配 | 49–52 | 分组键加入 `tgt_segid`；先算分母，再筛选词性 |
| E10 路径 | debug | 7（敏感性） | 0 | `LIM_MGPT_EOS=1` 时，`src_surp`、`tgt_surp`、`xmi` 改用 `_eos` 列 |

**N0** 在两版中做的改动：

- 不读作者的 pkl，重新运行交叉验证。
- 每个任务的结果单独保存，任务定义为 结果集 × case × fold，共 240 个。
- summary 读回并合并这些结果。
- 记录收敛状态。
- 补上未定义的 `sem_coef` 和缺失的 `Patch` import，以便执行。

**N11** 两版都打。作者读取的外部 XML（`TPR-DB/multiLing-src`）不可得，两版都改为从 CRITT ST 表读 UPoS。buggy 版保留作者原来的做法：丢弃没有词性的行。debug 版改为在 N10 中处理这些行。

**N1** 的改动：

- 删除 `y_ent` 的 `fillna(0)`。debug 特征（`attention-norm_debug/`）segment-token 粒度中 `y_ent` 缺失的 2,984 行里，有 2,983 行的目标单位是句首第一个词且只有一个子词（token-segment 粒度 2,217 行全部如此）；剩下 1 行是句中的一个 ja 词。对这些句首词，query 只能注意到一个 key，它的熵和用来归一化的均匀熵都是 0，比值 0/0 没有定义。作者的注释（“first token entropy always 0”）说的是归一化之前的熵。若填 0，这些行会得到“注意力完全集中”这个极端值，而其他行没有一个是 0，且只出现在句首。所以保留缺失，含 `y_ent` 的模型只用它有定义的行（见下一条）。
- 参照模型（control 和 surp-control）改为在特征模型的有限值行上重新拟合，并在同一批测试行上打分。否则特征模型和它的参照会在不同的训练行上拟合，留出增益里就混进了两个样本的差异。
- 组合模型对 control 的增益不再借用 `all_results` 里的 control 拟合，而是用同一批行上的 `test_llh_delta_base`。
- 每个增益携带的收敛标志，来自它背后的那几次拟合。

**N3：哪些语向做单独的 OLS 分析**（cell 40、41、54、55）。这个筛选不删除任何数据：所有语向的行都留在 all 范围的混合模型里。

- 作者的规则：任何一折的测试行 ≤100 或训练行 ≤500，就跳过该语向。在作者原来的分折下，en-da、en-de、en-hi、en-zh 通过，与论文一致。
- 作者的分折本身有错：每折取 ⌊n/10⌋ 个源句，余下的源句不进入任何测试折（作者 281 个句子编号中的 1 个；修正后 269 个源句组中的 9 个）。N3 的这一部分在 cell 11 和 12。`np.array_split` 让每个源句恰好进入一个测试折。
- 逐折规则本身不是代码错误，但在修正后的分折下（269 个源句分成十折；paired 样本的行来自其中 236 个），它的结果取决于分折的随机抽样，而不是该语向有多少数据：en-de 有一折只有 82 个测试行，paired 样本下 en-da 有一折只有 10 个，两者都会被去掉。
- debug 版仍然运行并打印作者的规则，但实际采用合并口径：十折测试行合计 > 10 × 100，且每折训练行 > 500。这让筛选与合并十折的检验（N6）一致。这是改了规则：单独分析的语向是 6 个，不是论文的 4 个，所以分语向结果只有这 4 个能与论文比较。
- 达到 count_thresh 的 6 个候选语向在 paired 和 full 下全部通过：da-en、en-da、en-de、en-es、en-hi、en-zh。比较数因此为 742（7 个范围 × 106）。
- da-en 在 fold 2 和 6 没有测试行。`linear_regression` 遇到空测试集时不调用 `predict`，这一折不贡献得分。

**N7** 对全部计划比较（742 项）做 BH 和 Holm 校正：

- 不具推断资格的比较，p 设为 1。
- 只有“具资格且均值 > 0”的比较，`.pvalue` 才取 q 值，其余设为 1。

**N9**：图 5 的误差线改为折间标准差，并按 `mean_coef` 的特征顺序对齐。作者的 `ci_coef` 按字母顺序排列：它按 std(ft_idx) 排序，而 std(ft_idx) 恒为 0。

## 4. 未打补丁、在报告中写明的项

- zh/ja 的 NLLB 逐词编码带人工 `▁`：目标侧已由 E11 修正。zh-pt（MS13；有数据行的会话 21 个，占 1.3–1.8% 的行）的 zh 源句没有修正，NLLB 和 mGPT 都是如此。敏感性分析对这些源句做了同样的修正。分语向的比较没有重新拟合，增益和 p 值都不变；其中两项（da-en，每个样本一项）只因 BH 的 q 值移动而改变了分类。合并比较的增益变化都不超过原 95% 区间半宽的 0.155 倍。合并分析的单特征中，只有单语 surprisal 对源词阅读改变：在 paired 中不再通过（q .0486 → .0593），在 full 中仍通过。见 `reports/lim_debug_patched_results_20261211/` 报告中的敏感性分析一节。
- 交叉注意力用“预测该词时”的 query，自注意力用“读入该词后”的 query。这是定义选择。
- 句子级拟合不在任务选择内，也没有用于任何图表。
- `standardize` 实际传入 `False`（登记表 D3），不构成问题。
- buggy 版使用作者发表的特征 TSV。作者的原提取代码会停在 `.logit` 错误上，`lim_final` 的 AUTHOR 也是这样处理的。`author/src/` 让代码能运行，但其中也含 E4，没有任何结果用到它。
- 作者 notebook 的三个单元在两版中都会报错：cell 34（特征的相关和 VIF，附图；当前的 SciPy 没有 `scipy.corrcoef`）、cell 36（每个语向的行数；pandas 拒绝会产生重复列 `count` 的合并）和 cell 46（每个语向的增益，附图；刻度标签数量不符）。`src_debug/run_notebook.py` 在比较表（cell 55）之后才运行它们，把错误记在 `logs/summary_status.json` 中，仍然写出 `SUMMARY_DONE`。Mogon 上的验收核对的是比较表，不是这些单元。报告的图和表由单独的脚本从比较表画出。
- AUTHOR 分语向的置换检验 p 值在不同进程之间不能精确复现。buggy 版保留作者的代码：`lang_pairs` 是 Python 的 `set`，分语向的置换检验（1,000 次重抽样）都从同一个种子为 44 的随机数发生器取数。字符串集合的遍历顺序取决于 `PYTHONHASHSEED`，而 Python 每个进程都随机设定它，所以同一语向在不同运行中拿到不同的随机数，p 值在蒙特卡洛误差内变动。处在阈值附近的比较可能因此改变分类。合并检验在这些循环之前运行，不受影响；DEBUG 的源句组检验每项比较单独设种子，也不受影响。AUTHOR 按作者的写法保留。

## 5. 运行环境与本地验证

**环境：**

- notebook 需要 pandas 2.x：它依赖 Series 的位置访问 `x[0]`，以及 `astype(str)` 把 NaN 变成 `'nan'`。`src_debug/run_notebook.py` 遇到 pandas ≥ 3 会拒绝运行。
- 在 Mogon 上，`mogon/setup_env.sh` 只把 pandas 2.3.3 装进 `python-deps/`。numpy、scipy、statsmodels、scikit-learn、wordfreq 是运行 `lim_final` 的环境中已有的版本。
- 每个 run 的 `run_manifest.json` 记录输入哈希和包版本。同一 run 的 240 个任务必须一致，否则报错。

**Mogon 上的验收：** `mogon/submit.sh` 用真实模型提取特征并运行完整的交叉验证，再与报告所用的运行核对特征和结果。通过的标志是 `runs/ACCEPTED`。

**本地已通过的验证**（`test_notebook_prep.py` 和 `test_notebook_scoring.py` 与 `lim_final` 的一次运行对比，因此仅靠本仓库无法运行）：

| 测试 | 内容 | 结果 |
|---|---|---|
| `tests/test_extraction.py` | WT 等于其定义并且可伸缩相消（偏移 0/1，有无 EOS）；拒绝破损的词界；`prefix_lm` 对齐；TTseg 标签读取 | 4/4 通过；标签测试在没有 E9 的代码上按预期失败 |
| `tests/test_notebook_prep.py` | debug notebook 在 `lim_final` 输入特征上的分折、paired/full 样本量和源句组数；另跑一次不带 reference 的 full 样本（与 Mogon 的 full 配置相同） | 与 `lim_final` 的 `final_folds.tsv` 和 `sample_counts.tsv` 完全一致；不带 reference 时样本量相同，在插入空行的特征副本上也相同 |
| `tests/test_notebook_scoring.py` | debug notebook 的 `cross_validate` 在 `lim_final` 输入上的逐行留出得分（tgt_segment_TrtT，fold 1） | 与 `lim_final` 的最大差 5e-12 |
| `tests/test_row_identity.py` | `test_index` 就是 grain TSV 的行号；`checks/compare_runs.py` 重算的规范源句 ID 与 notebook 的一致（两版、四个 side/level）；debug notebook 的 paired 样本包含其 reference 的每一行（词层面） | 0 处不一致；88,156 和 88,079 行 |
| `tests/test_compare_smoke.py` | 用少量 CV 任务的结果运行 `compare_runs.Run`：行身份、语向、收敛标志、源句组检验 | 通过 |
