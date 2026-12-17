# Lim et al. (2024) 最小补丁流水线：补丁说明

<p align="right"><a href="PATCHES.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

## 0. 版本

**2026-12-17：合并为一条流水线。** 此前 debug 特征分两步得到：先用 E1–E10 提取全部会话（V10），再用 E11 重新提取目标语言为 zh/ja 的会话，拼回 V10（V11）。现在 `src_debug/` 一次完成。中间版本 `src_v08/`、`build_src_debug.py` 和 `splice_extraction.py` 已删除；报告所用的原代码在提交 `b57229c` 中。

- E11 只作用于目标侧，与 V11 一致。两步版的代码如果直接用于全部会话，还会作用于 zh **源句**（zh-pt，MS13 研究：34 个会话，占 1.3–1.8% 的行），得到的特征就与报告所用的不同。因此 zh 源句仍带人工的 `▁`（见第 4 节）。
- `result-analysis_debug.ipynb` 与报告所用的 notebook 逐字节相同（sha256 `8d47d99e…`），只是换了名字。
- `make_paired_reference.py` 不再需要 V10，写出的清单与报告所用的逐字节相同。
- 合并后的核对见第 5 节。

**2026-12-09：E11 与合并口径的 N3**，相对 `lim_debug_patched_20261207`：

**E11：zh/ja 不加人工词界标记**（2026-12-09 运行时的差异见 `patches/extraction_v10_to_v11_E11.diff`）

- 作者原码 `data_util.py` 的 `tokenize_sequence` 对每个 CRITT 词单独调用 NLLB 分词器，每个词前都会加 `▁`。中文、日文书写时不加空格，所以这是人工的词界。
- E11 对 zh/ja 仍然逐词编码，作者的词对齐（`get_rel_ids`）不变；但第一个词之后的词用关闭 Metaspace 前缀的分词器编码（`nospace_encoder`），只有句首词保留 `▁`，与整句输入一致。
- mGPT（E10 的带空格输入）：zh/ja 不加空格。
- WT：zh/ja 文本里没有词界标记，可移位的边界不存在，所以 zh/ja 的 WT 等于原始子词求和（`WTScorer.score(..., spaced=False)`）。这样也就不涉及 EOS：zh/ja 的 `*_eos` 列等于原始和。
- 本地验证（`tests/test_e11.py`，transformers 4.57 与 5.9 都通过）：Translog 中 2983 个 zh 句、2868 个 ja 句，第一个词之后不再有词首 `▁`，没有词分不到子词；NLLB 子词数 zh 117,529 → 85,524，ja 112,369 → 85,999；da、de 的编码不变。
- 仍然保留的差异：子词边界被迫落在 CRITT 词边界上（例如 ja 的 `こと|に` 不会合成 `ことに`）。与整句自然编码完全相同的句子，zh 约 36%，ja 约 4%。CRITT 词内的真实空格（例如 `マイル x`）保留其 `▁`。

- paired 样本（2026-12-10 修正）：`tgt_token_ids` 是 paired 匹配用的身份列之一，E11 改了它，因此 V11 不能直接与发表的 TSV 匹配。`make_paired_reference.py` 对 zh/ja 行按其余九列匹配，写成 V11 身份的清单。修正前的 DEBUG/paired（636 项）作废。

**N3：合并口径的语向筛选**（`build_notebooks.py`，cell 40、41、54、55）

- 原做法（12-07 版）：语向固定为论文的四个。
- 新做法：作者的逐折规则（每折测试行 > 100、训练行 > 500）照常运行并打印；实际采用合并口径：同样的行过滤下，十折测试行合计 > 10 × 100，且每折训练行 > 500。理由是源句组检验本来就合并十折。
- 在 V10 上（paired 与 full 相同），count_thresh 的 6 个候选语向全部通过：da-en、en-da、en-de、en-es、en-hi、en-zh。作者的四个语向只是其原分折下的结果。比较数从 530 变为 742（7 个范围 × 106），BH 和 Holm 在 742 项上做。
- da-en 有两折没有测试行（fold 2、6）。`linear_regression` 遇到空测试集时不再调用 `predict`，这一折不贡献得分（cell 41）。
- buggy notebook 不变（哈希仍为 `e6d8e5d9…`）。

## 1. 概况与文件

本目录在作者原文件上打最小补丁，得到两套可运行的流水线：

- **有 bug 版（AUTHOR）**：作者的原特征、作者的 notebook，只加执行补丁 N0 和 N11。
- **无 bug 版（DEBUG）**：提取层加 E1–E11，notebook 加 N0–N11。

此外还有两条辅助路径，只在 12-07 版运行，本版不重跑：

- **mGPT EOS 敏感性路径（DEBUG-EOS）**：mGPT 的 WT 词界集合加入 EOS，其余与 DEBUG 相同。
- **交叉核验（XCHECK-V09）**：debug notebook 在 V09 特征上运行，与独立实现 `lim_final.py` 的 DEBUG 结果对比。

notebook 补丁由 `build_notebooks.py` 生成：每处替换都必须恰好匹配一次，并先核对作者 notebook 的哈希。提取层的补丁就在 `src_debug/` 里；`tests/test_patches.py` 核对它与作者原码的差异文件是否完整。

| 路径 | 内容 |
|---|---|
| `author/author_src/` | 作者原提取代码，从 `lim_author_snapshot_mogon_20261118.tar.gz` 解出。与公开版相同，只有 `nmt_attention.py` 中一个变量的名字不同（`src_oologit` → `src_oologits`），不影响结果 |
| `author/result-analysis.ipynb` | 在本地运行过的作者 notebook（sha256 `c0282350…`）。与公开版相比，多了 6 个安装和导入包的单元，运行输出也不同；分析代码相同 |
| `author/train_util.py`, `author/data/translog.json`, `author/reference/*.tsv` | 作者原文件，与公开版相同 |
| `src_debug/` | 作者的提取代码加 E1–E11；`train_util.py` 和 `data_correction.py` 未改 |
| `build_notebooks.py` → `result-analysis_debug.ipynb`、`notebooks/result-analysis.buggy.ipynb` | notebook 补丁 |
| `patches/extraction_author_to_debug.diff` | 作者原码到 `src_debug` 的全部提取层改动（E1–E11） |
| `patches/extraction_v10_to_v11_E11.diff` | 2026-12-09 运行时的 E11 |
| `patches/notebook_{buggy,debug}.diff` | 两个 notebook 相对作者原 notebook 的改动 |
| `run_notebook.py` | 按依赖顺序执行 notebook 单元：CV 模式执行单个任务，summary 模式做汇总 |
| `check_extraction.py`、`check_results.py` | 验收：特征和结果与报告所用的对比 |
| `compare_runs.py` | 有 bug 与无 bug 对比、EOS 敏感性、与 `lim_final` 交叉核验 |
| `tests/` | 本地测试（见第 5 节） |
| `mogon/` | Slurm 作业与运行手册（`mogon/RUNBOOK.zh.md`） |

## 2. 提取层补丁 E1–E10（E11 见第 0 节）

E1–E8 在更早的 V08 代码（`final_debug_20261203_SsnDzG0J/code/final_source/`）中已有。带 ★ 的部分是 V08 之后加的。

| 补丁 | 登记表措施 | 改动 |
|---|---|---|
| E1 | 19 提取兼容 | `.logit` → `.logits` |
| E2 | 19 提取兼容 | 从本地路径加载模型，补上语言码映射。★ 收到 `--max` 时报错退出：该参数被接受但从未实现，去掉它不改变输出 |
| E3 | 10 会话筛选 | 排除条件的 `and` → `or`（必须 study 和 session 都匹配才排除） |
| E4 | 13 零句段索引 | 过滤 `STseg=0` 或 `TTseg=0` 的行 |
| E5 | 9 因果 surprisal | `prefix_lm`：BOS 加右移一位的输入，mask 同步右移，`xmi` 随之重算 |
| E6 | 12 交叉注意力 padding | 传入目标 query mask，只保留正文 query |
| E7 | 14 源侧 context | 去掉语言标记位置 |
| E8 | 11 目标侧位置 | `read_ids = tgt_ids + 1`，正文 key 取 `2…last+1`；y2cont 的上文为空时保留 NaN |
| ★ E9 | 8 目标句标签 | `data_util.py` 约第 409 行：`get_sentence_label_value(tgt_sent_id, label, source=False)`，目标句标签改从 TTseg 行读取 |
| ★ E10 | 7 WT 解码 | 见下 |

**E10：whitespace-trailing（WT）词 surprisal。** 定义为：

WT = raw − cost(词前边界) + cost(词后边界)

其中边界的代价是在该位置上落到“词界集合”的负对数概率。具体改动：

- `WTScorer` 从项目的 `nmt_attention_wt.py` 移植过来。`WTDataset` 改写 `get_rel_ids`，在子词下标之外同时返回词边界。
- NLLB 的词界集合是 `▁` 开头的子词加 EOS。
- mGPT 的词界集合是 `Ġ` 开头的子词。mGPT 的输入改为带空格：第一个词之后的每个词都写成 `" " + word`。
- `prefix_lm` 改为 BOS 加全部 id，使 `logits[L]` 能给出最后一个 token 之后的预测。
- 主列 `xent`、`src_surp`、`tgt_surp`、`xmi` 改为 WT 值，归一化方式不变。
- 新增 7 列：
  - `xent_raw`、`xmi_raw`、`src_surp_raw`、`tgt_surp_raw`：原子词求和值，供回归检验；
  - `xmi_eos`、`src_surp_eos`、`tgt_surp_eos`：mGPT 词界集合加入 EOS 的版本，供敏感性路径使用。
- 输出从 32 列变为 39 列。

**12-07 版的回归闸门**（该版的 `check_extraction.py`，V10 对 V09；本版 V11 对 V10 的闸门见运行手册第 2 节）：

- 必须一致：行身份与顺序、5 个行为标签、`src_posq`/`tgt_posq`、11 个注意力列（rtol 1e-5）、`xent_raw` 与 V09 的 `xent`。
- 只报告、不卡关：WT 列与 raw 列的差和相关、mGPT 在带空格输入上的 raw 值与 V09 的相关、NaN 数。
- E9 在 token-segment、segment-token、sentence-sentence 三个粒度上不起作用，所以闸门要求标签不变。

## 3. notebook 补丁 N0–N11

两个 notebook 都由 `build_notebooks.py` 从作者原 notebook 生成：

- buggy 版 26 处补丁，sha256 `e6d8e5d9…`；
- debug 版 83 处补丁，sha256 `8d47d99e…`（12-07 版为 82 处，`cc36daac…`）。

两版都在末尾追加 cell 54（N7；buggy 版里只是注释）和 cell 55（N0 导出 `comparisons.tsv`，并断言行数：buggy 版 530 行，debug 版每个范围 106 行，共 742 行）。

| 补丁 | 版本 | 登记表措施 | 位置（cell） | 改动 |
|---|---|---|---|---|
| N0 | 两版 | 19 运行核验 | 0, 7, 10, 14, 15, 16, 17, 21, 33, 41–44；新增 55 | 见下 |
| N11 | 两版 | 17 词性匹配 | 49 | 见下 |
| N1 | debug | 2 缺失值与匹配参照 | 0, 16–18, 41–44 | 见下 |
| N2 | debug | 1 源句分组 | 0, 11, 12 | 源句 ID 改为“源语言 + 完整源句 token 序列”（`canonical_src_seq_id`） |
| N3 | debug | 1 十折覆盖 | 11, 12, 40 | 对排序后的规范 ID 做置换，floor 分折改为 `np.array_split`。语向按合并口径筛选，见第 0 节 |
| N4 | debug | 4 收敛与推断资格 | 10 | `lim_fit_mixed`：L-BFGS 失败或未收敛时依次试 BFGS、Powell；只有收敛、有限、信息矩阵正定的拟合才算可用 |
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

- 删除 `y_ent` 的 `fillna(0)`。
- 参照模型（control 和 surp-control）改为在特征模型的有限值行上重新拟合，并在同一批测试行上打分。
- 组合模型对 control 的增益不再借用 `all_results` 里的 control 拟合，而是用同一批行上的 `test_llh_delta_base`。
- 每个增益携带的收敛标志，来自它背后的那几次拟合。

**N3 的语向范围（12-07 版的做法；2026-12-09 版已改为合并口径，见第 0 节）。** 作者在 cell 40 的筛选决定哪些语向做单独的 OLS 分析：只要某一折的测试行 ≤100（或训练行 ≤500），该语向的单独分析就整个跳过。

- 这个筛选只决定是否做某个语向的单独分析，不删除任何数据行。被跳过语向的行仍在 all 范围的混合模型里。
- 在作者原来的分折下（`src_seq_id` 分组，floor 分折，有 bug），四个语向 en-da、en-de、en-hi、en-zh 全部通过，与论文一致。buggy 版冒烟测试复现了这一点。
- 改成完整十折（规范源句 ID，281 句用 `array_split` 分成十折）后，结果变了：
  - en-de 的源句较少，有一折只分到 82 个测试行，在 paired 和 full 下都被跳过；
  - paired 样本下，en-da 有一折只有 10 个测试行，也被跳过。
- 如果照筛选执行，比较数会从 530 降到 318，无法与有 bug 版和 `lim_final` 对照。
- 处理方式：
  - debug 版仍然运行筛选，并打印通过的语向（`language pairs passing the filter on these folds`）；
  - 语向范围固定为作者分折下选出的四个，与论文和 `lim_final` 相同；
  - 测试行少的折照常参与交叉验证；
  - buggy 版不改。
- 代价：这几折的留出估计噪声较大。显著性检验按源句组合并十折，所以单折测试行少的影响有限。报告中应写明。

**N7** 对全部计划比较（本版 742 项，12-07 版 530 项）做 BH 和 Holm 校正：

- 不具推断资格的比较，p 设为 1。
- 只有“具资格且均值 > 0”的比较，`.pvalue` 才取 q 值，其余设为 1。

**N9**：图 5 的误差线改为折间标准差，并按 `mean_coef` 的特征顺序对齐。作者的 `ci_coef` 按字母顺序排列：它按 std(ft_idx) 排序，而 std(ft_idx) 恒为 0。

## 4. 未打补丁、在报告中写明的项

- zh/ja 的 NLLB 逐词编码带人工 `▁`：目标侧已由 E11 修正（见第 0 节）。zh-pt（MS13）的 zh 源句没有修正，NLLB 和 mGPT 都是如此。
- 交叉注意力用“预测该词时”的 query，自注意力用“读入该词后”的 query。这是定义选择。
- 句子级拟合不在任务选择内，也没有用于任何图表。
- `standardize` 实际传入 `False`（登记表 D3），不构成问题。
- buggy 版使用作者发表的特征 TSV。作者的提取代码因为 `.logit` 错误根本无法运行，`lim_final` 的 AUTHOR 也是这样处理的。

## 5. 运行环境与本地验证

**环境：**

- notebook 需要 pandas 2.x：它依赖 Series 的位置访问 `x[0]`，以及 `astype(str)` 把 NaN 变成 `'nan'`。`run_notebook.py` 遇到 pandas ≥ 3 会拒绝运行。
- 在 Mogon 上，`mogon/setup_env.sh` 只把 pandas 2.3.3 装进 `python-deps/`。numpy、scipy、statsmodels、scikit-learn、wordfreq 沿用 `lim_final` 的版本。
- 每个 run 的 `run_manifest.json` 记录输入哈希和包版本。同一 run 的 240 个任务必须一致，否则报错。

**合并后流水线的本地核对（2026-12-17）：**

- 句子级，全部会话，真实分词器：数据集交给模型的全部输入与两步流程相同（5,466 行），行身份、位置分位和标签与 V11 相同。另外两个粒度的同样比较中途停止，没有完成。
- 用新文件名和新的 paired 清单，在已完成的任务结果上重新运行 notebook 汇总，两个样本的 742 项比较都相同（最大差 1e-16）。
- 本地没有核对：用真实模型提取特征，以及完整的交叉验证。`mogon/submit.sh` 会运行这两步，并与报告所用的运行核对；通过的标志是 `runs/ACCEPTED`。

**本地已通过的验证：**

| 测试 | 内容 | 结果 |
|---|---|---|
| `tests/test_extraction.py` | WT 等于其定义并且可伸缩相消（偏移 0/1，有无 EOS）；拒绝破损的词界；`prefix_lm` 对齐；TTseg 标签读取 | 4/4 通过；标签测试在 V08 代码上按预期失败 |
| `tests/test_notebook_prep.py` | debug notebook 在 V09 上的分折、paired/full 样本量和源句组数；另跑一次不带 reference 的 full 样本（与 Mogon 的 full 配置相同） | 与 `lim_final` 的 `final_folds.tsv` 和 `sample_counts.tsv` 完全一致；不带 reference 时样本量相同，插入空行的 V09 副本上也相同 |
| `tests/test_notebook_scoring.py` | debug notebook 的 `cross_validate` 在 `lim_final` 输入上的逐行留出得分（tgt_segment_TrtT，fold 1） | 与 `lim_final` 的最大差 5e-12 |
| `tests/test_row_identity.py` | `test_index` 就是 grain TSV 的行号；`compare_runs.py` 重算的规范源句 ID 与 notebook 的一致（两版、四个 side/level） | 0 处不一致 |
| CV 冒烟测试（`run_notebook.py`） | buggy 版（作者特征）与 debug 版（V09，paired）各跑 4 个任务：all、surp、lpair、lpair_surp，均为 src_token_TrtS 的 fold 0 | 全部正常退出；debug 版有 4 个语向 |
| `tests/test_compare_smoke.py` | 用上面冒烟任务的结果运行 `compare_runs.Run`：5 个范围、每个 19 项比较，行身份、语向、收敛标志、源句组检验 | 通过 |

**2026-12-08 修正：** Mogon 第一轮中，DEBUG/full 和 DEBUG-EOS/full 的 480 个任务都在 cell 7 报错 `Length of values (105520) does not match length of index (105517)`。原因是 `lim_in_reference` 在没有 reference 时按"文件物理行数 − 1"计行，而 V10 的 TSV 含有空行（提取对没有输出行的 session 写出一个 `\n`），`get_data` 用的 pandas 会跳过空行。现改为用与 `get_data` 相同的 `pd.read_csv` 计行。数据本身没有问题：gate 已经用 pandas 逐行核对 V10 与 V09 的行身份；带 reference 的 paired 配置不经过这一行；V09 没有空行，所以 XCHECK-V09 的结果不受影响。

冒烟测试注意：本地没有 wordfreq，测试用桩函数代替。

- 常数频率会让 `src_freq` 与截距共线，混合模型因此退化：截距约 −8.6e10，增益约 −27。
- 换成随频率变化的桩函数后，所有模型都收敛，llh ≈ −1.35，增益在 0.00–0.006 之间。
- 因此冒烟测试的数值不是结果。真实频率由 Mogon 上的 wordfreq 3.1.1 提供，与 `lim_final` 相同。

**只能在 Mogon 上完成的：**

- GPU 提取（12-07 版为 V10 全部会话，本版只提 zh/ja 会话，得到 V11）；
- CV 任务，每个配置 240 个（12-07 版 7 个配置，本版 2 个）；
- summary 与对比。
