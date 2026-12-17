# Mogon 运行手册（2026-12-09 版：E11 + N3 合并口径）

<p align="right"><a href="RUNBOOK.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

运行结果（`runs/`）和 `local/` 中的脚本不在本仓库中。

本包在 `lim_debug_patched_20261207` 之上只加两处修正，只重跑受影响的部分：

| 修正 | 内容 | 重跑什么 |
|---|---|---|
| E11 | zh/ja 目标侧：NLLB 逐词编码时非首词不加 `▁`；mGPT 不加空格；zh/ja 的 WT 不做词界移位（WT = 原始子词求和） | 只重提 zh/ja 会话（约 31% 的行），拼回 V10，得到 V11 |
| N3 | 分语向筛选改为合并口径（十折测试行合计 > 1000，每折训练行 > 500），按规则通过的语向全部分析：da-en、en-da、en-de、en-es、en-hi、en-zh；比较数 742（7 个范围 × 106） | DEBUG/paired、DEBUG/full 两个配置的 CV |

不重跑：AUTHOR/paired（buggy notebook 未变，哈希仍为 `e6d8e5d9…`）、XCHECK-V09、DEBUG-EOS。上一轮 EOS 路径没有改变任何比较的分类；加了 E11 后，zh/ja 的 EOS 列也等于原始和。如需再跑 EOS，在 `mogon/common.sh` 的 `CONFIGS` 里加一行 `"DEBUG-EOS/paired|debug|$V11|paired|1"`。

## 0. 前提

上一轮的包在 Mogon 上，且包含：

- `runs/V10/`（`GATE_PASSED`、`SHA256SUMS`）
- `runs/AUTHOR_paired`、`runs/DEBUG_paired`、`runs/DEBUG_full`（各有 `SUMMARY_DONE`）

默认位置是 `lim_ablation_runs/lim_debug_patched_20261207`。如果在别处，提交时加 `LIM_PREV=<路径>`。V10 只读不写，每个作业都会先核对它的哈希。

## 1. 上传与环境（登录节点）

直接沿用上一轮的环境，不重装包：GPU 作业用同一个 venv（`common.sh` 的 `VENV`），CPU 作业用上一轮的 `deps.env`（绝对路径：上一轮的 `python-deps` 加 lim_final 的依赖目录）。

```bash
cd $LIM_ROOT/lim_debug_patched_20261209
cp ../lim_debug_patched_20261207/mogon/deps.env mogon/deps.env
```

（只有在上一轮环境不可用时才运行 `mogon/setup_env.sh`。）

## 2. 提交

```bash
bash mogon/submit.sh        # MAX_PARALLEL=100 为默认值
```

| 作业 | 分区 | 内容 | 依赖 |
|---|---|---|---|
| `lim_extract` 0–2 | a40 GPU | `src_debug/nmt_attention.py --only_tgt_langs zh ja`，三个粒度，写到 `runs/V11_zhja/` | — |
| `lim_gate` | ki-smallcpu | `splice_extraction.py`：把 zh/ja 行按位置换进 V10，得到 `runs/V11/`；`check_extraction.py`：V11 对 V10 的闸门 | extract |
| `lim_cv` | ki-smallcpu | DEBUG/paired、DEBUG/full，480 个任务 | gate |
| `lim_summary` | ki-smallcpu | 每个配置一次 | cv |
| `lim_compare` | ki-smallcpu | 与 AUTHOR/paired、DEBUG-V10/{paired,full} 对比 | summary |

`submit.sh` 可以重复执行，已完成的步骤会被跳过。

**报 `Resource temporarily unavailable` 时：** 集群作业总数接近 `MaxJobCount`（2026-12-10：上限 10000，已占 9929），480 个任务的数组放不下。闸门通过后改用：

```bash
bash mogon/submit_packed.sh   # 默认 24 个 CV 作业，每个依次跑 20 个任务；PACKED_JOBS=12 可再减少
```

`cv_packed.sbatch` 对每个任务原样调用 `cv.sbatch`，计算内容不变。脚本可以重复执行：已完成的任务会跳过，仍在队列里的作业不会重复提交。

**闸门（`runs/V11/regression_gate.json`）要求：**

- 所有行的身份和顺序与 V10 相同；`tgt_token_ids` 只允许在 zh/ja 行变化（它是子词位置）。
- 行为标签和 posq 全部相同。
- 其他语言的所有数值列不变。
- zh/ja 行的源侧列不变：编码器注意力、mGPT 源侧 surprisal。
- zh/ja 行 WT = 原始和：`xent = xent_raw`，`tgt_surp = tgt_surp_eos = tgt_surp_raw`，`xmi = xmi_eos = xmi_raw`。两边是同一个和，但经由两条 GPU float32 计算路径得到（CrossEntropyLoss 与 logsumexp − gather）；第一次提交（作业 934840）中最大差为 5.8e-6，原先 1e-6 的容差使闸门失败，现改为 atol 1e-5，且每组的最大差写入 `regression_gate.json`（`*_max_abs_diff_zhja`）。
- zh/ja 目标侧缺失值不多于 V10。

报告中另外给出 zh/ja 每行 NLLB 子词数，以及各目标侧列在 V10 与 V11 之间的均值和相关。

**paired 样本的归属（2026-12-10 修正）：** paired 样本按 10 个身份列与发表的 TSV 匹配，其中包括 `tgt_token_ids`；E11 改了 zh/ja 行的这一列，所以第一轮 DEBUG/paired（作业 937494）几乎丢掉了全部 zh/ja 行，en-zh 没通过筛选，只有 636 项比较。该结果作废。现由 `make_paired_reference.py` 按 V10 的身份判断归属，再用 V11 的身份写出清单 `runs/V11_paired_reference/`，作为 DEBUG/paired 的 `--reference`。notebook 未改，DEBUG/full 不使用 reference，不受影响。V10 特征加模拟的 E11 位置变化的本地测试：修正前 636 项，修正后 742 项，样本与 V10 的 paired 逐行相同。

## 3. 结果

| 路径 | 内容 |
|---|---|
| `runs/V11/regression_gate.json`, `runs/V11/splice_report.json` | 闸门与拼接报告 |
| `runs/DEBUG_{paired,full}/comparisons.tsv` | notebook 自己算出的 742 项比较 |
| `runs/DEBUG_{paired,full}/logs/summary_status.json` | 图单元状态；cell 40 的输出里有每个语向逐折测试行数 |
| `runs/comparison/counts.tsv` | 各配置的比较数、具资格数、显著数 |
| `runs/comparison/versus_DEBUG_{paired,full}_vs_DEBUG-V10_{paired,full}.tsv` | 与上一轮 DEBUG 的逐项对比（共有的 530 项；另 212 项是新增的 da-en、en-es） |
| `runs/comparison/like_for_like_vs_author.tsv`, `common_rows_vs_author.tsv` | 与 AUTHOR 的对比（限于作者的 530 项） |

`compare_runs.py` 用 V10 的行身份匹配新 run 的行（`--row-keys`）：zh/ja 行的 `tgt_token_ids` 在 V11 中变了，但行的位置和其余身份列不变，闸门已核对。

**报告中要写明：**

- 多重比较的族从 530 变为 742，BH 阈值随之变化；两边共有项的显著性翻转，可能来自特征变化，也可能来自族变大。`versus_*.tsv` 同时给出两边的均值和 q 值。
- da-en 有两折没有测试行，这两折对 da-en 不贡献得分；检验按源句组合并十折。
- 按语向的结果中，en-zh 受 E11 影响最大（全部目标侧特征都换了编码）；ja 只进入 all 范围（ENJA15 的 en-ja 没有达到 count_thresh）。

## 4. ja/zh 诊断（2026-12-10，可选，不改动主结果）

目的：查明 E11 后合并范围（all）的目标侧效应（主要是 `xent` 对 TrtT）为什么变弱。E11 对 zh/ja 同时改了三样东西：surprisal、注意力，以及由 `tgt_token_ids` 计数得到的长度控制 `tgt_seg_len`。`xent` 和 `tgt_surp` 是每个词的子词平均值，所以去掉人工 `▁` 也会改变平均值本身。

```bash
bash mogon/submit_ja_check.sh   # 800 个拟合任务，24 个作业；随后 1 个汇总作业
```

五种条件（`make_ja_check_inputs.py`）× paired/full：`ja_only`（V10，只换 ja）、`zh_only`（V10，只换 zh）、`v10len`（V11，但用 V10 的长度控制）、`v10_noja` 和 `v11_noja`（训练和测试都去掉 ja）。只重拟合目标侧的合并模型，折与主运行相同。只写入 `runs/ja_check/`；结果在 `runs/ja_check/ja_check_summary.tgz`。

诊断已完成（作业 937911、937912，2026-12-10），结果在 `runs/ja_check/summary/`。

## 5. surprisal 总和检验（2026-12-11，可选，不改动主结果）

目的：`xent` 和 `tgt_surp` 是每个词的子词平均值。E11 减少了 zh/ja 的子词数，因此同时改变了除数和 surprisal 本身。本检验在所有语言中把这两列换成每个词的总和（去掉除数），看 V10 → V11 的下降是否还在。

```bash
bash mogon/submit_sum_check.sh   # 720 个拟合任务，24 个作业；随后 1 个汇总作业
```

- 前提：`runs/ja_check/SUMMARY_DONE` 存在。只写入 `runs/sum_check/`；重新提交会跳过已完成的任务。
- 三种条件（`make_sum_check_inputs.py`）× paired/full：`v10sum`、`v11sum`、`v11sum_v10len`（V11 总和，但用 V10 的长度控制）。目标侧的合并模型和 6 个语言对都重拟合；折与主运行相同。
- 条件之间的差异用 `contrast_conditions.py` 检验：同一批留出行上的增益差，按源句分组做双侧符号检验。之前的 ja/zh 诊断也一并补上这项检验。

**运行前定下的主要检验**（2026-12-11）：对比 `sum_vs_mean_drop` = (v11sum − v10sum) − (V11 − V10)，`xent` 对 log_TrtT，合并范围，token/segment × paired/full 共 4 项，Holm 校正（`p_holm_primary`）。其余对比都是探索性的。

| 结果 | 解读 |
|---|---|
| 差值为正且 Holm p < .05，同时 `E11_sum` 接近 0 | 下降主要来自“每子词平均”的除数 |
| 差值不显著，且 `E11_sum` 仍明显为负 | 下降来自 surprisal 本身，与平均方式无关 |
| 其他情况 | 不下结论；同时看 `sum_vs_mean_V10`，确认总和没有改变 V10 的效应 |

**结果（作业 939520、939521，2026-12-11 完成）：** 四项主要检验都为正（Holm p ≤ 0.030），但总和口径在 V10 中就没有可靠效应，`sum_vs_mean_V10` 的核对未通过，所以不能判定下降是否来自除数。详见 [Results_zh.md](../reports/lim_debug_patched_results_20261211/report/Results_zh.md)。

汇总作业还会把报告需要的文件打成一个包：`runs/sum_check/report_inputs.tgz`（总和检验结果、V11 特征表、DEBUG/paired 与 DEBUG/full 的逐行结果）。

## 6. 除数检验（2026-12-11，可选，不改动主结果）

目的：第 5 节的总和检验没能判定下降的来源。这里保留“每子词平均”，但每次只把其中一个量从 V10 换成 V11。

```bash
bash mogon/submit_divisor_check.sh   # 160 个拟合任务，8 个作业；随后 1 个汇总作业
```

| | 除以 V10 子词数 | 除以 V11 子词数 |
|---|---|---|
| V10 总和 | V10（已有） | `div_only`（新跑） |
| V11 总和 | `num_only`（新跑） | `v10len`（第 4 节已有） |

- 前提：`runs/ja_check/` 已完成且未删除（要用 `v10len` 的特征和逐行结果）。只写入 `runs/divisor_check/`；重新提交会跳过已完成的任务。
- `xent` 和 `tgt_surp` 都这样替换，只影响 zh/ja 行。长度控制和其余各列在四格中都是 V10 的。只重拟合目标侧的合并模型，折与主运行相同。
- 分子效应 `numerator`：换成 V11 总和的影响，对两种除数取平均。除数效应 `divisor`：换成 V11 子词数的影响，对两种总和取平均。两者相加等于 `total` = `v10len` − V10。

**运行前定下的主要检验**（2026-12-11）：`numerator` 和 `divisor`，`xent` 对 log_TrtT，合并范围，片段层面，paired/full 共 4 项，双侧，Holm 校正（`p_holm_primary`）。只取片段层面，因为 V10 → V11 的下降只在这一层通过 BH 校正（q = .002 和 .007；词层面 q = .15 和 .06）。其余对比都是探索性的。

paired 和 full 分别按下表解读：

| 结果 | 解读 |
|---|---|
| `divisor` 显著为负，`numerator` 不显著，且 `numerator_minus_divisor` 为正、p < .05 | 下降主要来自除数 |
| `numerator` 显著为负，`divisor` 不显著，且 `numerator_minus_divisor` 为负、p < .05 | 下降主要来自 surprisal 总和的变化 |
| 两者都显著为负 | 两者都有贡献 |
| 其他情况 | 不下结论 |

- `interaction` 的 p < .05 时，两种效应的大小取决于另一个量，要同时报告 `numerator_at_V10_pieces` 和 `divisor_at_V10_sum`，不说各占多少。
- paired 和 full 的解读不一致时，分别报告，不下总的结论。paired 是 full 的子集，两者一致也不算独立重复。
- 换除数会同时改变 zh/ja 相对其他语言的整体水平（例如片段层面 zh 的 `xent` 均值：V10 3.21、`num_only` 2.06、`div_only` 4.52、V11 2.91；2026-12-11 更正：此处原先误用了词层面的均值 3.42、2.26、4.74、3.10，检验和判据不受影响）。所以这里的“除数效应”包含这种水平变化，不能单独归因于语言内部的差异；各语言的贡献见 `by_language.tsv`。
- `num_only` 和 `div_only` 只是诊断用的混合量，不作为新的 surprisal 指标。

本地测试（2026-12-11）：主要检验定下之后，用替身词频（本地没有 `wordfreq`）在一个折上试跑了两个新条件，只用来确认流程能跑通；这些数值不进入结果。

结果在 `runs/divisor_check/divisor_check_summary.tgz`：`contrasts.tsv`（检验）、`conditions.tsv`（四格各自的增益和斜率）、`by_language.tsv`（各语言的贡献）、`divisor_by_language.tsv`（输入均值）。

**结果（作业 942588、942589，2026-12-11 完成）：** 片段层面，`divisor` 在两种样本中都显著为负（Holm p = .006 和 .0008），`numerator` 都不显著（Holm p = .89）。但 `numerator_minus_divisor` 的 p 为 .055（paired）和 .064（full），没有达到判据，所以对“哪个为主”不下结论。full 的 `interaction` p = .0006，只报告简单效应，不说各占多少。详见 [Results_zh.md](../reports/lim_debug_patched_results_20261211/report/Results_zh.md)。

### 中断的本地运行（2026-12-11）

检验曾改在本机运行，随后按用户要求中断，仍按上面的计划在 Mogon 上运行；主要检验和判据不变。本地已完成 V10、`num_only`、`div_only`、`v10len` 的 paired 片段 TrtT 各十折，以及 V10 full 的 8 折。新条件的这些结果没有查看，也不进入正式结果。它们在 `runs/divisor_check_local/`（脚本在 `local/`），其中 89 个日语词的词频是近似值。
