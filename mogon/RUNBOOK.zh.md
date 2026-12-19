# Mogon 运行手册

<p align="right"><a href="RUNBOOK.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

`mogon/submit.sh` 运行整条 debug 流水线：提取全部会话，DEBUG/paired 和 DEBUG/full 的交叉验证、汇总，最后与报告所用的运行核对验收。运行结果不在本仓库中。诊断见第 4 节。

这些脚本记录了报告所用的运行在 Mogon 上是怎样做出和核对的。除了下面的变量，它们还依赖不在本仓库中的输入和运行：早先运行的冻结输入（`$LIM_ROOT/first_batch_20261128_232542`）和 V08 运行的模型核对（`$LIM_ROOT/b3_v08_wnb2bu2g/code/workflow.py`，由 `extract.sbatch` 调用；两者都在 `common.sh` 中设定）、`lim_final` 运行的 Python 包（`LIM_FINAL_DEPS`，见 `setup_env.sh`），以及下表中已完成的运行。它们不能原样在别处运行。独立复现请用 [README](../README.zh.md) 中的命令。

路径和脚本中有两个标签：**V11** 是 debug 特征，**V10** 是对照条件，即不含 E11 的同一套特征。

## 0. Mogon 上的前提

在提交作业的 shell 中设置以下变量（例如写进 `~/.bashrc`），`sbatch` 会把它们传给作业：

```bash
export LIM_ROOT=...        # 冻结输入和已完成运行所在的目录（lim_ablation_runs）
export LIM_MODELS=...      # 模型目录，含 facebook--nllb-200-distilled-600M 和 ai-forever--mGPT-40897bd
export LIM_VENV=...        # 装有 torch 和 transformers 的 Python 虚拟环境
export SBATCH_ACCOUNT=...  # 项目的 Slurm 账户
```

分区（`a40`、`ki-smallcpu`）是 Mogon 的分区，写在作业头部。

| `$LIM_ROOT` 中的目录 | 用途 | 在别处时 |
|---|---|---|
| `lim_debug_patched_20261209/runs` | `V11`、`DEBUG_paired`、`DEBUG_full`：验收的参照 | `LIM_DONE_RUNS=<路径>` |
| `lim_debug_patched_20261207` | `runs/V10`、`runs/AUTHOR_paired`、`runs/DEBUG_{paired,full}`：与 AUTHOR 和 V10 对比 | `LIM_PREV=<路径>` |

两者都只读。本包放在新目录中，不会覆盖已完成的运行。

## 1. 上传与环境

在本地电脑的仓库目录中：

```bash
git archive --format=tar.gz --prefix=lim_debug_pipeline/ -o ../lim_debug_pipeline.tar.gz HEAD
scp ../lim_debug_pipeline.tar.gz LOGIN_NODE:LIM_ROOT/   # LIM_ROOT：第 0 节中的目录
```

在登录节点上（沿用已完成运行的环境）：

```bash
cd "$LIM_ROOT"
tar xzf lim_debug_pipeline.tar.gz && cd lim_debug_pipeline
cp ../lim_debug_patched_20261209/mogon/deps.env mogon/deps.env
```

（只有在该环境不可用时才运行 `mogon/setup_env.sh`。）

## 2. 提交

```bash
bash mogon/submit.sh        # 24 个 CV 作业，每个 20 个任务；PACKED_JOBS=12 时作业更少、更长
```

| 作业 | 分区 | 内容 | 依赖 |
|---|---|---|---|
| `lim_extract` 0–2 | a40 GPU | `src_debug/nmt_attention.py`，三个粒度，写到 `attention-norm_debug/` | — |
| `lim_gate` | ki-smallcpu | `checks/check_extraction.py`：与已完成的 V11 核对；`src_debug/make_paired_reference.py` | extract |
| `lim_cv` | ki-smallcpu | DEBUG/paired、DEBUG/full，480 个任务 | gate |
| `lim_summary` | ki-smallcpu | 每个配置一次 | cv |
| `lim_compare` | ki-smallcpu | 与 AUTHOR/paired 和对照条件（V10）对比；`checks/check_results.py`：与已完成的运行核对 | summary |

`submit.sh` 可以重复执行：已完成的步骤和任务会跳过，仍在队列里的作业不会重复提交。如果显示 `NOT SUBMITTED`（`Resource temporarily unavailable`：集群作业总数接近 `MaxJobCount`），稍后再运行一次。

**闸门**要求行和顺序相同、标签相同、全部模型特征在 rtol 1e-5 内相等，并报告文件是否逐字节相同。闸门不通过，CV 作业就不会开始。

**验收通过**的标志是 `runs/ACCEPTED`：特征以及两个样本的全部 742 项比较都与报告所用的相同。

**paired 样本的归属：** paired 样本按 10 个身份列与发表的 TSV 匹配，其中包括 `tgt_token_ids`。E11 改了目标语言为 zh/ja 的行的这一列，所以这些行按其余九列匹配。

## 3. 结果

| 路径 | 内容 |
|---|---|
| `attention-norm_debug/check.json` | 闸门报告 |
| `runs/ACCEPTED` | 全部验收通过后写出 |
| `runs/DEBUG_{paired,full}/comparisons.tsv` | notebook 自己算出的 742 项比较 |
| `runs/DEBUG_{paired,full}/logs/summary_status.json` | 图单元状态；cell 40 的输出里有每个语向逐折测试行数 |
| `runs/comparison/counts.tsv` | 各配置的比较数、具资格数、显著数 |
| `runs/comparison/versus_DEBUG_{paired,full}_vs_DEBUG-V10_{paired,full}.tsv` | 与不含 E11 的运行逐项对比（共有的 530 项；那些运行没有单独分析 da-en 和 en-es） |
| `runs/comparison/like_for_like_vs_author.tsv`, `common_rows_vs_author.tsv` | 与 AUTHOR 的对比（限于作者的 530 项） |

`checks/compare_runs.py` 用 V10 的行身份在各个 run 之间匹配行（`--row-keys`），因为 E11 改变了 zh/ja 行的 `tgt_token_ids`；行的位置和其余身份列都相同。

**报告中要写明：**

- AUTHOR 有 530 项比较，DEBUG 有 742 项，所以两者的 BH 阈值不同；两边共有项的显著性翻转，可能来自特征，也可能来自更大的比较族。
- da-en 有两折没有测试行，这两折对 da-en 不贡献得分；检验按源句组合并十折。
- 按语向的结果中，en-zh 受 E11 影响最大（全部目标侧特征都换了编码）；ja 只进入 all 范围（ENJA15 的 en-ja 没有达到 count_thresh）。

## 4. 诊断

三项已完成的诊断，用来查明加了 E11 后合并范围的目标侧效应（主要是 `xent` 对 TrtT）为什么变弱。它们不改动主结果。

| 诊断 | 问题 | 命令 |
|---|---|---|
| ja/zh | 来自哪种语言？来自特征还是长度控制？ | `bash mogon/submit_ja_check.sh` |
| 总和 | surprisal 改为每个词的总和、不再按子词取平均时，下降是否还在？ | `bash mogon/submit_sum_check.sh`（在 ja/zh 之后） |
| 除数 | 下降来自 surprisal 总和，还是来自作为除数的子词数？ | `bash mogon/submit_divisor_check.sh`（在 ja/zh 之后） |

每项只写入 `runs/` 下自己的目录（`ja_check`、`sum_check`、`divisor_check`），重新提交会跳过已完成的任务。方法、主要检验和结果见[报告](../reports/lim_debug_patched_results_20261211/report/Results_zh.md)。包含运行前所定判据的完整方案，见本文件在提交 `99b7e57` 中的版本。
