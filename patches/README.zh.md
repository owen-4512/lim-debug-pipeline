# patches：所有改动的 diff

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

对作者代码的每一处改动，以 diff 形式给出。每项补丁的说明见 [PATCHES.zh.md](../PATCHES.zh.md)。

| 文件 | 内容 |
|---|---|
| `extraction_author_to_debug.diff` | 特征提取：作者代码 → `src_debug/`（E1–E11） |
| `extraction_v10_to_v11_E11.diff` | 单独的补丁 E11：从对照条件（V10）到本流水线（V11） |
| `notebook_debug.diff` | 分析 notebook：作者的 → debug（N0–N11） |
| `notebook_buggy.diff` | 分析 notebook：作者的 → 对照版本（只改到能运行） |

由 `tests/test_patches.py --write` 和 `tools/build_notebooks.py` 写出。
