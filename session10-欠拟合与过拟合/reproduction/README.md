# 第 11 讲实验复算

[运行脚本](run_experiments.py)按工作单的实验条件复算 E1–E7，包括 E4 保留 5 个特征的补充实验。[结果 CSV](results/)保存了工作单使用的逐次结果。

## 运行

在本目录使用 Python 3.12。先解压课程提供的 `Over-fitting.zip`，将 `--data-dir` 指向解压后 `11. Over-fitting/data` 目录。

```text
python -m pip install -r requirements.txt
python run_experiments.py --data-dir "D:/课程资料/11. Over-fitting/data"
```

结果默认写入当前目录的 `generated-results`。可用 `--output-dir` 指定输出位置，用 `--experiment E4` 单独运行某项。E6 和 E7 的数据由脚本模拟，可单独运行，例如 `python run_experiments.py --experiment E6`。

## 实验与输入文件

| 工作单 | 实验 | 课程输入与结果 |
| --- | --- | --- |
| Q1、Q2 | E1 | 使用 `wdbc.csv`，输出[树深度比较](results/E1-complexity-recomputed.csv)和[样本量与噪声比较](results/E1-sample-features-recomputed.csv) |
| Q3 | E2 | 使用 `wdbc.csv`，输出[交叉验证](results/E2-cv-recomputed.csv)和[逐条删除](results/E2-case-deletion-recomputed.csv)结果 |
| Q4 | E3、E4 | 使用 `wdbc.csv` 和 `null-omics.csv`，输出[标准化范围](results/E3-scaling-recomputed.csv)、[保留 20 个特征](results/E4-feature-selection-recomputed.csv)和[保留 5 个特征](results/E4-feature-selection-k5-recomputed.csv)的结果 |
| Q5 | E5 | 使用 `repeated-patients.csv`，输出[患者划分与重叠](results/E5-patient-split-recomputed.csv)结果 |
| Q6 | E6 | 在脚本中生成随机候选，输出[反复择优](results/E6-repeated-selection-recomputed.csv)结果 |
| Q7 | E7 | 在脚本中模拟中心数据，输出[跨中心 AUC](results/E7-domain-shift-recomputed.csv) |

复算使用种子 `1111` 起始，保留课程规定的固定划分和重复次数。决策树、L2 逻辑回归、特征筛选及 AUC 用 NumPy 和 pandas 独立实现。逐条删除实验中的训练索引从 0 开始，按课程数据中训练记录的顺序编号。Q8 的独立测试流程在[工作单预览](../个人作业/作业预览.md)中展示。
