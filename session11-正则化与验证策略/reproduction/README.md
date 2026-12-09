# 第 12 讲实验复算

在本目录使用 Python 3.12，从上一讲的 `Over-fitting.zip` 中解出 `11. Over-fitting/data/wdbc.csv`。课程表源自 [UCI WDBC](https://doi.org/10.24432/C5DW2B)，本次使用的课程 CSV 的 SHA-256 为 `db5fe6fc4a549d779340f8ac8990598077d9520405b6560fef89498d74196033`。

```powershell
python -m pip install -r requirements.txt
python run_experiments.py --wdbc "D:/课程资料/11. Over-fitting/data/wdbc.csv" --output-dir generated-results
python plot_results.py generated-results generated-figures
```

[实验脚本](run_experiments.py)以 `Regulation.zip` 中第 12 讲脚本为基础，提供显式输入路径和输出目录。支持用 `--experiment E1`、`--experiment E2` 或 `--experiment E3` 单独运行。`--c-grid` 适用于 E2，另设 `--output-dir` 可保留默认运行结果。绘图脚本需要先生成完整的 E1–E3 输出。

| 实验 | 结果文件 |
| --- | --- |
| E1 | [模型比较](results/E1-comparison.csv) · [标准化系数](results/E1-coefficients.csv) · [正则化路径](results/E1-path.csv) |
| E2 | [普通五折调参](results/E2-cv-grid.csv) · [嵌套验证各外层折](results/E2-nested-folds.csv) |
| E3 | [锁定测试指标](results/E3-metrics.csv) · [Bootstrap 区间](results/E3-bootstrap.csv) · [折外校准分箱](results/E3-calibration.csv) |

[运行记录](results/run-settings.json)包含实际版本、种子和搜索网格。[绘图脚本](plot_results.py)直接读取 CSV；图和解释见[工作单预览](../个人作业/作业预览.md)。
