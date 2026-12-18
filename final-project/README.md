# 化合物易生物降解性的结构预测与候选物筛选

《人工智能与数据科学：生物医药中的方法与实践》个人课程大作业 · booboox · 2026 年 12 月

从代谢通路研究中候选化合物的核验顺序出发，研究两个问题。使用相同的 41 个分子描述符，随机森林能否比逻辑回归更准确地识别易生物降解样本？若一批候选物只能先核验五分之一，按得分排序能多找回多少达标样本？

## 论文与课堂材料

| 内容 | 阅读和下载 |
|---|---|
| 完整论文 | [在线阅读](docs/paper.md) · [Word](submission/易生物降解性预测与候选物筛选.docx) · [PDF](submission/易生物降解性预测与候选物筛选.pdf) |
| 10 分钟课堂汇报 | [PPTX，含备注](submission/易生物降解性_课堂汇报.pptx) · [投影备份 PDF](submission/易生物降解性_投影备份.pdf) |
| 口头报告与个人复核 | [逐页讲稿](docs/逐页讲稿.md) · [答辩与核验指南](docs/答辩与核验.md) · [离线交互复核页](docs/复核工具.html) |
| 分析记录与 AI 使用 | [拟合前分析方案](docs/analysis-plan.md) · [事后探索说明](docs/exploration.md) · [论文第 13 页附录 A](submission/易生物降解性预测与候选物筛选.pdf#page=13) |
| 原始数据 | [数据来源、使用条件和哈希](data/README.md) · [41 列数据字典](data/dictionary.csv) |
| 分析与复算 | [源代码](src/) · [结果表](results/) · [四幅图](figures/) · [正式运行日志](docs/reproduction/run.txt) · [核验记录](docs/reproduction/checks.txt) · [独立复算](verify.py) |

交互页下载后用浏览器打开即可，数据已经内嵌。可以分别改变名额和阈值，也可以查看按结构分配名额的影响。页面无需联网或训练。GitHub 文件预览只显示 HTML 源码。

## 主要证据

开发集来自 [UCI QSAR biodegradation](https://doi.org/10.24432/C5H60M)。按相同描述符分组并分层五折，共 1,055 条记录、1,052 个特征组。另从 [Elsayad 等的公开补充数据](https://doi.org/10.3390/ijerph17249322) 取得 670 条历史外部记录。排除与开发集重合的 22 条，再合并 1 条重复记录，得到 647 条，其中 185 条达标。RB 表示达到易生物降解标准，NRB 表示未达到。

| 评价 | 逻辑回归 | 随机森林 |
|:---|---:|---:|
| 开发集首轮折外 F1 | 0.812 | 0.809 |
| 外部 F1，阈值 0.50 | 0.765 | 0.795 |
| 外部精确率 / 召回率 | 0.804 / 0.730 | 0.852 / 0.746 |
| 外部平均精度 AP | 0.789 | 0.855 |
| 前 129 条中达标数 | 109 | 114 |
| 前 323 条中达标数 | 173 | 170 |

**分类与排序的证据不同。** 固定模型时，外部 F1 差为 0.031，配对重抽的 95% 区间为 −0.002 至 0.065。把训练样本变化也计入后，区间为 −0.021 至 0.098。两者都包含零。外部 AP 差为 0.066，对应两种区间分别为 0.025 至 0.109 和 0.011 至 0.135。差值用未舍入的随机森林结果减去逻辑回归结果。

**筛选结论取决于名额。** 先核验 129 条是预设情景。随机抽取期望命中 36.9 条，两个模型的排序均能提高命中数。随机森林多找到 5 条，重拟合后差值区间为 0 至 19 条。扩大到 323 个名额后，逻辑回归反而多找到 3 条。

![不同核验名额下两模型和随机抽取的累计达标数](figures/03_budget.png)

**总命中数会掩盖遗漏。** 阈值为 0.50 时，两个模型都只检出 17 条含卤 RB 中的 3 条。探索性地按结构组分配 129 个名额，随机森林选入的含卤 RB 从 2 条增加到 11 条，总命中从 114 条降至 95 条。这项追加分析尚未独立验证。

**研究边界。** 41 个描述符已有筛选历史，外部集与开发集仍属于同一研究体系中的历史数据。以上比较不等同于独立前瞻验证。结构得分可以辅助安排同类候选物的核验顺序，无法识别具体代谢酶、通路、因果效应或实际环境中的降解速率。

## 快速复核，无需拟合

所有命令均在本项目目录 `final-project/` 下执行。前两项只依赖 Python 3.11 或 3.12 的标准库，不需要联网。

```bash
python3 verify.py
python3 tools/check_materials.py
```

- 第一项直接解析原始工作簿 XML，对照 43,255 个特征值和原始标签，复算混淆计数、F1、AP、AUC、Brier 分数、重复划分、名额、配额和 1,000 次重拟合的分位数。预期外部 F1 分别为 0.7649 和 0.7954。
- 第二项将 Markdown 和 Word 中 8 张表的数值逐一与 CSV 比较，检查嵌入的四幅图、文献链接、PPT 数据及复核页的 647 条输入。
- 若另装 [requirements-paper.txt](requirements-paper.txt) 中的依赖，`python3 tools/check_pdf.py` 可核对 PDF 文本、超链接、嵌入字体和投影备份。PDF 核验以本次随附文件为准。

## 在计算服务器上完整复现

Linux 参考环境为 CPython 3.11.17。算法使用 CPU，正式计算用两个并行进程，每个进程内限制为一条数值计算线程，主分析约 36 分钟。用时因机器而异。已提交原始输入和预测，阅读与快速复核均无需启动这一步。

在服务器上的独立副本中运行以下命令。完整流程写入新的 `.build/run-*/`，不改动仓库随附的预测与图表。默认不带参数运行脚本只执行复核。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-server.lock
mkdir -p .build
nohup bash tools/run_analysis.sh --server-fit > .build/server-run.log 2>&1 < /dev/null &
echo $!
```

日志的第一行给出本次输出目录。脚本依次核验原始文件、运行测试、完成模型评估、追加探索、对新结果独立复算并画图。`JOBS` 默认是 2。若需在其他平台准备只读分析环境，直接依赖列在 [requirements.txt](requirements.txt)。[正式计算前代码与输入摘要](docs/reproduction/inputs.sha256) 可用 `sha256sum -c docs/reproduction/inputs.sha256` 检查。

| 单独执行 | 作用 |
|---|---|
| `python -m src.fetch` | 核对原始字节。只有文件缺失时才从来源下载。 |
| `python -m pytest -q tests` | 检查字段、去重、划分、并列分数和评价函数。 |
| `python tools/check_intervals.py` | 只需 NumPy。以样本权重独立复算两套各 10,000 次的重抽样，核对 39 组区间和中位数。 |
| `python -m src.figures --out .build/figures` | 只读 CSV，重绘四幅图。无中文字体时自动输出英文，可用 `QSAR_FONT` 指定本地字体文件。 |
| `python tools/build_explorer.py` | 按当前外部预测重建离线复核页。 |
| `python tools/build_paper.py --out .build/paper.docx` | 用论文源稿和图重建 Word，需 python-docx。原稿使用宋体、Noto Sans CJK SC 和 Times New Roman，分页会随字体而变。 |

## 从结论查到逐行记录

| 问题 | 主要文件 |
|---|---|
| 哪些记录被排除？ | [样本核查](results/audit.json) · [外部逐行核查](results/external_audit.csv) · [开发集重复对](results/development_duplicates.csv) |
| 首轮、重复和结构分折可否核算？ | [折外预测](results/oof.csv) · [每折统计](results/folds.csv) · [20 轮指标](results/repeat_metrics.csv) · [各轮逐行预测](results/repeat_scores.csv.gz) |
| 阈值和预测结果是什么？ | [模型参数与阈值](results/fit.json) · [分类汇总](results/metrics.csv) · [外部预测与名次](results/external_clean.csv) · [分箱校准](results/calibration.csv) |
| 模型差距可靠吗？ | [三种区间](results/intervals.csv) · [1,000 次重拟合](results/refit_replicates.csv) |
| 实验名额、遗漏和配额如何核算？ | [名额对照](results/budget.csv) · [名单交集](results/selection_overlap.csv) · [分组误差](results/subgroups.csv) · [探索性配额](results/exploratory_quota.csv) |

外部 ID 以 E 开头，开发 ID 以 D 开头，数字按原始数据区从 1 计。工作簿有一行表头，因此 E0206 对应外部表第 207 行。主要模型列 `LR` 和 `RF` 为分数，`*_call` 为主阈值下的判断，`*_rank` 为降序名次，`y=1` 为 RB。因来源的行序与标签有关，同分由固定的无标签随机键处理。

## AI 协助与责任

ChatGPT 和 Codex 参与研究设计扩展、查证、程序编写和调试、执行计算、制图与文稿起草。程序核查与个人复核分别说明。课堂汇报前应结合自己完成的复核解释主要方法、数值来源与适用范围。原始数据的出处、版本及重用条件见[数据说明](data/README.md)。
