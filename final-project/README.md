# 基于五种机器学习方法的化合物易生物降解性预测与筛选

《健康大数据实践》个人课程大作业 · booboox · 2026 年 12 月

**647 种化合物只能先测 129 种，怎么选？** [先看一页导读](docs/一页读懂研究.md) · [下载单页 PDF](submission/一页读懂研究.pdf)

化合物在规定时间和试验条件下被微生物分解到要求的程度，就记为达标。先让五种方法学习 1,055 条历史记录，再遮住另一批 647 条记录的实验答案。假设只能先测五分之一，让模型各挑 129 种，最后揭开答案。随机抽取平均约有 37 种达标，随机森林挑出的名单里有 114 种达标。全部 185 种达标物中，仍有 71 种没有入选。

## 论文与课堂材料

| 内容 | 阅读和下载 |
|---|---|
| 完整论文 | [在线阅读](docs/paper.md) · [Word](submission/易生物降解性预测与候选物筛选.docx) · [PDF](submission/易生物降解性预测与候选物筛选.pdf) |
| 10 分钟课堂汇报 | [PPTX，含备注](submission/易生物降解性_课堂汇报.pptx) · [投影备份 PDF](submission/易生物降解性_投影备份.pdf) |
| 口头报告与个人复核 | [逐页讲稿](docs/逐页讲稿.md) · [答辩与核验指南](docs/答辩与核验.md) · [原两模型离线复核页](docs/复核工具.html) |
| 分析记录与 AI 使用 | [拟合前分析方案](docs/analysis-plan.md) · [事后探索说明](docs/exploration.md) · [论文第 14 页附录 A](submission/易生物降解性预测与候选物筛选.pdf#page=14) |
| 原始数据 | [数据来源、使用条件和哈希](data/README.md) · [41 列数据字典](data/dictionary.csv) |
| 分析与复算 | [源代码](src/) · [结果表](results/) · [图表](figures/) · [正式运行日志](docs/reproduction/run.txt) · [核验记录](docs/reproduction/checks.txt) · [独立复算](verify.py) |

原两模型交互页下载后用浏览器打开即可，数据已经内嵌。可以分别改变名额和阈值，也可以查看按结构分配名额的影响。页面无需联网或训练。GitHub 文件预览只显示 HTML 源码。

## 五种方法的比较

下表给出全部 41 列的结果。准确率和 F1 来自 0.50 分数线。最后两列只看得分排序。

| 方法 | 内部 F1 | 外部准确率 | 外部 F1 | 选 129 种时达标 | 选 323 种时达标 |
|---|---:|---:|---:|---:|---:|
| 逻辑回归 | 0.812 | 87.2% | 0.765 | 109 | 173 |
| 决策树 | 0.709 | 83.0% | 0.673 | 104 | 157 |
| 支持向量机 | 0.813 | 87.5% | 0.768 | 110 | 160 |
| 随机森林 | 0.809 | 89.0% | 0.795 | 114 | 170 |
| XGBoost | 0.798 | 88.9% | 0.798 | 109 | 169 |

![固定名额与入选达标数](figures/extension/capacity.png)

- **错在哪里？** 随机森林错了 71 条，XGBoost 错了 72 条。前者少误报 5 条，后者少漏报 4 条。与上文 71 种未入选是两个不同的计数。
- **少用一些信息会怎样？** 只用 20 列时，随机森林答对 574 条，用 41 列时答对 576 条。每轮仅用训练数据选列。
- **模型怎样判断？** XGBoost 中平均影响最大的是综合原子质量与连接关系的指标，其次为氮原子数。它们解释模型打分，无法据此推断降解机制或人体健康风险。

## 六组实验与原始结果

| 想知道什么 | 从哪里看 |
|---|---|
| 哪些结构有组间差异？ | [箱线图和相关图](figures/extension/structure.png) · [检验与校正](results/extension/statistics.csv) · [相关矩阵](results/extension/correlations.csv) |
| 五种方法各自答对多少？ | [内部和外部指标](results/extension/metrics.csv) · [逐行预测](results/extension/predictions.csv) |
| XGBoost 根据什么打分？ | [SHAP 图](figures/extension/shap.png) · [平均贡献](results/extension/importance.csv) · [逐行贡献](results/extension/shap.csv) |
| 5、10、20 和 41 列的区别？ | [各折选择](results/extension/selection.csv) · [论文表 3](docs/paper.md) |
| 换一批数据还能预测吗？ | [外部差值区间](results/extension/intervals.csv) · [外部特征](results/extension/external_features.csv) |
| 如果名额有限呢？ | [20 份名单的统计及同分上下界](results/extension/budget.csv) · [含卤组补充分析](docs/exploration.md) |

[五模型扩展方案](docs/extension-plan.md)在新增训练前确定，当时已经知道开题两模型的外部成绩。所有扩展均属探索性比较。数据来自 [UCI](https://doi.org/10.24432/C5H60M) 和 [Elsayad 等的补充资料](https://doi.org/10.3390/ijerph17249322)。670 条外部记录排除 22 条重合并合并 1 条重复后，留下 647 条。名额是模拟情景，未发生新的实验室检测。

在扩展文件 predictions.csv 中，k 为特征数，fold=0 为外部数据，fold=1 至 5 为开发集各折。budget.csv 中 k 为名额。模型代号 LR、DT、SVM、RF、XGB 与上表顺序一致。原两模型资料保留在 results/ 第一层，五模型资料均在 results/extension/。

## 快速复核，无需拟合

所有命令均在本项目目录 `final-project/` 下执行。前三项只依赖 Python 3.11 或 3.12 的标准库，不需要联网。

```bash
python3 verify.py
python3 verify_extension.py
python3 tools/check_materials.py
```

- 第一项直接解析原始工作簿 XML，对照 43,255 个特征值和原始标签，复算混淆计数、F1、AP、AUC、Brier 分数、重复划分、名额、配额和 1,000 次重拟合的分位数。预期外部 F1 分别为 0.7649 和 0.7954。
- 第二项复算 40 组指标、20 份名单、24 组训练内选列和 647 条 SHAP 加和。
- 第三项将 Markdown 和 Word 中 8 张表的数值逐一与 CSV 比较，检查嵌入的四幅图、文献链接、PPT 数据及复核页的 647 条输入。
- 若另装 [requirements-paper.txt](requirements-paper.txt) 中的依赖，`python3 tools/check_pdf.py` 可核对 PDF 文本、超链接、嵌入字体和投影备份。PDF 核验以本次随附文件为准。

## 在计算服务器上完整复现

[本次扩展的运行日志](docs/reproduction/extension.txt)记录了 CPU 环境、程序摘要和执行情况。只复现五模型扩展时，在下方 Linux 环境装好依赖后运行 `python -m src.extension --server-fit --out .build/new-extension`，指定一个尚不存在的目录。完整脚本也会调用这个模块。重绘随附扩展图运行 `python -m src.extension_figures`，需要 Noto Sans CJK SC，或用 QSAR_FONT 指向中文字体文件。绘图只读已归档的 CSV。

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

## 开题两模型的原始验证与补充记录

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
