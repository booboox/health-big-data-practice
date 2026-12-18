# 数据来源与重用

两个原始文件均随项目提供，按字节保留，可离线复现。分析不含个人数据。

| 文件 | 来源与获取 | SHA-256 |
|---|---|---|
| `biodeg.csv` | Mansouri K, Ringsted T, Ballabio D, Todeschini R, Consonni V. [QSAR biodegradation](https://doi.org/10.24432/C5H60M). UCI Machine Learning Repository, 2013. [下载并解压](https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip) | `c66ac1a23aba11fb166fd5054fea14ac97b8e4f7e4940ae679dc863d1cc4b3c9` |
| `ijerph-17-09322-s001.zip` | Elsayad AM, Nassef AM, Al-Dhaifallah M, Elsayad KA. [Classification of Biodegradable Substances Using Balanced Random Trees and Boosted C5.0 Decision Trees](https://doi.org/10.3390/ijerph17249322). Int J Environ Res Public Health, 2020, 17, 9322. [原始补充文件](https://mdpi-res.com/d_attachment/ijerph/ijerph-17-09322/article_deploy/ijerph-17-09322-s001.zip) | `dc98f7bcf3aa6a51059abf73c6d433d8d681d7cd4b4740fb8d6dac479a031f76` |

来源的开放许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原研究为 [Mansouri 等，2013](https://doi.org/10.1021/ci4000213)。下载核对日期为 2026 年 12 月 18 日。代码输出对分组、样本筛除、标签编码、预测和统计作了加工，原始输入未改动。请在复用时继续注明来源。

UCI 文件无表头，分号分隔。前 41 列是预计算的分子描述符，第 42 列是 RB 或 NRB。补充压缩包中的 `ijerph-986986-supplementary.xlsx`（SHA-256 为 `945d4b119b4ae2a0074c2dd737ca4616357842000eb4797f1305369009cb76f9`）提供两张表。开发表只取第 2 至 1056 行和 A 至 AS 列，外部表只取第 2 至 671 行和 A 至 AR 列。表头中的 Class 或 class 是唯一目标列。忽略末列的标签副本及开发表末行变量名。

外部表按逐行标签核算得到 191 条 RB、479 条 NRB。上述 2020 年论文第 3.1 节文字将这两个计数对调。[后续研究](https://doi.org/10.3390/su151712764)与逐行结果相同。以实际工作表为准，不翻转标签。CAS 仅检验书写格式和校验位，不代表验证其化学身份。

[dictionary.csv](dictionary.csv) 按 [UCI 说明](https://archive.ics.uci.edu/dataset/254/qsar+biodegradation) 的列顺序给出中文释义。化学片段与矩阵记号沿用来源。该词表仅用来读表，不能替代原始软件的计算规范。尤其不应将 nHM 按常见的非氢原子数自行重算后替换原值。模型只接受既有 41 列的相同定义。
