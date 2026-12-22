# 日语复合动词语义合成研究

## 论文双语稿

以[中文主稿](研究生论文zh.docx)为准。每次修订时，先核对中文稿的最新改动，再将对应内容译入[日文稿](修士論文ja.docx)，同步更新两份文件中的摘要、要旨、正文、图表、公式和注释。两版保留日语词例、原始文献题名和 Zotero 引用域，正文文献编号用蓝色上标，尾注沿用绿色标记。两版目录按各自的实际分页更新。

项目分两步运行。第一步从词表和 fastText 模型生成 `fastcomp.db`。第二步读取该文件，生成交互式 HTML 和论文用 SVG。

**已有 `fastcomp.db` 时可以直接进入第二步。** 如果只想查看现有图表，直接打开下方链接中的 HTML 或 SVG 即可，无须安装 Python 包。下文命令均在项目根目录 `复合动词语义合成/` 执行。

## 附录链接

下载项目后，将两份论文留在项目根目录。正文的图题指向附录 A，附录说明里的图号可以跳回正文。附录 B 的（A-2）至（A-7）可转到对应交互图。附录条目链接使用项目相对路径，移动时须连同文件及子目录一起移动。

## 文件结构

```text
复合动词语义合成/
├── 研究生论文zh.docx                 # 中文主稿
├── 修士論文ja.docx                 # 依据中文主稿同步翻译的日文稿
├── README.md                      # 环境、依赖和运行方法
├── config.local.toml              # 本机 PostgreSQL 连接与资源路径
├── xlsx2db2compute.py             # 词表整理、向量查询、计算与导出
├── fastcomp.db                    # 统计与可视化读取的 SQLite 数据库
├── source/
│   ├── vv-lexicon_20181018.xlsx   # 手工整理的 Vcomp 工作表
│   └── cc.ja.100.bin              # 100 维日语 fastText 模型
├── related work/                  # 先行研究
├── anova/
│   ├── README.md                  # 统计方法与结果说明
│   ├── fastcomp_anova.db          # 此前导出的全样本辅助表
│   ├── ch4_2/                     # 收录诊断与混合设计方差分析
│   └── ch5_3/                     # 语构造与聚类结果的一致性
├── visualization/
│   ├── thesis-figures/            # 论文图 4-1、4-2、5-1 至 5-5、5-7、5-8
│   ├── vec-pca/                   # 图 5-1　整体向量、PCA 与聚类
│   ├── cos-v1v2v/                 # 图 5-2A、5-3　余弦相似度
│   ├── maxcos-mn/                 # 图 5-2B、5-4　系数方向角与 maxcos
│   ├── distance-v1v2v/            # 图 5-2C　欧氏距离
│   ├── mindis-uv/                 # 图 5-2D　最小距离与系数 u、v
│   ├── maxcos-boxplot/            # 图 5-5　分组箱形图
│   └── continuity/                # 图 5-6A、5-6B　总体与分语构造直方图、频数表
└── 论文笔记/                       # 讨论备忘与草稿备份
```

## 工具要求

本项目的本机运行环境为 Python 3.12。完整流程的 Python 依赖和版本要求如下，可整段复制到终端执行。

```bash
python3 -m pip install \
  "numpy==2.5.4" \
  "psycopg2-binary==2.9.13" \
  "scipy==1.18.1" \
  "fasttext==0.9.3" \
  "openpyxl==3.1.5" \
  "matplotlib>=3.9" \
  "scikit-learn>=1.4"
```

| 任务 | 运行条件 |
|---|---|
| 从 Excel 重建数据库 | 启动 PostgreSQL，在 `config.local.toml` 中配置连接及资源路径，准备 `Vcomp` 工作表和 `cc.ja.100.bin` |
| 生成图 5-2 的四个交互页面 | 已有 `fastcomp.db` 时仅需 Python 标准库 |
| 生成 PCA 与聚类交互图 | 使用 NumPy 和 SciPy 读取并处理已存储的整体向量 |
| 生成 5.3 的直方图和频数表 | NumPy、SciPy、Matplotlib 和日文字体。阅读已生成的 HTML 无需安装程序 |
| 绘制论文 SVG | 使用 Matplotlib 和日文字体，论文绘图脚本默认使用 Hiragino Sans。重绘图 4-1 还需加载 fastText 模型 |
| 运行统计检验 | 按脚本使用 NumPy、SciPy 和 scikit-learn。第 4.2 节收录诊断还需加载 fastText 模型 |

## 操作步骤

### 第一步：生成 fastcomp.db

**完整运行会重建 PostgreSQL 的 `public.fastcomp` 表。** 请先确认 `config.local.toml` 指向目标数据库。脚本在导出并校验成功后替换根目录的 `fastcomp.db`，不会重绘图表。

```bash
python3 xlsx2db2compute.py
```

| 处理阶段 | 函数 | 内容 |
|---|---|---|
| 整理词表 | `xlsx_to_db()` | 读取 `Vcomp` 的四列，按三个词形去重、合并语构造标签，写入 PostgreSQL |
| 查询词向量 | `vectors_to_db()` | 查询复合动词、前项、后项的 100 维原始向量，记录三词收录状态 |
| 计算指标 | `compute_to_db()` | 逐词计算余弦相似度、欧氏距离、两组最优系数及合成向量 |
| 导出数据库 | `export_database()` | 将计算完成的表导出到 SQLite，检查完整性及词项数量 |

`Vcomp` 的四列表头按顺序为 `漢字表記1`、`前項表記`、`後項表記`、`語構造`。当前项有多个候选表记时，脚本按复合动词的开头匹配唯一的前项。若无法唯一确定，脚本会指出相应行。

#### 数据库字段

`fastcomp.db` 中只有一张 `fastcomp` 表，22 列按以下顺序存储。

```text
复合动词、前项动词、后项动词、类别、三词直接收录
vec复合、vec前项、vec后项
cos前后、cos前复合、cos后复合
m、n、maxcos合成vec、maxcos
dis前后、dis前复合、dis后复合
u、v、mindis合成vec、mindis
```

- 五个向量列以 JSON 数组文本保存，可用 `json.loads()` 读取。词形与类别为文本，计算结果为双精度数值。零向量导致指标无法计算时，相应计算列为 `NULL`。
- `三词直接收录` 为 1 表示三个词形的 `fastText.get_word_id()` 均不小于 0。为 0 表示至少一词未直接收录，fastText 仍可能通过字符子词生成向量。
- `cos前后`、`cos前复合`、`cos后复合` 依次比较前项与后项、前项与整体、后项与整体。`dis` 开头的三列计算相同词对的欧氏距离。欧氏距离保留原始向量尺度。

#### 最优系数与局部更新

余弦最优化将两个原始构成向量并为两列，用 `numpy.linalg.lstsq` 求得最优方向的一组代表系数。无需初始值，`m`、`n` 的符号、大小及总和均可自由变化。两列线性无关且投影非零时，有向系数比唯一。两系数同时乘以相同正数，`maxcos` 保持不变。辅助距离模型的 `u`、`v` 各自限定在 `[-5, 5]`。

论文中的「複合動詞」「前項動詞」「後項動詞」表示词形。代码中的 `vec_复合动词`、`vec_前项`、`vec_后项` 对应词义标记 `VV_sem`、`V_sem前项`、`V_sem后项`。三者依次读取数据库的 `vec复合`、`vec前项`、`vec后项` 列。图表将下划线之后的文字排作下标，向量用黑色粗斜体，分量只用斜体，词义用正体加粗。

`vec_合成(α,β) = α × vec_前项 + β × vec_后项`。预设系数比写作 `α:β`，逐词最大化余弦后使用 `m:n`，最小化欧氏距离后使用 `u:v`。两种合成向量依次保存在 `maxcos合成vec`、`mindis合成vec`。文件名、数据库和原始词形字段沿用原名称。

若已保存原始向量，可按需要选择下面一条命令，只在指定数据库的一个事务内更新 `m`、`n`、`maxcos合成vec`、`maxcos`。更新其中一个数据库不会同步修改另一个。

- SQLite 用 `python3 xlsx2db2compute.py --refresh-cosine sqlite`。
- PostgreSQL 用 `python3 xlsx2db2compute.py --refresh-cosine postgres`。

### 第二步：独立运行所需的可视化

**按论文图号重绘 SVG**

若更新过词向量或词表，先运行第一条命令刷新 PCA 坐标和聚类结果。若已有与当前数据库匹配的 PCA 页面，直接执行第二条命令即可重绘第 5.2 节的五幅图。

```bash
python3 visualization/vec-pca/main.py
python3 visualization/thesis-figures/main.py --chapter5
```

如需重绘第四章、第五章和各交互页面对应的静态预览图，运行下列命令。图 5-6A、5-6B 由独立脚本生成，保存在 [continuity](visualization/continuity/)，其余论文图保存在 [thesis-figures](visualization/thesis-figures/)。

```bash
python3 visualization/thesis-figures/main.py
python3 visualization/continuity/main.py
```

**样本范围**

| 词项范围 | 词数 | 用途 |
|---|---:|---|
| 全部复合动词 | 2,742 | 图 4-1，整体向量交互图的「全語」 |
| 具备有效合成指标 | 2,723 | 四个合成指标交互图的「全語」，排除 19 个构成动词向量为零的词项 |
| 三词均直接收录 | 1,396 | 图 5-1、图 5-2、图 5-6A，交互图的默认样本 |
| 三词均直接收录且语构造唯一明确 | 1,379 | 图 5-3 至图 5-5、图 5-6B，VV 792、Vs 402、pV 95、V（一語化）90 |

#### 4.2　事前設定パラメータによる統計的検証

- [图 4-1　全词表的 PCA 投影与收录状态](visualization/thesis-figures/fig4-1.svg) 对照 100 维空间中的两簇与复合动词整体的词表收录状态。此处只检查整体词形，和第五章的三词收录条件不同。
- [图 4-2　九组预设参数下的平均余弦相似度](visualization/thesis-figures/fig4-2.svg) 对照四类明确的全体有效样本（2,692 项）和收录子集（1,379 项）。纵轴采用各预设条件下的平均余弦相似度。

#### 5.2.1　分布意味空間の可視化

[图 5-1　复合动词整体向量的 PCA 投影](visualization/thesis-figures/fig5-1.svg)（[交互图](visualization/vec-pca/vector-cluster-pca.html)）

```bash
python3 visualization/vec-pca/main.py
```

脚本以 `vec复合` 为输入，将各词向量单位化，在原始 100 维空间中运行 K-means，用二维 PCA 坐标展示聚类结果。A、B 使用同一组坐标，分别按簇和语构造着色。`maxcos` 仅供查看词项时参考。

- 「三語とも収録」「一語以上未収録」「全語」分别包含 1,396、1,346、2,742 项。三个集合分别计算 PCA 和聚类，跨集合的坐标与簇号不能直接对应。
- 每个集合比较 K = 2 至 8。每个 K 从 10 组固定种子的初始解中保留惯性最小者，再按固定抽样的余弦距离轮廓系数选择默认 K，抽样上限为 600 词。图 5-1 采用探索性的 K = 2，第 5.4 节另用 K = 4 做分类比较。
- 左图支持搜索、缩放、平移、点选以及切换 K、着色和筛选条件。右侧列出所选词项、当前簇的词数和 100 维空间中余弦相似度最高的七个近邻。二维投影仅显示部分变异。

#### 5.2.2　意味合成指標空間の可視化

[图 5-2　意义合成指标总图](visualization/thesis-figures/fig5-2.svg) 的 A、B 面板展示余弦相似度和最优系数方向，C、D 面板补充欧氏距离。下列四个脚本各自只读 `fastcomp.db`，生成对应的交互页面。可按需单独运行。

| 面板 | 从项目根目录执行 | 交互页面 |
|---|---|---|
| 5-2A 前后项与整体的余弦相似度 | `python3 visualization/cos-v1v2v/main.py` | [cos-v1v2v.html](visualization/cos-v1v2v/cos-v1v2v.html) |
| 5-2B 系数方向角与语义合成度 | `python3 visualization/maxcos-mn/main.py` | [mn.html](visualization/maxcos-mn/mn.html) |
| 5-2C 前后项与整体的欧氏距离 | `python3 visualization/distance-v1v2v/main.py` | [distance-v1v2v.html](visualization/distance-v1v2v/distance-v1v2v.html) |
| 5-2D 最小距离对应的系数 | `python3 visualization/mindis-uv/main.py` | [uv.html](visualization/mindis-uv/uv.html) |

##### 图 5-2A　余弦相似度

横轴为 `cos〈vec_复合动词, vec_前项〉`，纵轴为 `cos〈vec_复合动词, vec_后项〉`。左图的「点の色」可在 `maxcos` 连续色与语构造分类色之间切换。右图依次显示前项与整体（橙）、后项与整体（绿）、前后项之间（紫）及最优合成向量与整体（浅蓝）的余弦相似度。负值保留原值。

##### 图 5-2B　系数方向角与 maxcos

默认横轴为 `θ = atan2(n, m)`（度），纵轴为 `maxcos`。两系数均为正时，45° 左侧表示 `m > n`，右侧表示 `n > m`。可切换到原始 m、n 坐标查看代表解的尺度。右侧显示系数、比例、方向角和 `maxcos`。系数不能直接换算成意义贡献百分比。

##### 图 5-2C　欧氏距离

横轴为 `S(vec_复合动词, vec_前项)`，纵轴为 `S(vec_复合动词, vec_后项)`。对角线表示两项距离相等。右图按 A 的词对顺序展示 `dis前复合`、`dis后复合`、`dis前后` 和 `mindis`。距离越小，向量越接近。坐标轴和筛选范围按原始距离设置，保留大于 1 的数值。

##### 图 5-2D　最小距离与 u、v

横轴为前项系数 `u`，纵轴为后项系数 `v`，颜色表示 `mindis`。选择「中心部」可放大查看系数分布的第 1 至第 99 百分位附近。右图保留负系数，明细表单列 `mindis`。欧氏距离受向量模长影响，跨词比较时应结合具体用法。

##### [图 5-3　各类语构造的余弦相似度分布](visualization/thesis-figures/fig5-3.svg)

按 VV、Vs、pV、V（一語化）的顺序将图 5-2A 拆成四个同尺度面板。运行余弦交互脚本还会在原目录生成[独立分组图](visualization/cos-v1v2v/cos-v1v2v-by-category.svg)。论文版与独立版采用相同的四类样本，均不受交互页面临时筛选的影响。

##### [图 5-4　各类语构造的系数方向角与语义合成度](visualization/thesis-figures/fig5-4.svg)

按图 5-3 的类别顺序展开图 5-2B。四个面板统一角度和纵轴范围，保留 97 个系数异号的词项。灰色区域对应 θ 小于 0° 或大于 90°。运行 `python3 visualization/thesis-figures/main.py --chapter5` 即可生成此图。

##### [图 5-5　各类语构造的 maxcos 箱形图](visualization/thesis-figures/fig5-5.svg)

对图 5-4 的纵轴按组汇总。箱体表示第 1 至第 3 四分位数，粗线为中位数，须止于 1.5 倍四分位距规则内最远的观测值，空心圆为离群点。仅需[独立箱形图](visualization/maxcos-boxplot/maxcos-boxplot.svg)时运行下列命令。

```bash
python3 visualization/maxcos-boxplot/main.py
```

#### 5.3　意味合成度の連続性

[图 5-6A　总体频数分布（SVG）](visualization/continuity/maxcos-sturges.svg) · [图 5-6B　四类语构造的频数分布（SVG）](visualization/continuity/maxcos-sturges-by-category.svg) · [交互直方图与频数表](visualization/continuity/maxcos-sturges.html) · [生成脚本](visualization/continuity/main.py)

```bash
python3 visualization/continuity/main.py
```

脚本只读 `fastcomp.db`，取三词均直接收录的全部 1,396 项。按斯特吉斯公式 `k = ceil(1 + log₂ n)` 得 12 组，在未舍入的最小值与最大值之间等宽划分。左闭右开，末组包含最大值。切换语构造时保持组界不变，17 个多标签词在「複数の語構造」中单列，每词仅计一次。

运行时，终端会显示各组频数、最高频组的前后项近接性、按原始 `maxcos` 升序排列时的中位词项及最大相邻差。另列两端各去掉约 5% 后的最大相邻差，供核对第 5.3 节。图表、描述统计和正态性检验始终使用各自范围内的全部词项。

- 「度数」显示词数。「相対度数」以筛选后的词数为分母，纵轴采用各类共用的百分比刻度。点选柱或表格行，再展开「該当語を表示」，可以查看具体词项、两项与整体的余弦值以及 maxcos。
- 可按筛选结果导出 SVG 和 CSV。CSV 保留原始组界，比例列以 0 至 1 的小数表示。点击「四類型を比較」可查看并下载图 5-6B。
- 两幅论文用图均以草绿色标出最高频组，虚线表示均值，实线表示中位数。图 5-6B 仅纳入 1,379 个单一语构造词项，四个面板沿用图 5-6A 的组界。纵轴按各类词数分别设置刻度，跨类比较占比时可在交互图选择「相対度数」。
- 虚线根据当前词项的均值和样本标准差绘制，用于直观对照。展开「階級の決め方と正規性の検定」可查看逐词原始值的 Shapiro–Wilk 检验。分类检验未经多重比较校正，词项也可能共享构成动词，结果仅供探索。正态性和是否存在清晰的高低分界是两个问题。

#### 5.6　線形意味合成モデルの限界と複合動詞の意味形成

[图 5-7](visualization/thesis-figures/composition-internal.svg) 用 `VV_sem = G(V_sem前项, V_sem后项, T)` 表示义项选择或引申时可能用到的信息。[图 5-8](visualization/thesis-figures/composition-external.svg) 用 `VV_sem = G(V_sem前项, V_sem后项) + L` 表示复合动词整体特有的词汇意义。T、L 是解释词例时提出的假说，计算脚本不对它们赋值。

### 交互图的筛选和预览

六个交互页面均内嵌数据，可离线打开。每个交互目录中的 `main.py` 读取本目录的 `template.html`，默认在同一目录写入 HTML。更新数据库后，重新运行需要刷新的页面脚本。

- 四个合成指标页面均支持缩放、平移、点选及重叠点选择。右侧最多同时比较三个词项，选中第四个词项时替换最早选中的词项。
- 「語彙表収録」可切换三词收录、至少一词未收录和全体。A、B 页按 `maxcos` 筛选，C、D 页按 `mindis` 筛选。缩放改变视野，筛选改变参与展示的词项集合。
- 在余弦相似度页面同时选择「三語とも収録」和「四類型のみ」，即可查看图 5-3 的 1,379 项。VV 为蓝色，Vs 为橙色，pV 为绿色，V（一語化）为紫色，其他标签为灰色。

若需另选输入数据库，可给交互脚本传入 `--database`。5.3 的脚本固定输出到自身目录。其他交互脚本还可以使用 `--output` 指定输出路径。例如将当前数据库的余弦图输出到临时目录。

```bash
python3 visualization/cos-v1v2v/main.py --database fastcomp.db --output /tmp/cos-v1v2v.html
```

如需通过本机 HTTP 预览，在项目根目录运行以下命令，然后打开 [预览目录](http://127.0.0.1:8765/) 选择页面。

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory visualization
```



## 关于统计检验的说明

| 论文章节 | 从项目根目录执行 | 结果 |
|---|---|---|
| 4.2 收录状态与基线差异 | `python3 anova/ch4_2/ch4_2_fasttext_coverage.py` | [收录诊断](anova/ch4_2/coverage/results.md) |
| 4.2 语构造 × 预设参数 | `python3 anova/ch4_2/ch4_2_mixed_anova.py` | [混合设计方差分析](anova/ch4_2/results.md) |
| 5.4 先验分类与四簇聚类的一致性 | `python3 anova/ch5_3/ch5_3_category_cluster_agreement.py` | [ARI、AMI、置换检验及列联表](anova/ch5_3/results.md) |

第 4.2 节的因变量为九组预设参数各自对应的余弦相似度。脚本同时分析 1,379 项主样本与 2,692 项对照样本，结果写入 `anova/ch4_2/`，默认保留原有的 `fastcomp_anova.db`。第 4.3 节逐词求得的 `maxcos` 用于后续分析。样本划分、统计方法和结果解释见[统计说明](anova/README.md)。
