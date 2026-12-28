# StudentC-TF4 实验分析与局限

**以 WER 为主时，优先复验 TF4 特征蒸馏组 C。** 第 30 轮 CTC Viterbi 下，C 的 WER 为 8.613%，比真实标签基线 A 低 2.304 个百分点，相对下降 21.1%。联合蒸馏组 D 的 CER 最低（5.192%）。两项排名来自单次训练，尚未验证跨种子稳定性。

**读图约定**　消融图中的 D 是历史 StudentC-TF4 联合蒸馏模型。其余旧图中的 D 指 Student-D 架构尝试。P0、P1 中标为 TF4 的诊断沿用历史联合蒸馏模型，不能直接归给新组 C。

[模型与评估范围](#part1) · [TF4 蒸馏消融](#part2) · [输出与可信度](#part3) · [表示、适配与部署](#part4) · [结论与实验不足](#part5) · [复现索引](#repro)

<a id="part1"></a>

## 01　模型与评估范围

### 架构与监督来源

#### Data

Teacher经过外部预训练和GRID训练。两款学生模型均使用GRID和Lombard GRID训练。StudentC-TF4从Teacher学习三类信息，分别是逐帧的CTC输出分布、给定前文时的下一字符分布和第12层编码特征。由于架构和训练条件同时变化，模型间的性能差距不能单独归因于某个模块或某项蒸馏损失。[训练设置](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/README.md) · [蒸馏实现](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/train_tf4.py#L559-L563)

#### Illustration

| 比较项 | Teacher | StudentC-TF4 | Student-D |
| --- | --- | --- | --- |
| 视觉前端 | 3D卷积、ResNet-18 | 轻量3D卷积、残差CNN、空间注意力池化 | 3D卷积、残差CNN、多区域池化 |
| 时序编码器 | 12层Conformer | 4层膨胀时序卷积和4层Transformer | 8层Conformer，每两层为一组，组内共享部分参数 |
| 注意力解码器 | 6层 | 2层 | 2层 |
| 推理参数量（百万） | 52.495 | 3.152 | 3.168 |

#### Analysis

Teacher在每层Conformer中结合卷积和自注意力。StudentC-TF4先用深度可分离时序卷积提取不同时间尺度的唇部运动特征，再由Transformer整合整段视频的信息。Student-D保留了Conformer结构，通过复用注意力和前馈网络等模块的参数，将推理参数量控制在与StudentC-TF4相近的水平。[Teacher配置](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/GRID_V_WER4.8/model.json) · [StudentC-TF4架构](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4.py#L84-L181) · [Student-D架构](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/student_d.py#L449-L624)

### 模型压缩与测试口径

#### Data

- 全集为 s1、s2、s20、s22 各 1,000 句。表示分析按人和字母各抽 20 句，共 2,000 句。解码、校准、扰动及适配查询按同一分层各取 4 句，共 400 句。三个集合有重叠，不能视为独立复现。
- 400 句干净输入基准为 WER 8.58%、CER 4.93%。使用 75 帧 ROI，缓存推理为 Teacher FP16、TF4 BF16。除另行注明，百分比变化用百分点 pp。固定六槽语法下按位置比较词，通用解码按编辑距离评分。

#### Illustration

|完整测试集|推理参数 M|WER|CER（去空格）|最差说话人 WER|
|---|---:|---:|---:|---:|
|Teacher|52.495|5.108%|2.944%|10.00%|
|**StudentC-TF4**|**3.152**|**9.000%**|**5.198%**|**14.75%**|
|Student-D（架构尝试）|3.168|8.500%|5.041%|15.07%|

#### Analysis

[完整结果](predictions.csv) · [模块参数](p0/student_modules.csv)。Student-D 平均 WER 低 0.50 个百分点，但最差说话人表现略差。下文围绕 TF4 展开，图表保留已有 Student-D 对照。 历史 TF4 的推理参数约为 Teacher 的 6%，四组消融保持同一推理架构。

### 训练汇总与统一复测

#### Data

三种模型均使用88×88的灰度嘴部图像，在s1、s2、s20和s22四位未见说话人的视频上进行零样本评估。每人1,000条视频，共4,000条。两款学生模型均采用第30轮原始权重。词错误率（WER）为累计词级编辑距离除以参考词总数。字符错误率（CER）按字符计算，忽略空格。[测试清单](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/data/tf4/grid_test.jsonl) · [评分实现](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4_utils.py#L32-L43)

下表根据[模型对比表](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/docs/comparison.csv)计算相同解码方式下的错误率差值（StudentC-TF4减Teacher）。

#### Illustration

![三种模型在注意力贪心和CTC Viterbi解码下的词错误率与字符错误率](../docs/grid_model_comparison.png)

| 解码方式 | WER差值（百分点） | CER差值（百分点） |
| --- | ---: | ---: |
| 注意力贪心 | 4.175 | 2.377 |
| CTC Viterbi | 3.884 | 2.248 |

#### Analysis

两种解码方式下，Teacher的错误率均最低，Student-D次之。采用带GRID语法约束的CTC Viterbi时，StudentC-TF4与Teacher的WER差距比注意力贪心时小0.291个百分点。

参数量取自[原始对比表](../docs/comparison.csv)。统一复测的 GPU 推理按长度分批，batch 16，Teacher 使用 FP16，学生用 BF16，解码前转 FP32。TF4 错 2,160 词，比训练汇总多 2 词（0.0083 个百分点），差异原因尚未确定。统一复测部分按[本轮逐句结果](predictions.csv)计算。

### 历史 TF4 权重与翻转增强

#### Data

实验采用StudentC-TF4第30轮的原始权重和指数移动平均（EMA）权重。每组对照固定权重、测试视频和解码器，只改变是否启用水平翻转增强（TTA）。启用后，模型分别处理原图和翻转图。CTC分支逐帧平均两次输出的概率，注意力分支在束搜索的每一步平均字符概率。[评估代码](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/train_tf4.py#L199-L229) · [束搜索实现](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4_utils.py#L191-L249)

#### Illustration

| 解码方式 | 权重版本 | 原图WER | 增强后WER | WER降幅（百分点） | 净减少的错词数 |
| --- | --- | ---: | ---: | ---: | ---: |
| CTC Viterbi | 原始 | 8.992% | 8.912% | 0.080 | 19 |
| 注意力束搜索（束宽5） | 原始 | 9.183% | 9.021% | 0.162 | 39 |
| CTC Viterbi | EMA | 9.721% | 9.504% | 0.217 | 52 |
| 注意力束搜索（束宽5） | EMA | 9.762% | 9.617% | 0.145 | 35 |

![原始权重与EMA权重在启用水平翻转增强前后的识别误差](../docs/grid_inference_ablation.png)

#### Analysis

四组对照中，翻转增强使WER降低0.080至0.217个百分点。采用CTC Viterbi时，原始权重的WER和CER均低于EMA权重。EMA版本在评估前还重新估计了批归一化统计量，因此两种权重的差距包含这项处理的影响。[权重评估流程](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/train_tf4.py#L638-L665) · [第30轮结果](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/tf4/summary.csv)

### Teacher 编码器从头训练与模块预算

#### Data

数据来自 [Teacher 架构单模块压缩](p0/teacher_modules.csv) 和 [初代 Student 交叉消融](p0/student_modules.csv)，对应 exp_d_visual_temporal_ablation 与 exp_student_cross_ablation 的原始 summary.csv。[效率表](p0/efficiency.csv)按各自实验组的参数量与 Viterbi WER 标注 Pareto 前沿。错词数按 24,000 词和 4,000 个字母反推取整，并验证六个位置总和。

两组均为旧版 64 像素 ROI，官方 28,870 条训练与 4,000 条测试，CTC KD 权重 0.2、温度 2。V/T 数字是相对 Teacher 对应模块的目标参数百分比，桥接投影也随宽度改变。

此处的 Baseline 只使用 GRID 训练视频，编码器随机初始化，但仍使用预训练 Teacher 的离线软目标。它不是纯标签监督，也不是完整 52.495M Teacher。

#### Illustration

![模块消融](p0/scaling.png)

|配置|参数 M|WER %|CER %|字母准确率 %|
|---|---:|---:|---:|---:|
|完整编码器|43.001|12.704|8.664|66.50|
|T50|26.989|12.637|8.823|67.55|
|T20|17.448|12.683|8.608|66.90|
|T10|14.368|13.067|8.555|62.88|

#### Analysis

- Teacher 架构从头训练 15 轮，不含注意力解码器。Baseline 43.001M、WER 12.704%。保留完整视觉和约 20% 时序容量的 T20 为 17.448M、12.683%，节省约 59.4% 参数。T10 的 CER 最低（8.555%），但字母准确率由 66.50% 降至 62.88%。不能套用到外部预训练 Teacher 的 5.108%。
- 初代 CNN + TCN 训练 20 轮。T10 到 T50 在 V10 下使 WER 上升 0.233 个百分点，在 V50 下下降 1.017 个百分点。观察到的收益依赖另一模块宽度。V10_T10 到 V50_T50 从 4.714M 增至 23.433M，只少错 56 词，字母反而多错 20 次。低参数预算下优先考虑 V10_T10。
- 历史汇总没有重复训练种子或逐句配对数据，不能对这些小差异套用第一节的置信区间。

<a id="part2"></a>

## 02　TF4 蒸馏消融

### 四组训练配方与逐人结果

#### Data

[消融原始表](audit/ablation_comparison.csv)包含每组第 10、15、22、30 轮及第 30 轮 EMA。A/B/C 为本次新训练，D 为历史 StudentC-TF4 联合蒸馏模型，与架构 Student-D 无关。固定第 30 轮普通权重、CTC Viterbi、不翻转。四人共 4,000 句。下表均为百分数。

A 同时使用 Attention CE 与 CTC 真实标签监督。B/D 将 Attention 项改为 50% CE 与 50% KL，CTC 项改为 70% CTC 与 30% KD。C/D 另加 0.5 倍特征损失（余弦距离加 0.5 倍 Smooth L1）。外层 Attention、CTC 系数分别为 0.5、0.3。因硬标签权重随输出蒸馏变化，比较衡量整套损失配方。

#### Illustration

|组别|WER|CER|字母准确率|介词准确率|s1 WER|s2|s20|s22|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A 真实标签|10.917|6.825|65.800|85.000|16.33|12.15|7.97|7.22|
|B 加输出蒸馏|9.346|5.335|67.775|85.700|14.25|12.37|6.08|4.68|
|C 加特征蒸馏|**8.613**|5.394|**73.750**|85.825|**13.67**|**9.35**|6.35|5.08|
|D 两者均加（历史）|8.992|**5.192**|69.250|**86.475**|14.70|10.13|6.12|5.02|

![训练进度与逐人结果](audit/tf4_ablation.png)

#### Analysis

第 30 轮，B、C、D 的 WER 与 CER 都低于 A。C 在四位说话人上均优于 A，但只在 s1、s2 上优于 D。第 15 轮 C 的 WER 为 10.975%，高于第 10 轮的 10.387%，检查点间并非单调改善。历史 D 的 8.992% 来自原训练汇总，第 01 节的 9.000% 来自另一次统一复测。消融差值统一使用前者。

### 边际收益与交互

#### Data

差值取加入监督后的错误率减去加入前的错误率，负值表示改善。以 A 为基线，交互差为 (D−C)−(B−A)。

#### Illustration

|增加监督项|WER 变化 pp|CER 变化 pp|
|---|---:|---:|
|A → B 输出|−1.571|−1.490|
|A → C 特征|−2.304|−1.431|
|B → D 特征|−0.354|−0.143|
|C → D 输出|+0.379|−0.202|

#### Analysis

用表中舍入值计算，交互差 D−B−C+A 为 WER +1.950 pp、CER +1.288 pp，联合改善小于两项单独改善之和。当前证据不能区分收益重叠、损失权重变化和训练波动。

C 比 D 的字母准确率高 4.50 pp，约多识别对 180 个字母。每句六词，折合整体 WER 优势 0.75 pp。实际优势为 0.379 pp，说明其他槽位合计抵消约 0.371 pp。字母词只有一个字符，其他词可能产生多个字符编辑。没有逐句编辑记录，无法精确归因 CER 差距。

### 解码方式是否改变排名

#### Data

同一批第 30 轮非 EMA 权重，比较六种解码的 WER（%）。TTA 表示测试时增强。

#### Illustration

|解码方式|A|B|C|D|
|---|---:|---:|---:|---:|
|Attention Greedy|10.800|9.525|8.604|9.175|
|Attention Beam 5|10.796|9.504|8.604|9.183|
|Attention TTA Beam 5|10.529|9.642|8.458|9.021|
|CTC Viterbi|10.917|9.346|8.613|8.992|
|CTC TTA|10.613|9.604|8.438|8.912|
|Hybrid TTA|10.542|9.625|8.383|8.929|

#### Analysis

第 30 轮六种解码的 WER 均由 C 领先，Hybrid TTA 为 8.383%。CTC TTA 下 C 的 CER 5.162% 也略低于 D 的 5.191%，CER 排序依赖解码方式。六种解码的结果来自相同模型与样本，不能视为六次独立训练。

<a id="part3"></a>

## 03　输出与可信度

### 错词分布与模型互补性

#### Data

本节比较第30轮原始权重在未使用翻转增强时的表现。GRID指令每句6个词，第4个词是字母。StudentC-TF4采用CTC Viterbi时，字母占全部错词的57.0%（1,230／2,158）。采用注意力贪心时，这一比例为57.5%（1,267／2,202）。

图中四组预测均符合GRID六词格式，各位置的词表互不重叠，因此词级编辑距离等于对应位置的错词数。总错词数按24,000×WER反推，字母错词数按4,000×（1−字母准确率）反推，均取最接近的整数。净减少量按两组错词数相减计算。[训练词表来源](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/data/tf4/grid_train.jsonl) · [词位评分](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4_utils.py#L387-L414)

#### Illustration

![StudentC-TF4与Student-D在字母位置和其余五个位置的错词数](../docs/grid_word_errors.png)

#### Analysis

注意力贪心解码时，Student-D比StudentC-TF4少错131个词，其中字母少错124个。CTC Viterbi解码时，Student-D少错118个字母，其余五个位置的错词总数相同。[StudentC-TF4评估记录](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/tf4/summary.csv) · [Student-D评估记录](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/student_d/summary.csv)

### 统一复测的错误重叠

#### Data

在 [4,000 条配对预测](predictions.csv) 上逐词对照 Teacher，统计 24,000 个词。

#### Illustration

| 学生 | 都正确 | 仅学生错 | 仅 Teacher 错 | 都错 | 都错且输出相同 |
|---|---:|---:|---:|---:|---:|
| TF4 | 21,483 | 1,291 | 357 | 869 | 680 |
| D | 21,625 | 1,149 | 335 | 891 | 715 |

![单词错误重叠](overlap.png)

#### Analysis

最后一列包含在倒数第二列中。TF4 与 D 的错误中分别有 40.23% 和 43.68% 同时被 Teacher 识错。TF4 还有 1,291 个 Teacher 能识对的错词，其中 730 个是字母。共同错误不能证明蒸馏造成了错误传递，需要同架构的无蒸馏对照。[详细计数](overlap.csv)

### 字母混淆与说话人差异

#### Data

行是真值，列是预测。按每行样本总数归一化，隐藏正确对角线，色阶在 25% 封顶。完整计数见 [Teacher](Teacher_counts.csv)、[TF4](TF4_counts.csv)、[D](D_counts.csv)，各自的 *_recall.csv 保留支持数和召回率。

#### Illustration

![25 类字母混淆](confusion.png)

![分说话人 WER 与字母错误率](speakers.png)

#### Analysis

三者最常见的错误都是 P → B，分别有 77、89、86 次。TF4 在 160 个 P 上召回率仅 44.38%。D 比 TF4 少错 120 词，其中字母少错 119 个。D 仍有局部退化，例如 D → C 从 58 次升至 71 次。以上为混淆计数，尚未验证其发音机制。

三者在 s1 上 WER 最高。D 在 s1 上比 TF4 多错 19 个词，其他三人均改善。TF4 在 s2 上字母错误率最高（51.6%），整句的总体 WER 却低于 s1。只看平均 WER 会遗漏这一差别。四人样本不能代表全部真实用户。[逐人指标](speaker.csv)

### 配对统计

#### Data

[逐槽计数与区间](audit/paired.csv)。按说话人分层，对同一句的两个预测成对重采样 10,000 次。TF4 相对 Teacher 的 WER 差为 +3.89 pp，95% 百分位区间 [3.57, 4.21]。按整句是否完全正确做双侧精确 McNemar 检验，p < 0.001。该检验针对整句错误，区间针对词错误。逐槽检验为探索性，未做多重比较校正。

#### Illustration

|词槽|Teacher 错|TF4 错|净增|错误率差 pp|
|---|---:|---:|---:|---:|
|Command|9|39|30|0.75|
|Color|123|197|74|1.85|
|Preposition|415|542|127|3.18|
|Letter|638|1231|593|14.83|
|Digit|18|86|68|1.70|
|Adverb|23|65|42|1.05|

#### Analysis

字母有 730 次 Teacher 对而 TF4 错，另有 137 次反向情况。593/934 是净差占比，字母在 TF4 自身全部错误中占 1231/2160 = 57.0%。类别数量与视觉相似性仍有混杂。 这些计数针对历史 TF4，尚无新组 C 同口径的逐句配对检验。

### 三模型配对区间与理想选择下界

#### Data

按说话人分层，每人有放回抽取 1,000 句，保留三个模型对同一句的配对关系。利用每句错词差值的经验分布等价抽样 20,000 次，种子 42，取百分位区间。固定 GRID 互斥六词槽，逐位置计数与编辑距离一致。

[逐组合表](p0/oracle.csv)。逐句选择真实错词最少的输出，或逐位置选择任意一个正确词。二者均需要参考答案，仅表示在给定候选集合下的理想错误率下界。

本节沿用早期 20,000 次抽样，上一节逐槽分析使用 10,000 次。

#### Illustration

| WER 差值 | 百分点 | 95% 区间 |
|---|---:|---:|
| TF4 − Teacher | 3.892 | [3.583, 4.208] |
| D − Teacher | 3.392 | [3.096, 3.683] |
| D − TF4 | −0.500 | [−0.775, −0.229] |

![配对区间与理想选择](p0/paired.png)

| 组合 | 逐句 WER | 逐词 WER |
|---|---:|---:|
| TF4 + D | 6.700% | 6.538% |
| Teacher + TF4 | 3.967% | 3.621% |
| Teacher + D | 4.008% | 3.713% |
| 全部 | 3.567% | 3.208% |

#### Analysis

[逐对结果](p0/paired.csv)还给出整句是否完全正确的双侧精确 McNemar 检验。仅 TF4 整句出错 390 句，仅 D 出错 292 句，未校正 p=0.000199。该检验针对整句正确率。每次去掉一位说话人后，D 的 WER 仍低 0.322–0.772 个百分点。但单看 s1，D 反而较差。区间只描述四位固定说话人的句子抽样波动，不涵盖训练种子或新说话人的变异。

D 单独为 8.5%。两个学生逐词选择最多挽回 471 个 D 错词，其中 157 个为字母。逐句选择已覆盖大部分理论空间，改为逐词再少 39 个错词。没有实测可部署路由器。

### 解码贡献

#### Data

历史 TF4 的 400 句子集。下图另汇总本节的字母排序、校准及早期小模型结果。

#### Illustration

|[解码](audit/decode.csv)|Greedy|Prefix Beam|词典 Beam|GRID Viterbi|
|---|---:|---:|---:|---:|
|TF4 WER|9.63%|9.50%|8.71%|8.58%|
|TF4 CER|5.25%|5.21%|5.04%|4.93%|

![解码、排序、校准与历史蒸馏](audit/output.png)

#### Analysis

相同 logits 上，Greedy 到 GRID 改善 1.04 pp。Beam 宽 10，每帧扩展前 8 个非空类别，词典来自训练集。词典 Beam 到 GRID 同时改变路径评分与语法，不能把差值全部解释为位置约束。

### 帧分布

#### Data

[30,000 帧](audit/divergence.csv)，按 Teacher 最大概率类别分组，散度和熵单位为 nat。

#### Illustration

|帧|数量|KL（Teacher 到 TF4）|JS|TF4 熵|
|---|---:|---:|---:|---:|
|全部|30000|0.321|0.052|0.104|
|blank|14573|0.119|0.020|0.041|
|非 blank|15427|0.512|0.083|0.163|

#### Analysis

Teacher 平均熵为 0.058。非 blank 帧 KL 约为 blank 的 4.3 倍，时间错位也能放大同帧 KL，不能单凭散度解释蒸馏效果。

### 字母候选

#### Data

[400 个字母的边缘后验排名](audit/rank.csv)，覆盖率单位为 %。

#### Illustration

|模型|Top-1|Top-3|Top-5|
|---|---:|---:|---:|
|Teacher|86.25|97.00|98.00|
|TF4|70.00|91.75|95.50|

#### Analysis

400 句中有 87 个正确字母排在第 2 或第 3。Top-3 是候选覆盖率，实际选择仍需额外证据。边缘后验对合法路径求和，和 Viterbi 最优单路径的字母准确率 70.25% 略有不同。

### Viterbi 所选词的可信度

#### Data

在 400 句上以 Viterbi 所选词的边缘后验衡量置信度。下一节改用最大边缘后验词，原始 ECE 因此略有差异。

#### Illustration

|模型|干净 WER / CER (%)|平均词置信度 (%)|词 ECE (百分点)|字母准确率 / 置信度 (%)|
|---|---:|---:|---:|---:|
|Teacher|4.54 / 2.64|98.81|3.39|86.00 / 94.62|
|TF4|8.58 / 4.93|98.33|6.92|70.25 / 93.34|
|D|8.25 / 4.67|98.58|6.83|71.50 / 94.93|

![词级可靠性与风险覆盖率](p1/calibration.png)

#### Analysis

在语法图上对合法路径求概率和。给每个词的入口加一个分数，对总对数概率求导得到该词的边缘后验，因为路径每个槽只选一个词。取 Viterbi 所选词的后验作为置信度。ECE 按 10 个等宽区间加权平均准确率与置信度的绝对差。右图按置信度从高到低保留词，横轴为保留比例。两种学生均能筛出部分高风险词，但字母置信度高估约 23 个百分点。低样本区间见 [分箱计数](p1/bins.csv)。未在测试集拟合校准参数。

### 后验温度校准

#### Data

对词槽边缘概率取 1/T 次幂再归一化，按最大后验词评估。每折用另三人的 NLL 选温度（0.5 到 8，步长 0.1），留一人评分，ECE 用 10 个等宽箱。[各折温度](audit/temps.csv)。

#### Illustration

|[方案](audit/calibration.csv)|ECE pp|NLL|Brier|保留 80% 词的错误率|
|---|---:|---:|---:|---:|
|原始|6.96|0.678|0.155|1.93%|
|全局|3.58|0.345|0.136|2.08%|
|分词槽|1.63|0.304|0.131|2.03%|

#### Analysis

分槽校准改善概率质量，但没有降低固定覆盖率风险，也不会改变槽内排序。这是测试面板内部交叉拟合，缺少单独校准集和最终盲测，不宜直接决定自动标注阈值。

### 历史训练轨迹与双教师对照

#### Data

[kd.csv](p0/kd.csv) 保留 exp_phase1_student_c_tf2_dual_teacher、exp_phase1_student_c_tf2_triple_kd、exp_phase1_student_c_triple_kd 的 summary.csv 第 40 轮非 EMA 记录。统一旧 64 像素评估和零样本口径。

#### Illustration

![训练收敛和权重对照](kd.png)

![历史记录](p0/kd.png)

| 配置 | Attention Greedy | CTC Viterbi | CTC TTA | Hybrid TTA |
|---|---:|---:|---:|---:|
| TF2 双教师 | 11.162 | 11.354 | 11.333 | 11.054 |
| TF2 单教师三项 KD | 11.500 | 11.488 | 11.208 | 11.179 |
| TF4 单教师三项 KD | 10.667 | 10.554 | 10.329 | 10.383 |

#### Analysis

- [早期 30 轮日志](history.csv)来自 trainingresult/results/checkpoint_metrics.csv。7,887 条训练样本上，第 5 轮 KD 的 WER 为 21.70%，纯 CTC 为 37.95%。到第 30 轮分别为 3.11% 和 2.70%。4,000 句测试上分别为 80.95% 和 71.40%。早期训练集收敛更快没有转化成测试优势。

单位为 WER %。双教师描述教师数量，三项 KD 指 CTC、注意力和编码特征三个监督来源。双教师是上传权重的评估记录，不能据此确定只使用两项损失。相同 TF2 架构下，双教师在 CTC Viterbi 低 0.134 个百分点，加入 TTA 却高 0.125。TF4 同时改变了深度。旧版记录无法单独识别特征损失的作用，第 02 节在新版 TF4 上补充了直接对照。

### 历史 KD 与解码交互

#### Data

[早期 0.672M 学生](audit/interaction.csv)，1,900 句。

#### Illustration

|KD 权重|Greedy WER|语法 WER|差距|
|---|---:|---:|---:|
|0|63.29%|50.96%|12.32 pp|
|0.2|69.19%|37.47%|31.72 pp|

#### Analysis

按未舍入值计算，解码收益扩大 19.39 pp。各权重对应不同验证选中轮次。新 TF4 消融已加入无 KD 基线，组 C 在六种解码中均领先，但 Attention Greedy 与早期 CTC Greedy 的结果不能直接比较。

<a id="part4"></a>

## 04　表示、适配与部署

### 分层 CKA

#### Data

[2,000 句冻结表示](p0/cka.csv)，比较原始特征及按人中心化后的线性 CKA。

#### Illustration

![层间相似性](p0/cka.png)

#### Analysis

复用[表示实验](p0/cka.csv)。TF4 末层与 Teacher L12 的线性 CKA 为 0.870，按人中心化后 0.879。CKA 衡量样本间结构相似度，不能解释为保留 87% 知识。

### 线性探针

#### Data

身份探针按字母分折，字母探针按人分折，使用岭回归。

#### Illustration

|[冻结层](p0/probes.csv)|四人身份准确率|留一人字母准确率|
|---|---:|---:|
|TF4 视觉层|99.95%|15.20%|
|TCN|99.75%|35.05%|
|Transformer 2|99.20%|47.85%|
|Transformer 4|92.95%|66.95%|
|Teacher L12|71.55%|77.50%|

![冻结表示探针](p0/probes.png)

#### Analysis

TF4 深层内容更容易线性读出，但身份也容易读出。身份可分性不能证明模型依赖身份作预测，录制环境也可能提供身份线索。 尚需对 A、C 做同样探针才能检验特征蒸馏是否改变了身份和内容的可分性。

### 表示投影与探针协议

#### Data

每个说话人、每个字母抽取 20 条不同的 75 帧片段，共 4×25×20 条。[抽样清单](p0/selection.csv)。使用现有 88 像素 ROI，前向提取未投影的隐藏层表示，以五段各 15 帧的均值缓存。每段视频是一个观测，对五段取均值后计算线性 CKA，即中心化交叉协方差的平方 Frobenius 范数除以两个自协方差范数的乘积。下排先减去每位说话人的均值。

对冻结特征拟合 one-hot 岭回归后取最大分数，按训练折逐维标准化，平均平方损失下正则系数固定为 1。说话人探针用整段均值，按字母排序序号模 5 分折，测试字母在拟合时不可见。字母探针拼接中间 3 段的均值，用每次留出一位说话人的 4 折评估。两个任务的均衡随机基线为 25% 和 4%。[逐层与逐折准确率](p0/probes.csv)。

#### Illustration

| 最后一层 | 四人身份准确率 | 跨人字母准确率 |
|---|---:|---:|
| Teacher | 71.55% | 77.50% |
| TF4 | 92.95% | 66.95% |
| D | 91.05% | 70.65% |

![各模型末层 PCA，按说话人和字母着色](p0/pca.png)

#### Analysis

三个模型的视觉层身份准确率均为 99.95%。深层仍可读出身份，Teacher 的字母可分性最高。D 的字母探针高于 TF4 3.70 个百分点，方向与字母识别表现一致。不能从探针推断身份信息直接导致错词，也不能排除拍摄条件等混杂因素。探针不是原模型解码器。

每个模型在独立坐标系中对视频均值做 PCA。二维投影重叠并不排除高维特征线性可分。

### 发射时间与官方词边界

#### Data

以 Viterbi 预测词首尾非 blank 帧覆盖区间的中点减去 [GRID 官方词级标注](https://zenodo.org/records/3625687)中点，负值表示提前。每帧 40 ms，标注时间除以 25 转为 ms。按每人 1,000 个文件名匹配，项目 s1、s2、s20、s22 分别对应标注 s1、s2、s21、s23，并核对所选句子的六个词。

#### Illustration

![发射中点偏移与绝对误差](p1/timing.png)

#### Analysis

三个模型的字母平均都晚约 60 ms。TF4 字母正确和错误时的平均绝对偏差分别为 60.46 和 68.82 ms。Teacher 的字母准确率明显更高，但时间偏移相近。单凭平均延迟难以解释学生的错误。CTC 发射位置不能直接视为发音边界。[分组结果](p1/timing.csv)中 nan 表示该组无样本。

### 时间遮挡与发射

#### Data

在[官方标注](https://zenodo.org/records/3625687)的词中点附近，用整段平均图替换 5 帧（200 ms）。下图同时展示噪声、适配与 CPU 分解。

#### Illustration

![噪声、遮挡、适配与延迟](audit/deployment.png)

#### Analysis

按六槽顺序，[遮挡后 WER](audit/stress.csv) 为 13.92%、13.21%、17.17%、17.92%、15.50%、10.04%。字母遮挡使字母错误率从 29.75% 到 79.00%。[发射中点](p1/timing.csv)相对标注平均晚 60.43 ms，Teacher 晚 60.08 ms。平均偏移接近不能排除局部时序误差，遮挡也可能影响邻词。

### 历史联合蒸馏 TF4 的少样本适配

#### Data

冻结编码器，每次重置 CTC 头，用 AdamW（学习率 0.001，无权重衰减）做 10 步有监督 CTC。每人从查询集之外抽取 10 句，前 5 句用于 5-shot，种子 42、43、44。每次在同一 400 句上评估。[逐次记录](audit/tf4_few.csv) · [按人汇总](audit/tf4_adaptation.csv)

#### Illustration

|样本|目标 WER|目标 CER|其他人 WER|其他人 CER|
|---|---:|---:|---:|---:|
|0|8.58%|4.94%|8.58%|4.94%|
|5|8.58%|4.87%|8.87%|5.12%|
|10|8.67%|4.90%|8.95%|5.14%|

#### Analysis

此表按人和种子宏平均，CER 与按字符汇总略有差异。10-shot 对 s1、s2、s20、s22 的 WER 变化依次为 −0.39、+0.83、0、−0.11 pp。没有观察到稳定的平均 WER 改善，不建议默认回写共享权重。三次抽样只反映支持集差异。旧版 64 像素权重、不同训练方式与查询集的[适配结果](p1/transfer.csv)不能直接合并。跨人副作用也不能代替连续遗忘实验。

### 旧版个人适配的跨人影响

#### Data

使用旧版 TF4（64×64、63 帧），每人固定 64 条独立查询样本，排除支持集。每个目标人、样本量和种子（42、43、44）对应一份历史权重，共 24 份，每份复测全部四人。变化量为适配后减适配前，正值表示退化。

#### Illustration

|样本数|目标 WER 前 → 后|目标 ΔCER (百分点)|其他三人 WER 前 → 后|其他三人 ΔCER (百分点)|
|---|---:|---:|---:|---:|
|5|10.81% → 8.94%|−1.73|10.81% → 11.26%|+0.20|
|10|10.81% → 8.29%|−1.96|10.81% → 11.05%|+0.13|

![适配后相对基础模型的 WER 变化](p1/transfer.png)

#### Analysis

10-shot 适配 s1 时本人 WER 降低 3.13 个百分点，其他人上升 2.14 个百分点。适配 s20 时本人反而上升 0.87 个百分点。建议保留独立个人权重。其他三人也未参与基础训练，这里测量跨人迁移副作用，不能据此判断训练集遗忘或连续适配遗忘。[逐人汇总](p1/transfer.csv) · [逐次计数](p1/forget.csv) · [查询清单](p1/queries.txt)

### 笔记本 CPU 延迟对比 · GRID Teacher 与原版 TF4

#### Data

仅比较原始 GRID Teacher（GRID_V_WER4.8）和原版 StudentC-TF4（models/tf4/final.pt）。两者都使用 CTC 输出和同一 GRID Viterbi 解码器。测试平台为 Intel Core Ultra 9 275HX，PyTorch CPU FP32，4 线程，batch size 1。

- **ROI 到文本**　从已有交替计时记录中提取[两模型配对数据](audit/cpu_roi.csv)。从 P1 子集按种子 42 每人抽 25 句，共 100 句。每个模型预热 10 次。每句 75 帧、88×88、约 3 秒。计时从内存中的嘴部 ROI 开始，包含归一化、前向和解码。
- **本地视频到文本**　复用[另一轮 20 个视频的计时](audit/latency.csv)，预热 2 次。两模型共享每条视频测得的预处理时间，另计各自的前向和解码。两批数据独立统计，不跨批叠加。

#### Illustration

![原始 Teacher 与原版 TF4 从 ROI 到文本的 CPU 延迟](audit/cpu_roi.png)

**ROI 到文本**（毫秒/句，P50 为中位数，P95 为第 95 百分位）

|模型|前向 P50|前向 P95|含解码 P50|含解码 P95|含解码均值|
|---|---:|---:|---:|---:|---:|
|GRID Teacher|326.94|480.19|329.06|482.49|346.53|
|原版 TF4|95.11|123.30|97.26|126.29|100.82|

**本地视频到文本**（毫秒/句，各阶段为均值）

|模型|读取|关键点|裁剪|其他预处理|前向|解码|总均值|总 P95|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|GRID Teacher|58.52|140.87|16.62|17.93|165.08|1.36|400.37|424.93|
|原版 TF4|58.52|140.87|16.62|17.93|48.66|1.38|283.97|306.92|

#### Analysis

**已有 ROI 时，原版 TF4 的中位延迟减少 231.80 ms（70.4%），加速约 3.38 倍。** 两模型均能在 3 秒内处理完一条 3 秒的视频片段。结合第 01 节的完整测试集，TF4 的 WER 从 Teacher 的 5.108% 升至 9.000%，相差 3.892 个百分点。准确率来自 4,000 句评估，延迟来自抽样计时。

**从本地视频开始时，平均延迟减少 116.40 ms，加速约 1.41 倍。** 共同的预处理约占 234 ms，其中关键点检测占 TF4 总时间约 49.6%。若继续优化 Demo，优先检查关键点检测耗时。两轮的前向耗时不同，不能用一轮的前向时间推算另一轮的总延迟。测量不含模型加载、实时采集等待和 UI，不能据此推断逐帧流式响应或移动端性能。

旧版独立进程计时采用另一批样本和预热策略，见[模型计时](cpu.csv)与[视频计时](video_ms.csv)。这两份历史记录仅用于追溯，不与本节合并。

### 噪声曲线

#### Data

对相同 400 句添加[像素域高斯噪声](audit/stress.csv)。

#### Illustration

|标准差|0|5|10|15|20|25|30|
|---|---:|---:|---:|---:|---:|---:|---:|
|WER (%)|8.58|8.63|8.21|10.42|12.83|17.04|23.25|

#### Analysis

标准差从 15 增至 30 时，WER 上升 12.83 pp。同一随机噪声按强度缩放，弱噪声下的小幅改善不能视为稳定收益。尚缺真实摄像头、姿态和跨设备测试。

### 其他输入扰动

#### Data

每次只改变一项。dim 为亮度乘 0.6，noise 为像素域高斯噪声（标准差 5 或 15，种子 42），size 为缩小后恢复，shift 为向右平移的像素数，repeat 为每隔 5 或 3 帧用上一帧替换当前帧，blur 为 7×7 均值模糊。

#### Illustration

![同一批样本单因素扰动下的 WER](p1/robust.png)

#### Analysis

每 3 帧重复一次使 TF4 WER 从 8.58% 升至 11.46%，D 从 8.25% 升至 10.96%。模糊使 D 字母错误率从 28.50% 升至 40.00%。建议优先检查摄像头重复帧与口部清晰度。合成扰动无法直接证明现场故障原因。[完整 WER、CER 和字母错误率](p1/robust.csv)

<a id="part5"></a>

## 05　结论与实验不足

### 证据范围与下一步

#### Data

A/B/C 为新训练，D 复用历史权重。默认 A/B/C 使用 16×2 梯度累积，历史脚本使用单批 32。有效批量相同，实际启动参数、样本顺序与微批次统计未完全核实。

#### Illustration

|研究问题|已有证据|仍需验证|
|---|---|---|
|蒸馏是否有收益|新增 A 提供真实标签基线，三种配方均改善 WER 和 CER|A 包含 Attention 和 CTC，不是纯 CTC。固定硬标签权重才能进一步分离软目标作用|
|是否推荐联合蒸馏|C 的 WER 最低，D 在无翻转 CTC Viterbi 下 CER 最低|同脚本重跑 C/D，多种子估计波动，保留逐句预测|
|能否推广到新用户|C 对 A 的改善覆盖四人|面板重复使用，需独立说话人盲测和真实设备测试|
|能否直接部署 C|推理架构相同|对 C 重测置信度、适配、鲁棒性和延迟|

#### Analysis

优先 WER 时将 C 作为复验候选，若固定无翻转 Viterbi 且优先 CER，可保留 D。先冻结模型选择规则，在独立验证集确定配方，再报告新说话人结果。现有区间只刻画固定四人内的抽样波动。GRID 固定语法也限制了开放词汇推广。

从头训练的 Teacher 编码器同样接受了 KD。尚缺匹配输入、训练预算和解码头的纯标签 Teacher 对照，无法从历史差距中分离外部预训练与架构的贡献。

<a id="repro"></a>

## 复现索引

先从仓库根目录选择对应实验。只重画综合诊断图可执行 python -m analysis.audit.plots。下列完整流程会覆盖相应结果。

**全量预测与历史计时**

在仓库根目录运行。仅重画图表需要 NumPy、Matplotlib 和项目的 PyTorch 依赖。复测需要本地 ROI、原视频、Teacher 权重、MediaPipe 和 psutil。权重与素材准备见[项目说明](../README.md)。本次使用 Python 3.10、RTX 5070 Ti Laptop GPU、MediaPipe 0.10.14。CPU 峰值采集使用 Windows 接口。

~~~powershell
python -m analysis.report
# 可选，重新推理和计时，将覆盖相应结果
python -m analysis.measure data/grid_68pt
foreach ($model in @('Teacher','TF4','D')) {
    python -m analysis.measure data/grid_68pt --bench $model
}
python -m analysis.video data/GRID
python -m analysis.report
~~~

统计程序校验 4,000 个唯一 ID、每人 1,000 句、六个互斥词槽，以及逐位置错误数与编辑距离是否相等。重新运行可能受硬件、精度和系统负载影响。

**模块预算、冻结特征与配对统计**

从仓库根目录使用项目的模型环境。只运行模块分析无需权重。其他运行需要本地 Teacher 权重、三个模型的依赖和 GPU。缓存仅留在 output 下，未上传视频、特征或权重。

~~~powershell
python -m analysis.p0.modules
python -m analysis.p0.features data/grid_68pt
python -m analysis.p0.analyze
~~~

已有 output/p0.npz 和配套 selection.csv 时可跳过第二步。预测取自上一轮评估，表示前向使用 FP32。

**诊断缓存与旧版适配**

仓库根目录使用已有分析环境。仅重绘需要 NumPy 和 Matplotlib，直接运行最后一行即可。完整复测需要 CUDA、原模型及 ROI。将 D:\GRID 替换为本地历史项目根目录。标注压缩包 MD5 为 df892a5adea6595339b331cc065501f9。

```powershell
New-Item -ItemType Directory -Force output
Invoke-WebRequest 'https://zenodo.org/records/3625687/files/alignments.zip?download=1' -OutFile output/alignments.zip
python -m analysis.p1.extract D:\GRID\data\grid_68pt
python -m analysis.p1.score
python -m analysis.p1.forget D:\GRID
python -m analysis.p1.report
```

前三项使用 analysis.measure 的模型加载路径，缓存位于 output/p1。第四项需要历史目录下 data/student_grid/official/test.jsonl 和对应 ROI、trainingresult/exp_phase1_student_c_triple_kd/final.pt、trainingresult/student_c_fewshot 下的 split.csv 与 ctc_kd_{shots}_{seed}_{speaker}.pt。仓库保留 [逐词结果](p1/words.csv) 和汇总表，不附带视频、标注包、历史权重或 logits。

**TF4 消融与综合诊断**

消融图由已发布 CSV 生成，运行 python -m analysis.audit.plot_ablation，无需权重。以下命令用于原有诊断。在仓库根目录执行。前两行只读已发布表格，需要 NumPy、SciPy、Matplotlib。完整复测另需项目推理环境、CUDA、权重、原视频和 ROI，先按上方诊断缓存说明准备 clean.npz 与 alignments.zip。替换两个本地目录参数。表示与历史面板沿用上文链接的既有记录。

~~~powershell
python -m analysis.audit.paired
python -m analysis.audit.plots
python -m analysis.audit.decoders
python -m analysis.audit.posterior
python -m analysis.audit.stress ROI_ROOT stress
python -m analysis.audit.stress ROI_ROOT few
python -m analysis.audit.latency VIDEO_ROOT
python -m analysis.audit.plots
~~~
