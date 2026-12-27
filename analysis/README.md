# GRID 低算力实验补充

复用现有 Teacher、StudentC-TF4（TF4）、Student-D（D）权重与历史日志，未重新训练。预测采用相同的 88×88 ROI、CTC Viterbi 与训练集词槽，无翻转、无个人适配。测试集为 4 位未见说话人各 1,000 句，共 24,000 词。训练标签不参与测试解码。

| 模型 | 推理参数 M | WER | CER（去空格） | 字母错误率 | 最差说话人 WER | 四人 WER 总体标准差（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | 52.495 | 5.108% | 2.944% | 15.950% | 10.00% | 2.92 |
| TF4 | 3.152 | 9.000% | 5.198% | 30.775% | 14.75% | 3.83 |
| D | 3.168 | 8.500% | 5.041% | 27.800% | 15.07% | 4.26 |

参数量取自[原始对比表](../docs/comparison.csv)。本轮 GPU 推理按长度分批，batch 16，Teacher 使用 FP16，学生用 BF16，解码前转 FP32。TF4 错 2,160 词，比原报告多 2 词（0.0083 个百分点），差异原因尚未确定。以下全部按[本轮逐句结果](predictions.csv)计算。

## 01　错误重叠

| 学生 | 都正确 | 仅学生错 | 仅 Teacher 错 | 都错 | 都错且输出相同 |
|---|---:|---:|---:|---:|---:|
| TF4 | 21,483 | 1,291 | 357 | 869 | 680 |
| D | 21,625 | 1,149 | 335 | 891 | 715 |

最后一列包含在倒数第二列中。TF4 与 D 的错误中分别有 40.23% 和 43.68% 同时被 Teacher 识错。TF4 还有 1,291 个 Teacher 能识对的错词，其中 730 个是字母。共同错误不能证明蒸馏造成了错误传递，需要同架构的无蒸馏对照。[详细计数](overlap.csv)

![单词错误重叠](overlap.png)

## 02　字母混淆

行是真值，列是预测。按每行样本总数归一化，隐藏正确对角线，色阶在 25% 封顶。完整计数见 [Teacher](Teacher_counts.csv)、[TF4](TF4_counts.csv)、[D](D_counts.csv)，各自的 *_recall.csv 保留支持数和召回率。

![25 类字母混淆](confusion.png)

三者最常见的错误都是 P → B，分别有 77、89、86 次。TF4 在 160 个 P 上召回率仅 44.38%。D 比 TF4 少错 120 词，其中字母少错 119 个。D 仍有局部退化，例如 D → C 从 58 次升至 71 次。以上为混淆计数，尚未验证其发音机制。

## 03　CPU 部署成本

Intel Core Ultra 9 275HX，Windows，PyTorch 2.8.0+cu128，推理显式使用 CPU FP32，4 线程，batch 1。每个模型使用独立进程和相同的前 120 条 75 帧样本，前 20 次预热。计时包含归一化。总延迟含 CPU Viterbi，不含模型加载。RTF 用总延迟中位数除以 3 秒。

| 模型 | 前向 P50 / P95 ms | ROI 到文本 P50 / P95 ms | RTF | 进程峰值 MiB | 已计入 GFLOP |
|---|---:|---:|---:|---:|---:|
| Teacher | 235.84 / 252.44 | 237.72 / 254.32 | 0.0792 | 3050 | 52.43 |
| TF4 | 69.38 / 75.52 | 71.18 / 77.25 | 0.0237 | 2655 | 17.12 |
| D | 83.10 / 98.05 | 84.97 / 99.95 | 0.0283 | 2655 | 17.47 |

[原始统计](cpu.csv)。峰值为 Windows 进程工作集峰值，包含解释器、库和加载临时开销。FlopCounterMode 只统计支持的算子，不能当作完整 MAC 数。TF4 的 ROI 到文本中位速度约为 Teacher 的 3.34 倍，D 为 2.80 倍。

![CPU 延迟](cpu.png)

另取每人前 6 条 75 帧原视频，每人第一条预热，共计时 20 条。每条共用一次视频读取、FaceMesh 和裁剪耗时，再加上轮换顺序执行的各模型推理和解码耗时。提取本身中位数为 265.29 ms，完整路径分别为 499.08、337.60、344.17 ms。TF4 的优势缩小到约 1.48 倍。测试不含实时录制等待、浏览器或网络开销。[逐条耗时](video_ms.csv)

![原始视频耗时](video.png)

## 04　按说话人分析

![分说话人 WER 与字母错误率](speakers.png)

三者在 s1 上 WER 最高。D 在 s1 上比 TF4 多错 19 个词，其他三人均改善。TF4 在 s2 上字母错误率最高（51.6%），整句的总体 WER 却低于 s1。只看平均 WER 会遗漏这一差别。四人样本不能代表全部真实用户。[逐人指标](speaker.csv)

## 05　历史 KD 复盘

![训练收敛和权重对照](kd.png)

- [早期 30 轮日志](history.csv)来自 trainingresult/results/checkpoint_metrics.csv。7,887 条训练样本上，第 5 轮 KD 的 WER 为 21.70%，纯 CTC 为 37.95%。到第 30 轮分别为 3.11% 和 2.70%。4,000 句测试上分别为 80.95% 和 71.40%。早期训练集收敛更快没有转化成测试优势。
- [未见说话人面板](panel.csv)取自 trainingresult/unseen_panel/metrics.csv，筛选 group=all 和 standard 系列。672,329 参数，1,900 条样本，各权重采用各自的验证选中轮次。KD 权重从 0 到 0.2 时，贪心 WER 从 63.29% 升至 69.19%，语法约束 WER 从 50.96% 降至 37.47%。结论随解码方式变化。
- 两组数据来自不同历史实验，不能合并或直接证明当前 TF4 三项蒸馏损失的因果贡献。

## 复现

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

[补充实验：配对检验、Oracle、历史 KD、CKA、线性探针与视觉时序预算](p0/README.md)

[P1 分析 · 词置信度、时序对齐、视觉鲁棒性与个人适配](p1/README.md)

[StudentC-TF4 主模型实验分析与局限（P0、P1）](audit/README.md)
