# GRID唇语识别中的Teacher与Student架构及性能对比

## 模型架构与轻量化

| 比较项 | Teacher | StudentC-TF4 | Student-D |
| --- | --- | --- | --- |
| 视觉前端 | 3D卷积、ResNet-18 | 轻量3D卷积、残差CNN、空间注意力池化 | 3D卷积、残差CNN、多区域池化 |
| 时序编码器 | 12层Conformer | 4层膨胀时序卷积和4层Transformer | 8层Conformer，每两层为一组，组内共享部分参数 |
| 注意力解码器 | 6层 | 2层 | 2层 |
| 推理参数量（百万） | 52.495 | 3.152 | 3.168 |

Teacher在每层Conformer中结合卷积和自注意力。StudentC-TF4先用深度可分离时序卷积提取不同时间尺度的唇部运动特征，再由Transformer整合整段视频的信息。Student-D保留了Conformer结构，通过复用注意力和前馈网络等模块的参数，将推理参数量控制在与StudentC-TF4相近的水平。[Teacher配置](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/GRID_V_WER4.8/model.json) · [StudentC-TF4架构](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4.py#L84-L181) · [Student-D架构](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/student_d.py#L449-L624)

Teacher经过外部预训练和GRID训练。两款学生模型均使用GRID和Lombard GRID训练。StudentC-TF4从Teacher学习三类信息，分别是逐帧的CTC输出分布、给定前文时的下一字符分布和第12层编码特征。由于架构和训练条件同时变化，模型间的性能差距不能单独归因于某个模块或某项蒸馏损失。[训练设置](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/README.md) · [蒸馏实现](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/train_tf4.py#L559-L563)

## 同一测试集上的识别性能

三种模型均使用88×88的灰度嘴部图像，在s1、s2、s20和s22四位未见说话人的视频上进行零样本评估。每人1,000条视频，共4,000条。两款学生模型均采用第30轮原始权重。词错误率（WER）为累计词级编辑距离除以参考词总数。字符错误率（CER）按字符计算，忽略空格。[测试清单](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/data/tf4/grid_test.jsonl) · [评分实现](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4_utils.py#L32-L43)

![三种模型在注意力贪心和CTC Viterbi解码下的词错误率与字符错误率](grid_model_comparison.png)

StudentC-TF4的推理参数量比Teacher少约94%。下表给出相同解码方式下两者的错误率差值（StudentC-TF4减Teacher）。

| 解码方式 | WER差值（百分点） | CER差值（百分点） |
| --- | ---: | ---: |
| 注意力贪心 | 4.175 | 2.377 |
| CTC Viterbi | 3.884 | 2.248 |

两种解码方式下，Teacher的错误率均最低，Student-D次之。采用带GRID语法约束的CTC Viterbi时，StudentC-TF4与Teacher的WER差距比注意力贪心时小0.291个百分点。

在相同的CTC Viterbi解码设置下，早期64×64版StudentC-TF2和TF4的WER分别为11.488%和10.554%。两者相差0.934个百分点，TF4多约77.9万参数。新版TF4的参数量仍为315.2万，WER降至8.992%。新版同时调整了输入尺寸、预处理和训练轮数，1.562个百分点的降幅反映了这些变化的综合效果。[模型对比表](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/docs/comparison.csv)

## 推理消融与权重对照

实验采用StudentC-TF4第30轮的原始权重和指数移动平均（EMA）权重。每组对照固定权重、测试视频和解码器，只改变是否启用水平翻转增强（TTA）。启用后，模型分别处理原图和翻转图。CTC分支逐帧平均两次输出的概率，注意力分支在束搜索的每一步平均字符概率。[评估代码](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/train_tf4.py#L199-L229) · [束搜索实现](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4_utils.py#L191-L249)

| 解码方式 | 权重版本 | 原图WER | 增强后WER | WER降幅（百分点） | 净减少的错词数 |
| --- | --- | ---: | ---: | ---: | ---: |
| CTC Viterbi | 原始 | 8.992% | 8.912% | 0.080 | 19 |
| 注意力束搜索（束宽5） | 原始 | 9.183% | 9.021% | 0.162 | 39 |
| CTC Viterbi | EMA | 9.721% | 9.504% | 0.217 | 52 |
| 注意力束搜索（束宽5） | EMA | 9.762% | 9.617% | 0.145 | 35 |

![原始权重与EMA权重在启用水平翻转增强前后的识别误差](grid_inference_ablation.png)

四组对照中，翻转增强使WER降低0.080至0.217个百分点。采用CTC Viterbi时，原始权重的WER和CER均低于EMA权重。EMA版本在评估前还重新估计了批归一化统计量，因此两种权重的差距包含这项处理的影响。[权重评估流程](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/train_tf4.py#L638-L665) · [第30轮结果](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/tf4/summary.csv)

## 两款学生模型的错词分布

本节比较第30轮原始权重在未使用翻转增强时的表现。GRID指令每句6个词，第4个词是字母。StudentC-TF4采用CTC Viterbi时，字母占全部错词的57.0%（1,230／2,158）。采用注意力贪心时，这一比例为57.5%（1,267／2,202）。

![StudentC-TF4与Student-D在字母位置和其余五个位置的错词数](grid_word_errors.png)

注意力贪心解码时，Student-D比StudentC-TF4少错131个词，其中字母少错124个。CTC Viterbi解码时，Student-D少错118个字母，其余五个位置的错词总数相同。[StudentC-TF4评估记录](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/tf4/summary.csv) · [Student-D评估记录](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/models/student_d/summary.csv)

图中四组预测均符合GRID六词格式，各位置的词表互不重叠，因此词级编辑距离等于对应位置的错词数。总错词数按24,000×WER反推，字母错词数按4,000×（1−字母准确率）反推，均取最接近的整数。净减少量按两组错词数相减计算。[训练词表来源](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/data/tf4/grid_train.jsonl) · [词位评分](https://github.com/awei0726/26_CV_visual-recognition/blob/ea022aefc0d174d175ea815b1b1b7742f73308ba/student/tf4_utils.py#L387-L414)

## 结论

在GRID未见说话人测试集上，StudentC-TF4的推理参数量约为Teacher的6%，两种解码方式下的WER均高约4个百分点。StudentC-TF4在本次四组推理消融中取得的最低WER为8.912%，对应原始权重、CTC Viterbi解码和水平翻转增强。

两款学生模型的推理参数量仅相差约1.6万。未使用翻转增强时，Student-D在两种解码方式下的WER均低于StudentC-TF4，差距主要集中在字母位置。
