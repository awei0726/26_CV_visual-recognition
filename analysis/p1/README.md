# P1 · GRID 模型诊断

前三项复用 Teacher、TF4 和 D，在 [P0 样本表](../p0/selection.csv)中按说话人和字母各取前 4 句，4 人 × 25 字母 × 4 句，共 400 句、2,400 词。统一 75 帧、88×88 ROI、GRID CTC Viterbi，无翻转。第四项单独复测历史权重。全部结果来自已有模型，无新增训练。以下为子集描述统计，不能代替完整测试集排名。

## 01 置信度能否反映错误风险

|模型|干净 WER / CER (%)|平均词置信度 (%)|词 ECE (百分点)|字母准确率 / 置信度 (%)|
|---|---:|---:|---:|---:|
|Teacher|4.54 / 2.64|98.81|3.39|86.00 / 94.62|
|TF4|8.58 / 4.93|98.33|6.92|70.25 / 93.34|
|D|8.25 / 4.67|98.58|6.83|71.50 / 94.93|

![词级可靠性与风险覆盖率](calibration.png)

在语法图上对合法路径求概率和。给每个词的入口加一个分数，对总对数概率求导得到该词的边缘后验，因为路径每个槽只选一个词。取 Viterbi 所选词的后验作为置信度。ECE 按 10 个等宽区间加权平均准确率与置信度的绝对差。右图按置信度从高到低保留词，横轴为保留比例。两种学生均能筛出部分高风险词，但字母置信度高估约 23 个百分点。低样本区间见 [分箱计数](bins.csv)。未在测试集拟合校准参数。

## 02 词的发射时间是否偏移

![发射中点偏移与绝对误差](timing.png)

以 Viterbi 预测词首尾非 blank 帧覆盖区间的中点减去 [GRID 官方词级标注](https://zenodo.org/records/3625687)中点，负值表示提前。每帧 40 ms，标注时间除以 25 转为 ms。按每人 1,000 个文件名匹配，项目 s1、s2、s20、s22 分别对应标注 s1、s2、s21、s23，并核对所选句子的六个词。

三个模型的字母平均都晚约 60 ms。TF4 字母正确和错误时的平均绝对偏差分别为 60.46 和 68.82 ms。Teacher 的字母准确率明显更高，但时间偏移相近。单凭平均延迟难以解释学生的错误。CTC 发射位置不能直接视为发音边界。[分组结果](timing.csv)中 nan 表示该组无样本。

## 03 输入质量变化

![同一批样本单因素扰动下的 WER](robust.png)

每次只改变一项。dim 为亮度乘 0.6，noise 为像素域高斯噪声（标准差 5 或 15，种子 42），size 为缩小后恢复，shift 为向右平移的像素数，repeat 为每隔 5 或 3 帧用上一帧替换当前帧，blur 为 7×7 均值模糊。

每 3 帧重复一次使 TF4 WER 从 8.58% 升至 11.46%，D 从 8.25% 升至 10.96%。模糊使 D 字母错误率从 28.50% 升至 40.00%。建议优先检查摄像头重复帧与口部清晰度。合成扰动无法直接证明现场故障原因。[完整 WER、CER 和字母错误率](robust.csv)

## 04 个人适配对其他人的影响

![适配后相对基础模型的 WER 变化](transfer.png)

使用旧版 TF4（64×64、63 帧），每人固定 64 条独立查询样本，排除支持集。每个目标人、样本量和种子（42、43、44）对应一份历史权重，共 24 份，每份复测全部四人。变化量为适配后减适配前，正值表示退化。

|样本数|目标 WER 前 → 后|目标 ΔCER (百分点)|其他三人 WER 前 → 后|其他三人 ΔCER (百分点)|
|---|---:|---:|---:|---:|
|5|10.81% → 8.94%|−1.73|10.81% → 11.26%|+0.20|
|10|10.81% → 8.29%|−1.96|10.81% → 11.05%|+0.13|

10-shot 适配 s1 时本人 WER 降低 3.13 个百分点，其他人上升 2.14 个百分点。适配 s20 时本人反而上升 0.87 个百分点。建议保留独立个人权重。其他三人也未参与基础训练，这里测量跨人迁移副作用，不能据此判断训练集遗忘或连续适配遗忘。[逐人汇总](transfer.csv) · [逐次计数](forget.csv) · [查询清单](queries.txt)

## 复现

仓库根目录使用已有分析环境。仅重绘需要 NumPy 和 Matplotlib，直接运行最后一行即可。完整复测需要 CUDA、原模型及 ROI。将 D:\GRID 替换为本地历史项目根目录。标注压缩包 MD5 为 df892a5adea6595339b331cc065501f9。

```powershell
New-Item -ItemType Directory -Force output
Invoke-WebRequest 'https://zenodo.org/records/3625687/files/alignments.zip?download=1' -OutFile output/alignments.zip
python -m analysis.p1.extract D:\GRID\data\grid_68pt
python -m analysis.p1.score
python -m analysis.p1.forget D:\GRID
python -m analysis.p1.report
```

前三项使用 analysis.measure 的模型加载路径，缓存位于 output/p1。第四项需要历史目录下 data/student_grid/official/test.jsonl 和对应 ROI、trainingresult/exp_phase1_student_c_triple_kd/final.pt、trainingresult/student_c_fewshot 下的 split.csv 与 ctc_kd_{shots}_{seed}_{speaker}.pt。仓库保留 [逐词结果](words.csv) 和汇总表，不附带视频、标注包、历史权重或 logits。
