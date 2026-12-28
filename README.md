# GRID 视觉唇语识别 · StudentC-TF4

[GRID 实验分析总报告](analysis/README.md) · 架构与模块预算、TF4 蒸馏消融、错误分析、说话人适配和 CPU 部署

**展示模型采用新管线的 StudentC-TF4**。从单人正脸视频识别 GRID 六词指令。OpenCV 读取完整视频，MediaPipe FaceMesh 对齐嘴部，88×88 灰度帧经残差 CNN、空间注意力、四层 TCN 和四层 Transformer 编码，再由 CTC 或两层注意力解码器输出文字。推理参数 3,152,115，约为 Teacher 的 6.0%。本模型限定于 GRID 语法和词表。

## 实时摄像头与随机跟读

[本地网页 Demo 和使用说明](live_demo/README.md) 支持摄像头、滑窗识别、Visual VAD 自动分句、CTC 与 Attention 解码、随机 GRID 跟读、整句准确率和累计 WER 统计。可直接使用仓库中的 TF4 权重，示例视频可选。

## 快速展示

在 Python 3.10 独立环境下运行。以下为 PowerShell 命令。仅使用新版 TF4 时，可跳过旧版 Git LFS 数据包。

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/awei0726/26_CV_visual-recognition.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location 26_CV_visual-recognition
python -m pip install -r requirements-inference.txt
python predict_tf4.py data/GRID/s1/bbaf2n.mpg --device cpu
```

示例视频需自行下载，也可将路径换为自己的 GRID 视频。实测示例输出为 `BIN BLUE AT F TWO NOW`。若已生成 ROI，可运行 `python predict_tf4.py data/grid_68pt/s1/bbaf2n.npy`。输入数组是 uint8 [T,88,88]。默认自动选择 CUDA 或 CPU。演示使用注意力贪心解码，无需 Teacher、标签、其他视频或蒸馏缓存。

## 模型性能

官方未见说话人 s1、s2、s20、s22 各 1,000 条，共 4,000 条，均为零样本评估。表内每格为 **WER / CER（%，越低越好）**，按语料累计编辑距离，CER 忽略空格。Viterbi 使用 GRID 语法约束，TTA 对原图和水平翻转图的 CTC 分布求平均后再执行 Viterbi。横向对照请看同一列。破折号代表没有对应记录。

| 模型 | 参数量 | ROI | 训练集 | CTC Viterbi | CTC + TTA | 注意力贪心 |
|---|---:|---:|---|---:|---:|---:|
| Student-S + Idea3 | 0.672M | 64² | G | 17.117 / 11.571 | — | — |
| StudentB-TF2 | 2.738M | 64² | G | 14.654 / 9.989 | 14.242 / 9.631 | — |
| StudentB-TF4 | 3.793M | 64² | G | 13.008 / 8.488 | 12.579 / 8.192 | — |
| PlanB | 3.180M | 64² | G + L 子集 | 13.104 / 8.787 | 12.967 / 8.728 | 13.242 / 8.849 |
| StudentC-TF2 | 2.373M | 64² | G + L | 11.488 / 7.402 | 11.208 / 7.103 | 11.500 / 7.401 |
| StudentC-TF2 双教师 | 2.373M | 64² | G + L | 11.354 / 6.791 | 11.333 / 6.747 | 11.162 / 6.624 |
| StudentC-TF4 旧版 | 3.152M | 64² | G + L | 10.554 / 6.595 | 10.329 / 6.328 | 10.667 / 6.666 |
| **StudentC-TF4 新版** | 3.152M | 88² | G + L | 8.992 / 5.192 | 8.912 / 5.191 | 9.175 / 5.271 |
| Student-D | 3.168M | 88² | G + L | 8.500 / 5.041 | 8.392 / 5.003 | 8.629 / 5.072 |
| Teacher | 52.495M | 88² | 外部预训练 + G | 5.108 / 2.944 | — | 5.000 / 2.894 |

G 为官方 GRID 训练集，L 为 Lombard GRID，PlanB 使用 L 的训练子集。旧管线采用 64×64 ROI，新管线采用 88×88 ROI。Teacher 行是预训练权重在新管线上的实测。两版 C-TF4 的 CTC + TTA WER 相差 **1.417 个百分点**，训练轮数和预处理也有不同，不能将差值全部归因于分辨率。新版 TF4 使用第 30 轮非 EMA 权重，Hybrid TTA 结果为 8.929 / 5.192。[TF4 逐轮结果](models/tf4/summary.csv) · [训练记录](models/tf4/history.json) · [Student-D 结果](models/student_d/summary.csv) · [对比数据](docs/comparison.csv)

## 项目结构

| 目录 | 用途 |
|---|---|
| [data/tf4](data/tf4/) | 新版三份固定清单，含样本 ID、转录和帧数 |
| [data/labels](data/labels/) | GRID 官方训练与测试标签 |
| data/grid_68pt、data/lombard_68pt、data/tf4_kd | 本地生成的 ROI、派生清单和蒸馏缓存 |
| [models/tf4](models/tf4/) | 展示权重 final.pt 和训练评估记录 |
| [models/GRID_V_WER4.8](models/GRID_V_WER4.8/) | Teacher 参数配置和 41 类字符词表，model.pth 需单独下载 |
| [models/student_d](models/student_d/) | 对照模型权重及两模型共用的对齐模板 |
| [student](student/) | TF4、Student-D、解码器、蒸馏损失、评估与基线实现 |
| configs、pipelines、espnet | Teacher 加载与特征提取依赖 |
| [data/student_grid](data/student_grid/)、[data/archives](data/archives/) | 旧 64×64 基线的清单与 LFS 数据包，步骤见[基线说明](docs/baseline.md) |

## 从原始视频复现新版 TF4

从公开预训练 Teacher 开始，Student 随机初始化。训练无需使用仓库提供的 Student 权重。以下各步在仓库根目录运行。训练、提取和完整测试使用支持 BF16 的 NVIDIA GPU。测试环境为 Python 3.10、PyTorch 2.8.0 + CUDA 12.8、12 GB 显存。单独创建训练环境，避免旧基线环境的依赖冲突。

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-tf4.txt
python train_tf4.py --dry-run
```

### 1. 数据与元数据

| 来源 | 使用的元数据 | 本地文件示例 |
|---|---|---|
| [GRID 视频与标注](https://zenodo.org/records/3625687) | [训练 28,870 条](data/tf4/grid_train.jsonl) · [测试 4,000 条](data/tf4/grid_test.jsonl) | `data/GRID/s10/bbab8n.mpg`、`data/GRID/s1/bbaf2n.mpg` |
| [Lombard GRID 官网及下载](https://spandh.dcs.shef.ac.uk/avlombard/) | [正视训练子集 5,265 条](data/tf4/lombard_all.jsonl) | `data/LombardGRID/raw/lombardgrid/front/s2_l_sgaz3n.mov` |
| [上游模型库](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages#model-zoo) | GRID → Unseen → 4.8%，[Google Drive](https://bit.ly/3patMVh) 或 [百度网盘](https://bit.ly/3t6459A)（提取码 ttsh） · [配置](models/GRID_V_WER4.8/model.json) | `models/GRID_V_WER4.8/model.pth` |

按各数据源的访问条件下载并解压。GRID 用每个说话人的视频压缩包，Lombard 用正视角 front 的 .mov 文件。清单已固定筛选结果，无需重新划分或手写标签。GRID 使用 ID 对应的相对路径，Lombard 使用 ID 中斜线后的文件名。75f 表示完整保留原始帧，部分视频长度不同。Teacher 文件 SHA-256 为 `f37817772c6e475c6fa39b27a5df54a7e7050cb7b6f3617a72b39204586a094f`，脚本加载前自动校验。

### 2. 提取 ROI 和 Teacher logits

**离线 KD 训练需要缓存。** 原实验的多层缓存约 6.75 GB，仓库提供生成脚本。新版 TF4 只需以下三种监督，不需要 Student-D 额外的视觉层、L4、L8 或词级对齐。旧 LFS 包使用另一套 ROI 与时间轴，不能替代此步骤。

```powershell
# 可选自检。用两套训练数据的首条视频和 Teacher 执行一次临时训练更新
python check_tf4.py
# 逐视频生成人脸对齐后的灰度嘴部序列
python prepare_tf4.py --workers 4
# 按相同帧长组批，提取两个训练集的离线目标
python extract_tf4.py --batch-size 32
```

[ROI 脚本](prepare_tf4.py) 将 38,135 条输入转成 .npy，并在对应目录生成 train.jsonl、test.jsonl 或 all.jsonl。[蒸馏脚本](extract_tf4.py) 仅读取训练视频的 ROI。Teacher 输入为 `(ROI / 255 − 0.421) / 0.165`，注意力分支以真实前缀进行 teacher forcing。输出均为 FP16。

| 内容 | 形状 | 路径 |
|---|---|---|
| CTC 原始 logits 和第 12 层特征 | [T,41]、[T,256] | `data/tf4_kd/{grid,lombard}/<id>.pt`，共 34,135 份，键为 ctc_logits、L12、length |
| 注意力原始 logits | [目标字符数 + 1,41] | `data/tf4_kd/att_logits_fp16.pt`，按 grid 或 lombard 和样本 ID 索引 |

显存不足可降低提取批量。重复运行会复用已有的有效文件。注意力汇总在完成后写入，中途停止可能需要重新计算。若改变视频、对齐或 Teacher，请使用新的输出目录重新生成相关缓存，避免混用旧内容。

### 3. 训练和评估

[训练脚本](train_tf4.py) 使用 AdamW、学习率 0.001、3 轮预热和余弦衰减。每轮采样 28,870 + 2 × 5,265 = 39,400 条。总损失为 0.50 × 注意力损失 + 0.30 × CTC 损失 + 0.50 × L12 特征损失。两路 logits 的温度均为 2。训练投影头另含 57,600 个参数。

```powershell
python train_tf4.py --epochs 30 --batch-size 32 --grad-accum 1 --num-workers 4
python evaluate_tf4.py --checkpoint models/runs/tf4/final.pt
```

训练输出在 `models/runs/tf4/`，包含 latest.pt、final.pt、final_ema.pt、history.json 和 summary.csv。中断后对原训练命令追加 `--resume`。显存有限可用 `--batch-size 16 --grad-accum 2` 保持有效批量 32，BatchNorm 统计和结果可能变化。历史记录显示第 18 轮起显存占用变化，未保存完整启动参数，以上为可复现实验流程，无法保证逐位重建权重。

如需分阶段运行，可用下面的替代命令。第一步在第 17 轮后暂停，仍按 30 轮规划学习率。第二步从第 18 轮继续。此设置依据显存记录推测，未确认是原始启动参数。

```powershell
python train_tf4.py --epochs 30 --batch-size 16 --grad-accum 2 --stop-after 17
python train_tf4.py --epochs 30 --batch-size 32 --grad-accum 1 --resume
```

仅复测已发布权重时，准备好 GRID 测试 ROI 后运行 `python evaluate_tf4.py`。该[评估入口](evaluate_tf4.py)使用固定清单与训练集词表，不加载 Teacher 或 KD 缓存。训练过程在第 10、15、22、30 轮报告测试结果，表中固定取最后一轮。Student-D 对照推理命令为 `python predict_d.py path/to/clip.mpg`。其他历史模型仅列实验记录。

源码许可见 [LICENSE](LICENSE)。原始视频、Teacher 权重、ROI、蒸馏缓存与训练恢复文件不随仓库分发。
