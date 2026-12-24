# GRID 视觉唇语识别

从无声视频识别 GRID 六词指令。仓库提供 **Student-D 单视频推理** 和 **64×64 Student 基线训练、评估与部署**。两套模型的输入尺寸和归一化方式不同。

## 目录

| 位置 | 内容 |
|---|---|
| [data/labels](data/labels/) | GRID 官方训练与未见说话人测试标签 |
| [data/student_grid](data/student_grid/) | 基线实验 JSONL 清单，含说话人独立和同说话人两种划分 |
| [data/archives](data/archives/) | 既有的三个 Git LFS 基线数据包，包含 ROI 和 Teacher logits |
| [models/student_d](models/student_d/) | 第 30 轮推理权重、对齐模板和逐轮评估表 |
| [models/GRID_V_WER4.8](models/GRID_V_WER4.8/) | Teacher 结构配置与共享的 41 类字符词表 |
| [student](student/) | Student 网络、ROI 对齐、损失函数、解码和推理实现 |
| configs/、pipelines/、espnet/ | 重新提取 Teacher 输出所需的配置和模型代码 |
| [docs/baseline.md](docs/baseline.md) | 基线训练、数据解压、评估、ONNX 导出和 INT8 部署步骤 |

## 快速识别

仅做推理时可以跳过大数据包。以下命令在 PowerShell 下运行，使用 Python 3.10 的独立环境。

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/awei0726/26_CV_visual-recognition.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location 26_CV_visual-recognition
python -m pip install -r requirements-inference.txt
python predict_d.py path/to/clip.mpg --device cpu
```

将路径替换为单人正脸视频。脚本使用 OpenCV 读取帧、MediaPipe FaceMesh 定位嘴部，再用 Student-D 进行逐片段归一化和注意力贪心解码。省略设备选项时优先使用 CUDA。已有对齐的灰度 ROI 可直接执行 `python predict_d.py path/to/clip.npy`，数组必须为 uint8，形状为 [T, 88, 88]。模型面向 GRID 固定词表，不能直接用于开放词汇转写。

## Student-D 实验

网络使用多区域空间池化、共享参数的八层 Conformer、CTC 与两层注意力解码器。推理参数为 3,167,982。训练使用 GRID 官方训练集和 Lombard GRID。下表为第 30 轮非 EMA 权重在 GRID 官方未见说话人 s1、s2、s20、s22 共 4,000 条上的[历史评估](models/student_d/summary.csv)。

| 解码方式 | WER | CER |
|---|---:|---:|
| 注意力贪心（本仓库推理入口） | 8.629% | 5.072% |
| Hybrid TTA（实验记录） | 8.45% | 5.01% |

这里提供 Student-D 推理所需文件。完整多层蒸馏训练、TTA 搜索和个性化实验未随推理版发布。

## 基线训练

在另一环境中按[基线说明](docs/baseline.md)安装依赖。使用 Git LFS 拉取所需数据包，按说明从仓库根目录解压。为兼容既有清单，解压后的 Teacher 缓存仍位于被忽略的 output/，ROI 位于 data/student_grid/roi/。训练输出建议写入 models/runs/。

- 早期说话人独立划分为 7,887 / 2,000 / 4,000 条，测试人为 s11–s14，与上表不同。
- [同说话人划分](data/student_grid/within_speaker/README.md)按每人 70/10/20 划分，共 9,720 / 1,389 / 2,778 条。
- 64×64 数据包供基线使用。Student-D 无需下载这些包。原始视频、Teacher 权重、优化器状态和本地实验缓存未纳入本次提交。

数据来源为 [GRID Corpus](https://zenodo.org/records/3625687)。Teacher 来自 [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)，如需重新提取 logits，请将其 GRID 视频模型权重放到 models/GRID_V_WER4.8/model.pth。源码许可见 [LICENSE](LICENSE)。
