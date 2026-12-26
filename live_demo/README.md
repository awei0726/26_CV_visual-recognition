# GRID Lipreading · 本机 CPU 课堂实时演示

使用彩色摄像头或本地无声示例识别 [GRID 六词英文指令](https://zenodo.org/records/3625687)。支持跟读计分、Base 与 Few-Shot 总体平均 WER 实时对比和自由识别。只在本机 CPU 运行 MediaPipe FaceMesh 与 StudentC-TF4，不需要麦克风、GPU、Teacher 或蒸馏缓存。

## 启动

在仓库根目录执行。Windows 使用 Python 3.11 和独立虚拟环境。只需在首次安装时执行前三条命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r live_demo/requirements.txt
.\.venv\Scripts\python.exe live_demo/server.py
```

等待预热完成后在本机 Chrome 或 Edge 打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。原有 [/ktv](http://127.0.0.1:8765/ktv) 地址使用同一界面。默认最多用 6 个 PyTorch CPU 线程。端口冲突或处理器较慢时可以加 `--port 8766 --threads 4`。在启动服务的终端按 Ctrl+C 退出。

Linux 和 macOS 可用 `python3.11 -m venv .venv` 创建环境，随后用 `.venv/bin/python -m pip install -r live_demo/requirements.txt` 和 `.venv/bin/python live_demo/server.py`。服务显式在 CPU 上加载和执行模型。

## 01　跟读练习与 Base vs Few-Shot 对比

1. 点击「开启摄像头」。页面以**全彩色**显示实时预览，并实时监测人脸位置、头部角度、面部光线稳定性与清晰度，同时用柔和方框标注嘴部 ROI。可按需切换镜像预览（不影响识别）。
2. 选择标准语速或慢速，点击「开始跟读」（或按空格键）。倒计时之后，从左到右按红色提示读完上排三个词，再读下排三个词。看到「停」后闭口静止。标准速度录制 3 秒，慢速录制 3.6 秒。
3. 自己朗读正确就点击「记分并下一句」。即使识别错误也应记分，以免低估错误率。只有自己读错或被打断时才重读（快捷键 `R`）。勾选「自动下一句」后，结果显示 5 秒后记分，并在再次检测到正脸时启动倒计时。
4. 画面中断、帧数不足或没有明显口型时，可以重录。如果确实完整朗读了但没有结果，点击「记为漏识别」计入 6 个删除错误。
5. 在「练习记录」中查看每句 Base 与 Few-Shot 对比，支持撤销上句、导出 CSV 或清空本次练习。关闭摄像头会保留本页记录。换人前清空记录。

**总体平均 WER** 从第一句开始计算：把所有已计分句子的词级编辑距离累加，再除以累计参考词总数（每句 6 词）。页面同时展示冻结的 **Base 总体 WER**、**Few-Shot 总体 WER** 以及两者的性能差值 **Δ**（负值表示 Few-Shot 错词率更低）。累计满 3 句有效跟读后，后台自动拟合会话内 Few-Shot 参数，第 4 句起即可同帧共享视觉特征实时对比 Base 与 Few-Shot。

## 02　自由识别和本地示例

「自由识别」会列出六列词表。按顺序从每列选一个词读成一句，读完停顿约一秒。页面只显示定稿，不显示滚动候选。模型适用于 GRID 固定句式，不能用于任意英文或中文转写。

示例为可选功能。仓库不包含人脸视频。按照 [GRID 语料说明](https://zenodo.org/records/3625687) 取得并解压 s1.zip，安装支持 libx264 的 FFmpeg 并将其加入 PATH，然后运行以下命令。

```powershell
.\.venv\Scripts\python.exe live_demo/prepare_sample.py data/GRID/s1/sgav5s.mpg
```

脚本在 `output/live-assets/` 生成或覆盖 `sample.mp4` 和 `poster.jpg`。刷新后点击「播放示例」。该视频的参考句为 **SET GREEN AT V FIVE SOON**。

## 03　实现与课堂真实环境优化

| 文件 | 用途 |
| --- | --- |
| [server.py](server.py) | 监听 127.0.0.1，检查来源，管理单连接状态、Base/Few-Shot 总体 WER 统计、撤销和后台任务 |
| [capture.py](capture.py) | 彩色 RGB 人脸追踪、课堂质量遥测、抗抖动嘴部对齐、门控曝光稳定、时间插值和分句 |
| [adapt.py](adapt.py) | 共享 Flip-TTA 视觉特征、零标签 SoftAdaBN、安全 Few-Shot 自适应与滚动回退保护 |
| [index.html](index.html)、[demo.css](demo.css)、[demo.js](demo.js) | 12 栏排版、彩色视频采集、实时就绪提示与 Base vs Few-Shot 总体 WER 对比 |
| [fonts/](fonts/) | 本地 Inter 400 和 700，来自 @fontsource/inter 5.2.8，附 [SIL OFL 许可](fonts/OFL.txt)。中文优先使用系统 Noto Sans SC |
| [test_adapt.py](test_adapt.py)、[smoke.py](smoke.py)、[replay.py](replay.py) | 后端测试、浏览器模拟摄像头测试、原始视频配对回放 |

- **彩色预览与灰度 ROI 分离**：浏览器上传彩色 JPEG，页面全彩预览；后端用彩色 RGB 运行 MediaPipe FaceMesh，仅在内部 88×88 嘴部对齐区域转换为 BT.601 灰度供模型推理。
- **抗关键点抖动与降采样抗锯齿**：`aligned_rois()` 采用前后 ±6 帧形状平滑叠加 ±2 帧中心平滑，消除摄像头微抖对 Conv3D 的破坏；高分辨率近景缩小超过 1.33×（`scale < 0.75`）时先做轻量高斯抗锯齿再 `warpAffine`。
- **门控曝光/频闪稳定与尾词防截断**：仅当单句内帧均值峰峰值 `> 12` 或线性漂移 `> 6` 时进行帧级均值/方差稳定（稳态画面完全透传，不使用会损害精度的 CLAHE/无条件锐化）。跟读模式支持 `+700 ms` 尾声缓冲，当口型活动超过 `2.5 s` 时自动延伸重采样窗口避免第六词被截断；解码容忍低至 12 FPS，训练样本仍要求 ≥15 FPS 且质量达标。
- **增量多句 SoftAdaBN 与共享 Stage-2 特征**：前 5 句有效跟读逐步累积零标签 SoftAdaBN 统计（混合比例 `0.25 → 0.45`），每次更新在后台重新融合 `Conv+BN` 并同步刷新已缓存的 Stage-2 特征以消除分布错位；Base 与 Few-Shot 共用同一次视觉主干前向，纯 CPU 推理保持约 90–120 ms。
- **V4_clean 课堂 Few-Shot 自适应**：累计 3 句合格样本后即在后台拟合会话私有的视觉 `1×1` 投影头 + 空间注意力池化 + TCN BN 仿射 + Transformer LayerNorm（严格冻结 `ctc_head` 与全局模型权重），使用原图与水平翻转双视图 + 余弦学习率 + 自适应 L2 锚定正则、CTC 损失防毒门控（`loss > 4.0` 拒绝入库）以及连续滚动影子对比回退。

## 04　验证

后端测试不需要摄像头。浏览器检查依赖可选的 Playwright，使用已安装的 Chrome 或 Edge。

```powershell
.\.venv\Scripts\python.exe live_demo/test_adapt.py -v
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe live_demo/smoke.py http://127.0.0.1:8765/ chrome
```

离线配对回放（输出 Base 与 Few-Shot 总体 WER 及差值 Δ）：

```powershell
.\.venv\Scripts\python.exe live_demo/replay.py data/GRID --mode guided --limit 20
```
