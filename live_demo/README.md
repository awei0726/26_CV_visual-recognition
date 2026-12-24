# StudentC-TF4 本地摄像头与 GRID 跟读

用浏览器采集单人正脸视频，本机 CPU 执行 MediaPipe FaceMesh 和 StudentC-TF4。仅支持 GRID 六词英文指令。演示程序复用仓库里的权重、对齐模板和训练清单，无需 Teacher、GPU 或 Git LFS 数据包。请从仓库根目录运行以下命令。

## 启动

建议使用独立的 Python 3.11 环境，避免和训练环境的 NumPy、OpenCV 版本冲突。Windows PowerShell 示例：

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r live_demo/requirements.txt
.\.venv\Scripts\python.exe live_demo/server.py
~~~

在 macOS 或 Linux 上使用 python3.11 -m venv .venv，后续把解释器换成 .venv/bin/python。等待模型预热完成，在本机 Chrome 或 Edge 打开 [演示页](http://127.0.0.1:8765/)。端口冲突可加 --port 8766 并修改网址。按 Ctrl+C 关闭服务。

## 操作

1. 选择 CTC Viterbi 或 Attention。前者使用训练集的六个词槽约束，后者逐字符贪心解码。停止视频后可切换。
2. 点击「开始跟读」并允许摄像头权限。正对镜头，先静止半秒，看到提示后用约两秒读出随机指令，例如 **SET GREEN AT V FIVE SOON**，然后停顿一秒。上方目标只用于前端评分，不传给模型。也可以用「开启摄像头」自由识别。
3. 确认或拒识后点击「下一句」或「再读本句」。没有检测到发音时请点「记为漏识别」。每题只评分一次，重读算新尝试，跳过未完成的题目不计分。
4. 展开「逐句记录与统计说明」可撤销、导出 CSV 或重置。当前页汇总所有已评分尝试，比较两种解码器时请分开导出或按 CSV 中的解码列分组。

**整句准确率**是六词全部正确的次数除以评分次数。**累计 WER** 是所有尝试的词级编辑距离之和除以参考词总数。每句六词。替换一个词的 WER 为 16.7%，整句算错。未稳定提交和手动记漏均计六次删除。示例视频不计分。刷新页面将清空记录。

## 可选的本地示例

仓库不附带人脸视频。按 [GRID 数据集](https://zenodo.org/records/3625687) 的使用条件获取并解压 s1.zip，安装带 libx264 的 FFmpeg，再执行：

~~~powershell
.\.venv\Scripts\python.exe live_demo/prepare_sample.py data/GRID/s1/sgav5s.mpg
~~~

脚本生成或覆盖 output/live-assets 下的无声 sample.mp4 和 poster.jpg，在视频首尾补静帧。刷新后点击「播放示例」，参考句为 SET GREEN AT V FIVE SOON。可以传入其他本地 GRID 短片。未准备示例时摄像头和跟读仍可用。

## 实现与限制

- 浏览器仅请求视频，通过本机 WebSocket 发送 JPEG 全帧。服务只监听 127.0.0.1，不保存摄像头录像。跟读记录保留在当前页，只有主动导出才写入 CSV。
- 按 25 FPS 采样。最近 7 帧关键点用于因果平滑，裁剪 88×88 灰度嘴部区域。有效脸帧满 25 帧后，活动期间每 5 帧解码最近至多 75 帧。页面的推理耗时不含摄像头、跟踪、排队和渲染。
- Visual VAD 根据 4 帧内嘴部形变与眼间距的比值判断活动，阈值 0.014。5 帧内至少 3 帧活动后触发，活动跨度至少 21 帧，静止 9 帧后尝试提交。检查相邻两次预测是否一致，最多再等待 15 帧。繁忙时保留最新待处理窗口，参与判稳的两次输出最多相隔 10 帧。
- 帧率下降会延长实际等待时间。候选文字可能变化，模型依赖 GRID 词表。光照、姿势、发音和说话速度均可能影响结果。随机跟读适合个人体验，不能替代固定测试集评估。

## 可选浏览器检查

服务运行后，在安装 Playwright 的测试环境执行 python -m playwright install chromium 和 python live_demo/smoke.py。也可执行 python live_demo/smoke.py http://127.0.0.1:8766/ msedge 使用本机 Edge。检查覆盖随机词槽、词错误计算和示例不计分，存在示例时还会检查推理返回。不会开启真实摄像头。
