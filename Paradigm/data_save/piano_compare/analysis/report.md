# 多被试钢琴 SSVEP 数据比较

## 方法

每个数据集按自身 NPZ 频率映射和视觉延迟切窗，使用当前钢琴 FBCCA 设置：2 次谐波、5 个子带（7.00–30.00 Hz、8.00–30.00 Hz、9.75–30.00 Hz、13.00–30.00 Hz、16.00–30.00 Hz）。输入为归档的 `eeg`（采集时已做 50 Hz 陷波），FBCCA 内部仍按当前 `FBCCA2.py` 执行滤波器组处理。只统计完整试次；窗口为 1.5、2.0、3.0 秒。

另外对每份连续 EEG 整段先施加 31.2 Hz、Q=150 零相位陷波，再用同一 FBCCA 重算，作为旧数据 LOFF 影响对照。新采集应关闭阻抗激励；这个离线陷波对照不代表在线默认滤波方案。31.2 Hz 峰显著度用原始数据 O1/Oz/O2 的峰功率相对邻近频段中位功率估算，只作线索，没有作为硬阈值。

所有准确率均为离线重算，不等同于在线完整决策输出。RMS 是每试次减中位数后的幅度指标，不是纯噪声估计。

## 各记录表现

| 被试 | 记录 | 范式 | 完整试次 | 3 秒基线 | 陷波对照 | 变化 | 31.2 Hz 峰显著度 (dB) |
|---|---|---|---:|---:|---:|---:|---:|
| hbw | piano_circles_1.npz | circles | 70 | 87.1% | 92.9% | +5.7% | 47.4 |
| jx | piano_circles_1.npz | circles | 18 | 16.7% | 33.3% | +16.7% | 43.5 |
| sgbj | piano_block_10.npz | block | 70 | 20.0% | 20.0% | +0.0% | 50.9 |
| sgbj | piano_block_11.npz | block | 70 | 25.7% | 30.0% | +4.3% | 53.9 |
| sgbj | piano_block_3.npz | block | 70 | 80.0% | 81.4% | +1.4% | 53.2 |
| sgbj | piano_block_4.npz | block | 70 | 68.6% | 70.0% | +1.4% | 50.4 |
| sgbj | piano_block_5.npz | block | 70 | 81.4% | 84.3% | +2.9% | 52.5 |
| sgbj | piano_block_6.npz | block | 70 | 72.9% | 72.9% | +0.0% | 3.4 |
| sgbj | piano_block_7.npz | block | 70 | 91.4% | 91.4% | +0.0% | 51.6 |
| sgbj | piano_block_8.npz | block | 70 | 90.0% | 88.6% | -1.4% | 52.2 |
| sgbj | piano_circles_10.npz | circles | 70 | 48.6% | 48.6% | +0.0% | 2.7 |
| sgbj | piano_circles_11.npz | circles | 70 | 58.6% | 62.9% | +4.3% | 53.9 |
| sgbj | piano_circles_3.npz | circles | 70 | 87.1% | 88.6% | +1.4% | 53.4 |
| sgbj | piano_circles_4.npz | circles | 70 | 82.9% | 82.9% | +0.0% | 2.3 |
| sgbj | piano_circles_5.npz | circles | 70 | 98.6% | 97.1% | -1.4% | 51.9 |
| sgbj | piano_circles_6.npz | circles | 70 | 87.1% | 87.1% | +0.0% | 51.5 |
| sgbj | piano_circles_7.npz | circles | 70 | 95.7% | 95.7% | +0.0% | 51.2 |
| sgbj | piano_circles_8.npz | circles | 70 | 94.3% | 94.3% | +0.0% | 2.3 |
| sgbj | piano_ring_3.npz | ring | 70 | 38.6% | 38.6% | +0.0% | 53.3 |
| wwx | piano_block_1.npz | block | 42 | 38.1% | 47.6% | +9.5% | 45.5 |
| wwx | piano_block_2.npz | block | 70 | 55.7% | 57.1% | +1.4% | 52.0 |
| wwx | piano_circles_1.npz | circles | 70 | 55.7% | 55.7% | +0.0% | 2.7 |
| wwx | piano_circles_2.npz | circles | 70 | 32.9% | 35.7% | +2.9% | 51.3 |

![未加 31.2 Hz 陷波的基线准确率](accuracy.png)

## 解释

若某记录 31.2 Hz 峰显著度很高、且离线陷波后准确率上升，说明该记录可能受阻抗激励影响；新采集应关闭阻抗模式并保持各被试采集流程一致。若峰不明显而准确率仍低，差异不能归因于 31.2 Hz，需继续核对电极位置/阻抗、注视与眨眼/肌电、疲劳与注意状态、刺激刷新同步及目标频率本身。

31.2 Hz 陷波对照只能评估此批数据，不能证明新数据会提升，也不能替代新的受控重复采集。`jx` 数据不完整，需谨慎与完整 70 试次记录比较。每份 NPZ 都按其自身频率映射计算，以处理早期记录中映射曾重排的情况。

`summary.csv` 含基线与陷波对照准确率及 31.2 Hz 峰显著度；`by_frequency.csv` 含基线频率明细。
