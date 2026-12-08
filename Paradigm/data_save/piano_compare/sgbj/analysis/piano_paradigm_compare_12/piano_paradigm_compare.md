# 钢琴块刺激模式离线对比

结果基于采集的连续 EEG 离线重切窗，不代表现场完整实验验证。

- 本次参与比较：circles；未提供：block、ring。
- 采集任务：七频率随机单目标采集；白键目标顺序：C、D、E、F、G、A、B；每键计划采集 10 次
- 根音目标：C、D、E、F、G、A、B；频率：8.42, 9.41, 10.67, 12.31, 13.33, 14.55, 16 Hz
- 更新间隔：0.250s；视觉延迟：0.500s；采样率：500 Hz
- NPZ 同时保存原始 EEG（`eeg_raw`）和串口线程 50 Hz 陷波后 EEG（`eeg`）；离线 FBCCA 使用后者以匹配在线处理。
- FBCCA 谐波数：2；滤波子带数：4。
- ITR 决策时长按视觉延迟加分析窗长，并向上取整到更新周期；未计入试次间停顿及目标切换时间。
- 各范式独立统计所有完整采集试次；同一白键的 10 次重复各自计入准确率和 ITR，错误判断不会触发补采。

## FBCCA

| 窗口(s) | circles 正确数 | circles 准确率 | circles ITR (bit/min) |
|---:|:---:|---:|---:|
| 1.00 | 39/70 | 0.5571 | 26.88 |
| 1.25 | 44/70 | 0.6286 | 30.70 |
| 1.50 | 46/70 | 0.6571 | 29.81 |
| 1.75 | 49/70 | 0.7000 | 30.68 |
| 2.00 | 48/70 | 0.6857 | 26.33 |
| 2.25 | 55/70 | 0.7857 | 32.81 |
| 2.50 | 56/70 | 0.8000 | 31.37 |
| 2.75 | 61/70 | 0.8714 | 35.47 |
| 3.00 | 62/70 | 0.8857 | 34.27 |

加权结果和单次识别准确率曲线见：`E:\bci\YuEEG\Paradigm\data_save\piano_compare\sgbj\analysis\piano_paradigm_compare_12\piano_paradigm_compare_weighted_and_single_accuracy.md`。首次三连确认准确率（按目标频率）见：`E:\bci\YuEEG\Paradigm\data_save\piano_compare\sgbj\analysis\piano_paradigm_compare_12\piano_paradigm_compare_first_three_same_accuracy_by_frequency.png`。
