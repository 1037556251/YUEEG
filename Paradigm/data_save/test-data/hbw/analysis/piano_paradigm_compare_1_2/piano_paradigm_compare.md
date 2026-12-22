# 钢琴块刺激模式离线对比

结果基于采集的连续 EEG 离线重切窗，不代表现场完整实验验证。

- 本次参与比较：circles；未提供：block、ring。
- 采集任务：七频率随机单目标采集；白键目标顺序：C、D、E、F、G、A、B；每键计划采集 10 次
- 根音目标：C、D、E、F、G、A、B；频率：8.25, 9.167, 10.313, 11, 11.786, 13.75, 15 Hz
- 更新间隔：0.250s；视觉延迟：0.140s；采样率：500 Hz
- NPZ 同时保存原始 EEG（`eeg_raw`）和串口线程 50 Hz 陷波后 EEG（`eeg`）；离线 FBCCA 使用后者以匹配在线处理。
- FBCCA 谐波数：2；滤波子带数：5。
- ITR 决策时长按视觉延迟加分析窗长，并向上取整到更新周期；未计入试次间停顿及目标切换时间。
- 各范式独立统计所有完整采集试次；同一白键的 10 次重复各自计入准确率和 ITR，错误判断不会触发补采。

## FBCCA

| 窗口(s) | circles 正确数 | circles 准确率 | circles ITR (bit/min) |
|---:|:---:|---:|---:|
| 1.50 | 44/70 | 0.6286 | 30.70 |
| 1.75 | 46/70 | 0.6571 | 29.81 |
| 2.00 | 51/70 | 0.7286 | 33.66 |
| 2.25 | 55/70 | 0.7857 | 36.09 |
| 2.50 | 60/70 | 0.8571 | 40.29 |
| 2.75 | 60/70 | 0.8571 | 36.93 |
| 3.00 | 65/70 | 0.9286 | 41.57 |

加权结果和单次识别准确率曲线见：`E:\bci\YuEEG\Paradigm\data_save\piano_compare\hbw\analysis\piano_paradigm_compare_1_2\piano_paradigm_compare_weighted_and_single_accuracy.md`。首次三连确认准确率（按目标频率）见：`E:\bci\YuEEG\Paradigm\data_save\piano_compare\hbw\analysis\piano_paradigm_compare_1_2\piano_paradigm_compare_first_three_same_accuracy_by_frequency.png`。
