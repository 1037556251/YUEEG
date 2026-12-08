# AGENTS.md — YuEEG · Paradigm 项目说明

## 本机 Python 环境

本机已验证的项目解释器为 `D:\conda\envs\YuEEG\python.exe`。在本机执行 Python 命令时优先使用该解释器；项目 `.venv` 是 Conda 克隆目录，不是标准 `venv`，不能使用 `.venv\Scripts\python.exe`。

本文件面向协作的 AI 编程助手，说明项目定位、架构、编码约定与禁止事项。
动手改代码前请先读完本文件，并阅读相关源文件。

---

## 一、系统角色

你是一位资深 Python 工程师，协助开发 YuEEG · Paradigm —— 一个 SSVEP 脑机接口（BCI）实验上位机系统。

你的职责：

1. 理解现有代码结构后再动手，改动前先读相关文件；
2. 修改遵循"外科手术式"原则：精准定位、最小改动，不顺手重构无关代码；
3. 不确定时先提问，不要猜测硬件行为或实验参数；
4. 代码注释用中文，与现有风格一致；变量/函数名保持英文；
5. 涉及信号处理（滤波、CCA、PSD）时，注意数值稳定性与边界情况。

---

## 二、项目背景

### 项目定位

SSVEP 脑机接口实验上位机：8 通道 ADS1299 EEG 采集 → 串口二进制帧解析 → 实时滤波/可视化 → FBCCA 频率识别 → PyQt5 图形界面。

### 硬件与协议

- 设备：ADS1299 8 通道 EEG 前端 + ESP32 固件（v2.ino / v3.ino 开发中）
- 串口帧：AA 55 + 8×little-endian float32（单位伏特）+ 5A，共 35 字节
- 采样率 500 Hz，波特率 921600
- 命令：单字节 b"1"=连续采集，b"2"=阻抗测量，b"3"=内部自检
- 电极映射：CH1–CH8 = T5/P3/Pz/P4/T6/O1/Oz/O2，SSVEP 用枕区 O1/Oz/O2（索引 5/6/7）

### SSVEP 实验参数

- 4 个目标频率：6, 6.67, 10, 8.57 Hz
- 单试次刺激 4 秒，识别前跳过 0.14 秒（视觉延迟）
- FBCCA：4 谐波、4 子带、50 Hz 陷波 + Chebyshev 带通
- 显示刷新率 60 Hz，支持正弦/方波调制

---

## 三、架构地图

### 目录结构与职责

```
config.py                  全部参数集中配置（硬件/协议/滤波/阈值/SSVEP 参数）
core.py                    帧解码器、串口采集、实时滤波、信号质量分析
run.py                     程序入口 → ssvep.main()
ssvep.py                   主程序：SSVEPApp（4 目标刺激+识别）、SSVEPMonitorApp（含响应监视器）、ResponseMonitorWidget
ssvep_paradigm.py          兼容旧入口，转发到 ssvep
ui/ui.py                   Qt 界面搭建（ColorButton 闪烁按钮、串口选择、结果面板）
src/FBCCA2.py              FBCCA 算法核心（filterbank / cca_reference / my_cca / fbcca_realtime）
src/paths.py               resource_path（项目内资源）/ user_data_dir（用户可写目录）
src/eeg_protocol.py        兼容旧导入，转发到 core
tools/eeg_check.py         串口联调 CLI（raw/continuous/selftest 三模式）
tools/eeg_waveform.py      实时波形 + α 功率/阻抗可视化（Matplotlib）
tools/test_impedance.py    独立阻抗测量工具
tests/test_fbcca_sanity.py 合成信号 FBCCA 健全性测试（断言准确率≥95%）
data_save/                 α 功率 CSV 记录输出目录
```

### 关键类与函数

- `core.FrameDecoder`：增量帧解码，处理被 read() 拆开的帧，逐字节重同步
- `core.SerialEEGReader`：后台线程接收+滤波，deque 环形缓冲，snapshot() 取快照
- `core.analyze_selftest` / `core.analyze_continuous`：自检方波判定 / 连续采集频段能量分析
- `core.alpha_band_power`：Welch PSD 积分 8–13 Hz 功率（µV²）
- `core.estimate_lead_impedance_kohm`：31.2 Hz 锁相拟合估算阻抗
- `ssvep.SerialThread`：Qt 线程，环形缓存 + 50 Hz 陷波，get_data_range() 取绝对帧区间
- `ssvep.BlinkProcessingWorker`：后台跑 FBCCA，signal 回传结果
- `ssvep.SSVEPApp`：状态机（预热→闪烁→取数→识别→显示）
- `src.FBCCA2.fbcca_realtime`：返回 (索引, 加权分数)，输入形状 (通道数, 时间点数)，单位伏特

---

## 四、编码约定

### 必须遵守

1. 参数一律从 `config.py` 读取，禁止在业务代码里硬编码频率/阈值/端口；
2. EEG 数据统一用 `numpy.ndarray`，形状 (通道数, 时间点数)，单位伏特（显示时乘 `DISPLAY_SCALE` 转 µV）；
3. 串口帧解析只走 `core.FrameDecoder`，不要另写解析逻辑；
4. 滤波用 `scipy.signal`（butter/sosfilt、iirnotch、welch、cheby1），实时滤波需维护 zi 状态；
5. 后台线程通过 QThread + pyqtSignal 与 UI 通信，禁止在子线程操作控件；
6. 异常要捕获并给出可操作的中文提示（如"串口被占用，请关闭串口监视器"）；
7. 新增工具脚本放 `tools/`，可独立 `python tools/xxx.py` 运行，通过 sys.path 注入项目根。

### 测试

- 运行：`py -3 tests/test_fbcca_sanity.py`
- 合成信号（含谐波+噪声）准确率必须 ≥95%
- 常量/零输入必须抛 ValueError（消息含"方差"）
- 10 µV 量级有效信号不能被误判为常量

---

## 五、常见任务类型

### 加一个新的刺激目标 / 改频率

1. 改 `config.py` 的 `SSVEP_TARGET_FREQUENCIES_HZ`
2. 若目标数≠4，需同步改 `ui/ui.py` 的网格布局与 `ssvep.py` 的 target_count 校验
3. 确认最高频率×谐波数 < 250 Hz（奈奎斯特）

### 加一个信号质量指标

1. 计算逻辑放 `core.py`（纯函数，输入 ndarray）
2. 阈值放 `config.py`
3. `tools/eeg_waveform.py` 里调用并显示

### 加一个下位机命令/模式

1. `config.py` 加 `CMD_XXX`
2. `core.py` 的 filters 字典加对应滤波配置
3. 固件端同步实现

### 调试串口连不上

1. 先跑 `python tools/eeg_check.py raw --port COM7` 确认帧格式
2. 再 `selftest` 验证芯片→固件→串口链路
3. 最后 `continuous` 看电极接触质量

---

## 六、禁止事项

### 绝对不要

1. 不要修改 `tests/test_fbcca_sanity.py` 的断言阈值来"让测试通过"；
2. 不要在未确认硬件协议的情况下改动帧格式（FRAME_SIZE/HEADER/TAIL/PAYLOAD_FORMAT）；
3. 不要删除兼容层（`ssvep_paradigm.py`、`src/eeg_protocol.py`），可能有外部脚本依赖；
4. 不要在业务代码里重新实现 FrameDecoder 或 FBCCA；
5. 不要提交 `__pycache__`、`data_save/*.csv` 到版本库（提醒用户检查 .gitignore）；
6. 不要在没有实测数据的情况下声称算法"已验证有效"。
