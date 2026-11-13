# -*- coding: utf-8 -*-
"""共享硬件、协议、采样与信号分析参数。"""

# 串口及采集设备
DEFAULT_PORT = "COM7"  # 默认连接的设备串口号，可按实际端口修改
BAUD_RATE = 921600  # 上位机与 v2.ino 通信使用的波特率
SAMPLE_RATE = 500  # 下位机 EEG 数据的目标采样率，单位 Hz
CHANNEL_COUNT = 8  # 每帧包含的 EEG 通道数
CHANNEL_NAMES = ("T5", "P3", "Pz", "P4", "T6", "O1", "Oz", "O2")  # CH1–CH8 的显示名称
OCCIPITAL_CHANNELS = {"O1": 5, "Oz": 6, "O2": 7}  # CH6–CH8 的 0 起始索引

# 实时波形窗口快捷键：模式、缩放和睁闭眼标记使用不同按键。
WAVEFORM_HOTKEY_NORMAL = "a"       # 正常采集模式
WAVEFORM_HOTKEY_SELFTEST = "b"     # 下位机内部自检模式
WAVEFORM_HOTKEY_IMPEDANCE = "c"    # 阻抗估算模式
WAVEFORM_HOTKEY_AUTO_SCALE = "d"   # 启用自动纵轴缩放
WAVEFORM_HOTKEY_FIXED_SCALE = "e"  # 固定纵轴量程
WAVEFORM_HOTKEY_EYES_OPEN = "o"    # 标记睁眼 α 记录
WAVEFORM_HOTKEY_EYES_CLOSED = "v"  # 标记闭眼 α 记录
WAVEFORM_BUTTON_X_POSITIONS = (0.04, 0.16, 0.28, 0.40, 0.52)  # 五个波形窗口按钮在图窗中的横向位置（0–1）

# v2.ino 的固定帧：AA 55 + 8 个 little-endian float32（伏特）+ 5A。
HEADER = b"\xAA\x55"  # 二进制数据帧的两字节包头
TAIL = 0x5A  # 二进制数据帧的单字节包尾
FRAME_SIZE = 35  # 完整帧总长度：2 字节包头 + 32 字节载荷 + 1 字节包尾
PAYLOAD_FORMAT = "<8f"  # 载荷格式：8 个 little-endian IEEE-754 float32，单位 V

# 下位机单字节模式命令
CMD_CONTINUOUS = b"1"  # 请求下位机进入连续 EEG 采集模式
CMD_IMPEDANCE = b"2"  # 请求下位机进入阻抗测量模式
CMD_SELFTEST = b"3"  # 请求下位机进入内部自检信号模式

# 实时波形显示和滤波参数
WINDOW_SECONDS = 10  # 绘图缓存显示的最长时长
ANIMATION_INTERVAL_MS = 5  # Matplotlib 界面刷新间隔
FILTER_LOW_HZ = 4.0  # 正常采集波形显示带通下限
FILTER_HIGH_HZ = 20.0  # 正常采集波形显示带通上限
BROADBAND_LOW_HZ = 1.0  # 自检/阻抗模式显示带通下限
BROADBAND_HIGH_HZ = 40.0  # 自检/阻抗模式显示带通上限
DISPLAY_SCALE = 1e6  # 固件单位 V，绘图/质量指标换算为 µV
DISPLAY_UNIT = "µV"  # 波形纵轴单位
FIXED_Y_LIMIT_UV = 30  # 固定量程的纵轴半幅
MIN_PEAK_TO_PEAK = None  # 配置后启用低幅值质量提示，单位 µV
MAX_PEAK_TO_PEAK = None  # 配置后启用高幅值质量提示，单位 µV
CLIP_LEVEL = None  # 配置后启用削顶检测阈值，单位 µV
CLIP_RATIO_LIMIT = 0.01  # 达到削顶阈值的样本比例告警门限

# α 功率记录参数（Welch PSD 积分）
ALPHA_LOW_HZ = 8.0  # α 频带下限
ALPHA_HIGH_HZ = 13.0  # α 频带上限
ALPHA_WINDOW_SECONDS = 2.0  # 单次 Welch 功率计算窗口
ALPHA_UPDATE_SECONDS = 0.5  # α 功率刷新间隔
ALPHA_RECORD_SECONDS = 1.0  # α 记录采样间隔
ALPHA_RECORD_DIRECTORY = "data_save"  # α CSV 保存目录（相对于项目根目录）
ALPHA_RECORD_FILE_PREFIX = "alpha_comparison"  # α CSV 文件名前缀

# v2.ino 阻抗模式 LOFF 设置：24 nA 峰值、31.2 Hz 激励
LEADOFF_FREQUENCY_HZ = 31.2  # 阻抗估算所用 LOFF 激励频率，单位 Hz
LEADOFF_CURRENT_PEAK_A = 24e-9  # LOFF 激励电流峰值，单位 A
IMPEDANCE_ACTIVE_CHANNEL_INDICES = (1, 2, 3, 5, 6, 7)  # 当前阻抗激励：CH2–CH4、CH6–CH8
IMPEDANCE_WINDOW_SECONDS = 4.0  # 阻抗估算至少需要的采样窗口时长
IMPEDANCE_FILTER_LOW_HZ = 1.0  # 阻抗模式显示带通滤波下限，单位 Hz
IMPEDANCE_FILTER_HIGH_HZ = 40.0  # 阻抗模式显示带通滤波上限，单位 Hz

# 自检信号与判定阈值；样本单位由调用方指定为 mV
SELF_TEST_PEAK_MV = 1.875  # 自检信号理论单边峰值，单位 mV
SELF_TEST_P2P_MV = 2 * SELF_TEST_PEAK_MV  # 自检信号理论峰峰值，单位 mV
P2P_TOLERANCE = 0.30  # 实测峰峰值相对理论值的最大允许偏差比例
STD_MIN_MV = 0.4  # 自检时各通道标准差的最低允许值，单位 mV
CHANNEL_SPREAD_MAX_MV = 0.8  # 自检时各通道峰峰值最大允许差异，单位 mV
FREQ_MIN, FREQ_MAX = 0.3, 5.0  # 自检方波频率的允许范围，单位 Hz
SELFTEST_SECONDS = 3.0  # 自检子命令默认采样时长，单位秒
FIRST_FRAME_TIMEOUT = 15.0  # 切换模式后等待首个有效数据帧的最长时间，单位秒
POST_CMD_DELAY = 0.4  # 发送模式命令后等待设备稳定的时间，单位秒

# 连续采集判读阈值
RAIL_V = 0.1875  # ADS1299 当前增益设置下的满量程电压，单位 V
RAIL_RATIO = 0.95  # 达到满量程此比例时判为输入贴轨
NOISE_STD_MIN_UV = 0.5  # 连续采集中标准差低于此值时提示信号过弱，单位 µV
NOISE_STD_MAX_UV = 200.0  # 连续采集中标准差高于此值时提示噪声过大，单位 µV
LINE_NOISE_WARN_RATIO = 0.30  # 50 Hz 能量占比告警门限
CONTINUOUS_SECONDS = 5.0  # 连续采集子命令默认采样时长，单位秒

# SSVEP 主程序和可选响应监视器参数
SSVEP_DEFAULT_CHANNEL_MAPPING = (1, 2, 3, 5, 6, 7)  # CH2–CH4、CH6–CH8
SSVEP_DATA_LENGTH = 20000  # Qt 串口线程环形缓存样本数
SSVEP_UPDATE_INTERVAL_MS = 30  # 串口状态信号更新间隔
SSVEP_NOTCH_FREQ_HZ = 50.0  # SSVEP 采集信号的陷波中心频率，单位 Hz
SSVEP_NOTCH_QUALITY_FACTOR = 30  # 陷波器 Q 值，控制陷波带宽
SSVEP_DISPLAY_REFRESH_RATE_HZ = 60.0  # 当前电脑显示刷新率；刺激计时器据此设置刷新间隔（Hz）
SSVEP_TARGET_FREQUENCIES_HZ = (6, 6.67, 10, 8.57)  # 四个刺激目标频率，单位 Hz
SSVEP_TRIAL_DURATION_SECONDS = 4  # 每轮刺激持续时间，单位秒
SSVEP_TAIL_SECONDS = 0.14  # 刺激结束后继续等待 EEG 数据的时长，单位秒
SSVEP_LATENCY_SECONDS = 0.5  # 跳过刺激开始后 0.5 秒，仅使用后续 EEG 数据进行识别
SSVEP_WARMUP_TIMEOUT_SECONDS = 15.0  # 等待串口数据预热的最长时间，单位秒
SSVEP_USE_SQUARE_WAVE = False  # True 使用方波调制，False 使用正弦调制
SSVEP_ADAPTIVE_MIN_WINDOW_SECONDS = 1.0  # 开始在线识别前至少累计的数据时长
SSVEP_ADAPTIVE_UPDATE_INTERVAL_SECONDS = 0.25  # 每累计多少新数据重新分类一次

# 钢琴键盘 SSVEP 独立演示参数
PIANO_SSVEP_TARGET_FREQUENCIES_HZ = (6.0, 6.67, 7.5, 8.57, 9.0, 10.0, 11.0)  # C4–B4 对应频率，单位 Hz
PIANO_DISPLAY_REFRESH_RATE_HZ = 60  # 钢琴刺激界面的帧率上限
PIANO_CHORD_PROGRESSION = ("C", "F", "C", "F", "C", "G", "C", "C", "F", "C", "G", "C")  # 《小星星》伴奏和弦序列
PIANO_MELODY_ENABLED = True  # 旋律默认开启，可单独关闭；和弦伴奏始终播放
PIANO_ACCOMPANIMENT_GAIN = 0.45  # 分解和弦伴奏音量增益
PIANO_MELODY_GAIN = 2  # 旋律音量增益
PIANO_MELODY_MEASURES = (
    ("C4", "C4", "G4", "G4"), ("A4", "A4", "G4", None),
    ("F4", "F4", "E4", "E4"), ("D4", "D4", "C4", None),
    ("G4", "G4", "F4", "F4"), ("E4", "E4", "D4", None),
    ("G4", "G4", "F4", "F4"), ("E4", "E4", "D4", None),
    ("C4", "C4", "G4", "G4"), ("A4", "A4", "G4", None),
    ("F4", "F4", "E4", "E4"), ("D4", "D4", "C4", None),
)  # 《小星星》右手旋律，None 表示该拍延音

# FBCCA-SVM 对比实验参数
SSVEP_SVM_ENABLED = False
SSVEP_SVM_KERNEL = "rbf"
SSVEP_SVM_C = 10.0
SSVEP_SVM_GAMMA = "scale"
SSVEP_SVM_CONFIDENCE_THRESHOLD = 0.0
SSVEP_SVM_FEATURE_MODE = "fused"
SSVEP_SVM_FEATURE_VERSION = 1
SSVEP_SVM_MODEL_FILENAME = "ssvep_fbcca_svm.joblib"
SSVEP_SVM_DATA_DIRECTORY = "data_save"
SSVEP_SVM_DATA_FILENAME = "ssvep_training_data.npz"
SSVEP_SVM_HOLDOUT_DATA_FILENAME = "ssvep_holdout_data.npz"
SSVEP_SVM_TIME_WINDOWS_SECONDS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
SSVEP_SVM_CV_FOLDS = 5
SSVEP_SVM_RANDOM_SEED = 20261110
SSVEP_SVM_NUM_HARMONICS = 4
SSVEP_SVM_NUM_FILTERBANKS = 4
SSVEP_SVM_GRID_C = (0.1, 1.0, 10.0, 100.0)
SSVEP_SVM_GRID_GAMMA = ("scale", 0.001, 0.01, 0.1, 1.0)
