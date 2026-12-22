# -*- coding: utf-8 -*-
"""共享硬件、协议、采样与信号分析参数。"""

# ==================== 常用实验参数 ====================
DEFAULT_PORT = "COM7"  # 默认串口；改成设备所在端口后程序从该端口采集 EEG。
SSVEP_DEFAULT_CHANNEL_MAPPING = (1, 2, 3, 5, 6, 7)  # 默认使用 CH2–CH4、CH6–CH8；改索引会改变 FBCCA 输入通道。
SSVEP_DISPLAY_REFRESH_RATE_HZ = 320  # 刺激刷新目标 Hz；应匹配显示器刷新率以控制刺激时序。
SSVEP_TARGET_FREQUENCIES_HZ = (6, 6.67, 10, 8.57)  # FBCCA 候选频率 Hz；改变后刺激类别和识别候选需同步。
SSVEP_JFPM_PHASES_RAD = (0.0, 1.5707963267948966, 3.141592653589793, 4.71238898038469)  # JFPM 固定参考初相；目标频率顺序须与 SSVEP_TARGET_FREQUENCIES_HZ 一致。
SSVEP_TRIAL_DURATION_SECONDS = 4  # 单轮刺激秒数；调大增加分析数据量但试次更长。
SSVEP_TAIL_SECONDS = 0.14  # 试次后额外取数秒数；调大可收集更多结束阶段数据。
SSVEP_LATENCY_SECONDS = 0.5  # 起始丢弃秒数；调大减少刺激瞬态但缩短识别数据窗。
SSVEP_WARMUP_TIMEOUT_SECONDS = 15.0  # 串口预热超时秒；调大容忍设备更慢启动。
SSVEP_USE_SQUARE_WAVE = False  # True 方波、False 正弦；改变刺激波形及谐波特征。
SSVEP_ADAPTIVE_MIN_WINDOW_SECONDS = 1.0  # 在线分类最短数据窗秒；调大更稳但首次结果更迟。
SSVEP_ADAPTIVE_UPDATE_INTERVAL_SECONDS = 0.25  # 分类更新间隔秒；调小更新更频繁、计算量更大。

# ==================== 钢琴实验与音频 ====================
PIANO_SSVEP_TARGET_FREQUENCIES_HZ = (8.0, 8.6486, 9.4118, 10.6667, 11.4286, 12.3077, 13.3333) #  C4–B4 七个白键依次对应的唯一刺激频率 Hz；按 320 Hz 帧格取 f=320/n（n=40,37,34,30,28,26,24），周期为整数帧、6 个目标占空比正好 50%，最小间距 0.649 Hz；2f 落在 16.0–26.7 Hz，均在 4–28 Hz 子带内，且 2f/3f 不撞本表任何基频。
PIANO_TARGET_DISPLAY_ORDER = (0, 4, 1, 5, 2, 6, 3)  # 白键屏幕位置→频率索引；高低频交替成 8.00/11.43/8.65/12.31/9.41/13.33/10.67，相邻两键差最小 2.67 Hz，远离 1~2 Hz 拍频。
PIANO_DISPLAY_REFRESH_RATE_HZ = SSVEP_DISPLAY_REFRESH_RATE_HZ  # 刺激循环帧率上限；需与显示器刷新率匹配以获得稳定帧时序。
PIANO_MELODY_ENABLED = True  # True 默认播放旋律，False 默认静音；界面开关可单独控制。
PIANO_ACCOMPANIMENT_GAIN = 1  # 分解和弦采样增益；调低伴奏更轻，调高伴奏更突出。
PIANO_MELODY_GAIN = 2  # 旋律采样增益；调高旋律更响，过大可能导致音频削波失真。
PIANO_BETA_WINDOW_SECONDS = 1.0  # Beta 与钢琴累计识别的最短有效 EEG 窗长；起始跳过段另计。
PIANO_BETA_START_DELAY_SECONDS = 0.5  # 每个 Beta 分类周期从刺激起点跳过的时长。
PIANO_BETA_UPDATE_INTERVAL_SECONDS = 0.25  # Beta 与钢琴累计识别的分类检查间隔秒。
PIANO_BETA_CONFIRMATIONS = 4  # 连续相同分类次数，达到后才将和弦送入延迟播放队列。
PIANO_BETA_REFRACTORY_SECONDS = 0.5  # Beta 模式确认后的最短再次触发间隔秒。
PIANO_BETA_AUDIO_DELAY_SECONDS = 0.5 # Beta 模式稳定识别后到音频触发的固定延迟秒数。

# ==================== 钢琴采集与离线分析 ====================
PIANO_COMPARE_WINDOW_SECONDS = 1.0  # 对比采集模式在线 FBCCA 窗口秒数。
PIANO_COMPARE_UPDATE_INTERVAL_SECONDS = 0.25  # 对比采集模式在线判别间隔秒。
PIANO_COMPARE_CAPTURE_INTERVAL_MS = 100  # 从串口环形缓存复制原始 EEG 的定时周期毫秒。
PIANO_COMPARE_LATENCY_SECONDS = 0.5  # 离线评估每个白键试次时跳过的视觉起始延迟秒数。
PIANO_COMPARE_TIME_WINDOWS_SECONDS = (1,1.25,1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)  # 固定窗与首次三连累计观察时长共用配置，单位秒。
PIANO_COMPARE_SINGLE_START_SECONDS = 0.0  # 离线单窗准确率曲线的首窗起点，相对视觉延迟后试次起点。
PIANO_COMPARE_SINGLE_END_SECONDS = 3.0  # 离线单窗准确率曲线的末端观察时长。
PIANO_COMPARE_SINGLE_WINDOW_SECONDS = 1  # 在线随机采集首个累计窗口长度；之后按更新间隔递增。
PIANO_COMPARE_CONFIRMATIONS = 5  # 三范式采集的连续相同判决次数，达到后才锁定本次试次结果。
PIANO_COMPARE_DATA_DIRECTORY = "data_save/piano_compare"  # 对比采集 NPZ 数据保存目录。
PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY = 3  # 三范式采集时每个白键的固定重复次数。
PIANO_SINGLE_TARGET_FREQUENCIES_HZ = PIANO_SSVEP_TARGET_FREQUENCIES_HZ # 随机单目标采集使用的七个目标频率 Hz。
PIANO_SINGLE_TARGET_REPETITIONS = 10  # 随机单目标采集中每个目标的重复次数。
PIANO_SINGLE_TARGET_LATENCY_SECONDS = 0.5  # 随机采集在线窗口跳过视觉起始延迟秒数。

# ==================== FBCCA 参数 ====================
FBCCA_SUB_BANDS_HZ = ((5.0, 30.0), (8.0, 30.0), (12.0, 30.0), (14.0, 30.0)) # 钢琴七目标 FBCCA 子带低/高截止频率；增减元组即可改变子带数量。
FBCCA_NUM_HARMONICS = 2  # 通用四目标 FBCCA 谐波数。
FBCCA_NUM_FILTERBANKS = 4  # 通用四目标 FBCCA 使用前四个已配置子带。
PIANO_SSVEP_NUM_HARMONICS = 2  # 钢琴七目标 FBCCA/JFPM 使用的谐波数。
PIANO_SSVEP_NUM_FILTERBANKS = len(FBCCA_SUB_BANDS_HZ)  # 钢琴七目标使用 FBCCA 子带的全部。
PIANO_SSVEP_TARGET_PHASES_RAD = (0.0000, 2.6928, 5.3856, 1.7952, 4.4880, 0.8976, 3.5904)  # JFPM 初相（弧度，对应 C4–B4）；按 2πk/7 取步长 3 的排列，使相邻频率相位差最大。仅 PIANO_USE_JFPM_PHASES 打开时生效。
PIANO_USE_JFPM_PHASES = False  # 启动时的默认值；运行期由钢琴控制台的「识别算法」下拉统一接管（选 JFPM 才按初相闪）。
PIANO_JFPM_LATENCY_SECONDS = 0.20  # 刺激到枕区响应的延迟；相位参考按 2πfτ 前移，τ 要用实测数据扫一遍再定。
PIANO_JFPM_NUM_HARMONICS = 3  # 相位敏感解码的谐波数；50% 占空比方波只有奇次谐波（1、3、5…），用 2 是白占一个。
PIANO_USE_JFPM_DECODER = False  # 启动时的默认值；运行期跟着下拉走。选 JFPM 时渲染初相与相位敏感解码同时打开，选 FBCCA 时两者都关。

# ==================== 刺激范式外观 ====================
STIMULUS_PARADIGM = "block"  # 默认使用方块闪烁；可通过 --paradigm 切换为牛顿环或圆形刺激。
PIANO_BLOCK_STIMULUS_SIZE_SCALE = 0.8  # 钢琴界面方块刺激当前宽高缩放比例；0.70 表示各缩小 30%。
PIANO_CIRCLES_STIMULUS_SIZE_SCALE = 1.30  # 圆形加八点整体缩放比；1920x1080 下外接直径 158px、发光面积约为 1.0 档的 1.73 倍，再大会被黑键盖住（键中心到黑键边缘仅 79.5px）。
NEWTON_RING_RM = 5.3  # 牛顿环有效径向范围；边界外使用中灰。
NEWTON_RING_GRID_STEP = 0.01  # 牛顿环参考网格步长；图像按显示区域尺寸采样。
NEWTON_RING_C = 6.0  # 空间相位系数；灰度对比度由下方独立参数控制。
NEWTON_RING_CONTRAST = 1.0  # 牛顿环对比度，限制在 0 到 1。
NEWTON_RING_RADIUS_FRACTION = 0.44  # 刺激半径占目标区域短边比例。
NEWTON_RING_MARKER_DIAMETER_FRACTION = 0.90  # 钢琴键内牛顿环直径占琴键短边比例。
NEWTON_RING_PHASE_OFFSET = 0.0  # 牛顿环相位偏移，单位弧度。
NEWTON_RING_REFRESH_RATE_HZ = SSVEP_DISPLAY_REFRESH_RATE_HZ  # 环形刺激离散帧的配置刷新率。

# ==================== 串口、硬件与协议 ====================
BAUD_RATE = 921600  # 串口波特率；必须与固件一致，否则会丢帧或无法解析。`````````````````````
SAMPLE_RATE = 500  # 采样率 Hz；影响频谱计算、滤波频率换算和时间窗所含样本数。
CHANNEL_COUNT = 8  # 每帧通道数；必须与固件帧载荷一致，否则解包失败。
CHANNEL_NAMES = ("T5", "P3", "Pz", "P4", "T6", "O1", "Oz", "O2")  # 按通道顺序显示名称；调整顺序会改变图表标签。
OCCIPITAL_CHANNELS = {"O1": 5, "Oz": 6, "O2": 7}  # 枕区通道的 0 起始索引；决定 SSVEP/α 分析使用哪些 EEG 通道。
HEADER = b"\xAA\x55"  # 帧同步头；必须匹配固件，否则接收端无法找到帧起点。
TAIL = 0x5A  # 帧结束标志；必须匹配固件，否则完整帧校验失败。
FRAME_SIZE = 35  # 帧字节数；必须等于包头、载荷、包尾长度之和，否则解包失步。
PAYLOAD_FORMAT = "<8f"  # 载荷解码格式；< 表示小端、8f 表示 8 个 float32，单位 V。
CMD_CONTINUOUS = b"1"  # 连续采集命令；发送后下位机持续输出 EEG 帧。
CMD_IMPEDANCE = b"2"  # 阻抗测量命令；发送后下位机输出电极阻抗激励数据。
CMD_SELFTEST = b"3"  # 自检命令；发送后下位机输出内部测试信号。

# ==================== 界面与实时波形显示 ====================
WAVEFORM_HOTKEY_NORMAL = "a"       # 正常采集快捷键；修改后需按新键切回 EEG 模式。
WAVEFORM_HOTKEY_SELFTEST = "b"     # 自检模式快捷键；切换后显示下位机自检波形。
WAVEFORM_HOTKEY_IMPEDANCE = "c"    # 阻抗模式快捷键；切换后按阻抗滤波参数显示信号。
WAVEFORM_HOTKEY_AUTO_SCALE = "d"   # 自动缩放快捷键；启用后纵轴范围随信号幅值变化。
WAVEFORM_HOTKEY_FIXED_SCALE = "e"  # 固定量程快捷键；启用后纵轴使用 FIXED_Y_LIMIT_UV。
WAVEFORM_HOTKEY_EYES_OPEN = "o"    # 睁眼标记快捷键；写入 α 功率记录的状态列。
WAVEFORM_HOTKEY_EYES_CLOSED = "v"  # 闭眼标记快捷键；写入 α 功率记录的状态列。
WAVEFORM_BUTTON_X_POSITIONS = (0.04, 0.16, 0.28, 0.40, 0.52)  # 按钮横向归一化位置；改数值可移动按钮，范围 0–1。
WINDOW_SECONDS = 10  # 波形可视时间窗秒数；增大后显示历史更长但缓存与绘图负担增加。
ANIMATION_INTERVAL_MS = 5  # 刷新间隔毫秒；减小可更频繁更新，但会增加 CPU/GPU 占用。
DISPLAY_SCALE = 1e6  # V 到 µV 的显示倍率；波形纵轴换算为 µV。
DISPLAY_UNIT = "µV"  # 波形纵轴单位标签；仅改变显示文字，不改变信号数据。
FIXED_Y_LIMIT_UV = 30  # 固定纵轴半幅 µV；调大显示范围更宽、波形看起来更矮。

# ==================== 滤波与信号分析 ====================
FILTER_LOW_HZ = 4.0  # 正常采集带通下限 Hz；调高会去除更多低频成分。
FILTER_HIGH_HZ = 40  # 正常采集带通上限 Hz。
BROADBAND_LOW_HZ = FILTER_LOW_HZ  # 自检/阻抗显示带通下限 Hz；调高会抑制更慢的漂移。
BROADBAND_HIGH_HZ = FILTER_HIGH_HZ  # 自检/阻抗显示带通上限 Hz；调低会过滤更多高频噪声。
SSVEP_DATA_LENGTH = 20000  # 环形缓存容量样本；增大可保留更长历史但占用更多内存。
SSVEP_UPDATE_INTERVAL_MS = 30  # 状态更新间隔 ms；减小更新更及时但 UI 信号更频繁。
SSVEP_NOTCH_FREQ_HZ = 50.0  # 陷波中心频率 Hz；按当地电网频率设置以抑制工频干扰。
SSVEP_NOTCH_QUALITY_FACTOR = 10  # 陷波 Q 值；调大陷波更窄，调小抑制频带更宽。
PIANO_COMPARE_BANDPASS_LOW_HZ =FILTER_LOW_HZ  # 钢琴对比采集与离线分析带通下限 Hz。
PIANO_COMPARE_BANDPASS_HIGH_HZ = FILTER_HIGH_HZ  # 钢琴对比采集与离线分析带通上限 Hz。
# ==================== 采集信号质量检查 ====================
EEG_NOISE_PLOT_START_SECONDS = 1  # 噪声检查图分析段起点，相对刺激开始时间。
EEG_NOISE_PLOT_END_SECONDS = 3  # 噪声检查图分析段终点，相对刺激开始时间。
ALPHA_LOW_HZ = 8.0  # α 分析频带下限 Hz；调高会排除较低频的 α 成分。
ALPHA_HIGH_HZ = 13.0  # α 分析频带上限 Hz；调低会排除较高频的 α 成分。
ALPHA_WINDOW_SECONDS = 2.0  # Welch 分析窗秒数；调大频率分辨率更高但响应更慢
# 。
ALPHA_UPDATE_SECONDS = 0.5  # α 功率刷新间隔秒；调小显示更及时但计算更频繁。
ALPHA_RECORD_SECONDS = 1.0  # CSV 记录间隔秒；调小会产生更密集的时间序列数据。
ALPHA_RECORD_DIRECTORY = "data_save"  # CSV 输出目录；修改后记录文件写到新目录。
ALPHA_RECORD_FILE_PREFIX = "alpha_comparison"  # CSV 文件名前缀；改变后新记录使用新的命名前缀。

# ==================== 阻抗测量 ====================
LEADOFF_FREQUENCY_HZ = 31.2  # LOFF 激励频率 Hz；应与固件一致，否则锁相阻抗估算偏差增大。
LEADOFF_CURRENT_PEAK_A = 24e-9  # LOFF 峰值电流 A；直接影响由测得电压换算出的阻抗值。
PIANO_COMPARE_NOTCH_FREQ_HZ = LEADOFF_FREQUENCY_HZ  # 历史钢琴数据离线抑制 LOFF 时复用实际激励频率。
PIANO_COMPARE_NOTCH_Q = 150.0  # 历史钢琴数据离线 LOFF 陷波品质因数，窄带以保护邻近目标谐波。
IMPEDANCE_ACTIVE_CHANNEL_INDICES = (1, 2, 3, 5, 6, 7)  # v2 阻抗模式排除已停用的 CH1、CH5。
IMPEDANCE_WINDOW_SECONDS = 4.0  # 阻抗估算窗口秒；调大可增加拟合样本数但更新变慢。
EEG_WEAR_CHECK_WINDOW_SECONDS = 4.0  # 佩戴检查波形、频谱和目标频率 SNR 的滚动窗口秒数。
EEG_WEAR_CHECK_UPDATE_INTERVAL_MS = 500  # 佩戴检查窗口刷新间隔毫秒。
EEG_WEAR_CHECK_SPECTRUM_MAX_HZ = 80.0  # 佩戴检查频谱图横轴上限 Hz，用于观察工频和高频噪声。
EEG_WEAR_CHECK_SPECTRUM_TICK_INTERVAL_HZ = 10.0  # 佩戴检查频谱图横轴刻度间隔 Hz。
EEG_WEAR_CHECK_SNR_NEIGHBOR_BIN_OFFSETS = (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6)  # SNR 邻频背景频点相对目标频点的偏移。
IMPEDANCE_FILTER_LOW_HZ = 1.0  # 阻抗显示带通下限 Hz；调高会抑制更多低频漂移。
IMPEDANCE_FILTER_HIGH_HZ = 40.0  # 阻抗显示带通上限 Hz；需覆盖 LOFF 频率以观察激励成分。

# ==================== 自检与信号质量诊断 ====================
MIN_PEAK_TO_PEAK = None  # 峰峰值下限 µV；设数值后低于它会提示信号幅值过小。
MAX_PEAK_TO_PEAK = None  # 峰峰值上限 µV；设数值后高于它会提示信号幅值过大。
CLIP_LEVEL = None  # 削顶阈值 µV；设数值后用于统计达到该幅值的样本比例。
CLIP_RATIO_LIMIT = 0.01  # 削顶比例告警阈值；调低会更敏感地报告削顶。
SELF_TEST_PEAK_MV = 1.875  # 自检信号理论单边峰值 mV；用于计算理论峰峰值并判定幅值。
SELF_TEST_P2P_MV = 2 * SELF_TEST_PEAK_MV  # 理论峰峰值 mV；随理论单边峰值同步改变。
P2P_TOLERANCE = 0.30  # 峰峰值相对理论值的最大允许偏差比例。
STD_MIN_MV = 0.4  # 自检时各通道标准差的最低允许值，单位 mV。
CHANNEL_SPREAD_MAX_MV = 0.8  # 各通道峰峰值最大允许差异，单位 mV。
FREQ_MIN, FREQ_MAX = 0.3, 5.0  # 自检方波频率的允许范围，单位 Hz。
SELFTEST_SECONDS = 3.0  # 自检子命令默认采样时长，单位秒。
FIRST_FRAME_TIMEOUT = 15.0  # 切换模式后等待首个有效数据帧的最长时间，单位秒。
POST_CMD_DELAY = 0.4  # 发送模式命令后等待设备稳定的时间，单位秒。
RAIL_V = 0.1875  # ADS1299 当前增益下满量程 V；用于识别接近 ADC 电源轨的样本。
RAIL_RATIO = 0.95  # 贴轨比例门限；调低会更早报告饱和，调高则只报告更接近满量程的信号。
NOISE_STD_MIN_UV = 0.5  # 标准差下限 µV；调高会提高“信号过弱”告警敏感度。
NOISE_STD_MAX_UV = 200.0  # 标准差上限 µV；调低会更容易报告噪声过大。
LINE_NOISE_WARN_RATIO = 0.30  # 50 Hz 能量占比上限；调低会更敏感地报告工频干扰。
CONTINUOUS_SECONDS = 5.0  # 连续采集检查时长秒；调大样本更多但检查完成更慢。

# ==================== SVM 分类器 ====================
SSVEP_SVM_ENABLED = False  # 是否启用 SVM 对比分类；True 时使用训练的 SVM 模型参与识别。
SSVEP_SVM_KERNEL = "rbf"  # SVM 核函数；改变会改变非线性决策边界形状。
SSVEP_SVM_C = 10.0  # SVM 正则化强度；调大更贴合训练数据但更易过拟合。
SSVEP_SVM_GAMMA = "scale"  # RBF 核宽度；调大决策边界更局部，调小边界更平滑。
SSVEP_SVM_CONFIDENCE_THRESHOLD = 0.0  # 最低置信度门限；调高会增加拒绝低置信度预测的次数。
SSVEP_SVM_FEATURE_MODE = "fused"  # 特征组合模式；决定分类器读取哪类特征向量。
SSVEP_SVM_FEATURE_VERSION = 1  # 特征格式版本；模型与数据集必须使用相同版本。
SSVEP_SVM_MODEL_FILENAME = "ssvep_fbcca_svm.joblib"  # 模型文件名；修改后程序从新文件名加载模型。
SSVEP_SVM_DATA_DIRECTORY = "data_save"  # 训练数据目录；修改后数据写入指定目录。
SSVEP_SVM_DATA_FILENAME = "ssvep_training_data.npz"  # 训练集文件名；用于保存训练样本与标签。
SSVEP_SVM_HOLDOUT_DATA_FILENAME = "ssvep_holdout_data.npz"  # 留出集文件名；用于独立评估模型表现。
SSVEP_SVM_TIME_WINDOWS_SECONDS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)  # 评估时间窗秒数；增加较长窗口可比较延长观测的效果。
SSVEP_SVM_CV_FOLDS = 5  # 交叉验证折数；增大评估更充分但训练计算时间增加。
SSVEP_SVM_RANDOM_SEED = 20261110  # 随机种子；固定后数据划分和训练结果更易复现。
SSVEP_SVM_NUM_HARMONICS = FBCCA_NUM_HARMONICS  # SVM 特征使用相同的 FBCCA 谐波数。
SSVEP_SVM_NUM_FILTERBANKS = FBCCA_NUM_FILTERBANKS  # 通用 SVM 特征使用通用子带数。
SSVEP_SVM_GRID_C = (0.1, 1.0, 10.0, 100.0)  # 搜索的 C 候选值；加入更大/更小值可扩展正则化搜索。
SSVEP_SVM_GRID_GAMMA = ("scale", 0.001, 0.01, 0.1, 1.0)  # 搜索的 gamma 候选值；决定 SVM 交叉验证尝试的核宽度范围。
