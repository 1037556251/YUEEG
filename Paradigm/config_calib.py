"""频率校准模式的独立配置。

设计原则：
- 本文件 *不* import ``config``，所有参数自带字面量，改校准不影响采集，改采集也不影响校准。
- 但"必须和采集一致"的那些参数（B 组）在 ``verify_against_acquisition()`` 里逐项比对，
  不一致时启动即暂停，由人确认后再继续——宁可停下来问，也不静默串参数。

A 组：校准独有，采集那边没有。
B 组：与采集同义，但这里独立存一份，启动时比对。
C 组：共用只读接口（串口、渲染、布局），不在这里定义。
"""

from __future__ import annotations

# ---------------------------------------------------------------- A 组：校准独有

#: 320/n（与 320 Hz 刷新率一致，整数帧） 格点，已过滤：6–14 Hz、2f≤28、避开 alpha 中心、
#: 远离 50、25、16.67、12.5（只挡工频族前 4 个）。50/5 及以下的倒数谐波不挡：
#: 参考只取 1f/2f、带通上限 40 Hz，实测 7.111（距 50/7 仅 0.032）是全表最好的键，
#: 8.420（距 50/6 仅 0.087）也不差，说明这条禁带对 k≥5 没有预测力。
FREQ_POOL = (
    6.038, 6.154, 6.275, 6.400, 6.531, 6.667, 6.809, 6.957,
    7.111, 7.273, 7.442, 7.619, 7.805, 8.000, 8.205, 8.421,
    8.649, 8.889, 9.143, 9.412, 10.667, 11.034, 11.429, 11.852,
    12.800, 13.333, 13.913,
)

#: 尚未定下的槽位用这些频率占位（保证 7 键始终同时闪）。
#: 与采集当前 320 Hz 表同构，避开 alpha 中心（9.6–10.4）。
PLACEHOLDER_FREQS = (8.000, 8.649, 9.412, 10.667, 11.429, 12.308, 13.333)

MIN_SPACING_HZ = 0.40      # 两键最小频率间隔；低于此值 3 s 窗判不开
PREFERRED_SPACING_HZ = 0.60  # 优先间隔：候选与已锁频率的最小间隔够它才算"好候选"，先挑这些，实在没有才退到 MIN_SPACING_HZ
ALPHA_BAND_HZ = (9.6, 10.4)  # alpha 中心黑名单
LINE_GUARD_HZ = 0.3        # 距 50/n 的禁入带（只对 n=1..4 生效）
LOW_CUTOFF_HZ = 6.0        # 可用频段下界（6 Hz 以下闪烁更难耐受，也更容易混进低频漂移）
HIGH_CUTOFF_HZ = 14.0      # 可用频段上界

TRIALS_PER_CANDIDATE = 3   # 每个候选固定试次（多数表决）
EXTRA_TRIALS = 0           # 不再补测：3 次里够票就锁，不够直接换候选
MARGIN_LOCK = 0.08         # 旧口径（单选门槛），保留仅供旧结果对照
MARGIN_EXTRA = 0.08        # 旧口径，同上
MIN_HITS = 2               # 3 次里至少命中几次
MARGIN_MAJORITY = 0.08     # 命中那几次的平均裕度门槛

SLOT_ORDER = (0, 1, 2, 3, 4, 5, 6)   # 槽位填充顺序（屏幕位置）

ACCEPT_PER_KEY = 2         # 总验收每键试次
LOCK_MIN_ACC = 0.80        # 总验收及格线（5 连换算后的单窗近似）
MAX_CANDIDATES = 20        # 单个槽位最多试几个候选就放弃
DATA_DIR = "data_save/piano_calibration"
KEEP_REJECTED = True       # 失败的候选也落盘留证据
PAUSE_ON_ANOMALY = True    # 数据断流/自检不一致时暂停等确认
STALL_PAUSE_SECONDS = 2.0  # 串口写指针停走多久算异常

# 信号质量检查（校准独立一组：每 5 个试次复查一次，比采集更密）

# ---------------------------------------------------------------- B 组：须与采集一致

REFRESH_HZ = 320.0
SAMPLE_RATE_HZ = 500.0
TRIAL_SECONDS = 3.0
STIM_LATENCY_S = 0.5
TIME_WINDOWS_SECONDS = (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
CONFIRMATIONS = 5
BANDPASS_HZ = (4.0, 40.0)
SUB_BANDS_HZ = ((5.0, 30.0), (8.0, 30.0), (12.0, 30.0), (14.0, 30.0))
NUM_HARMONICS = 2
NUM_FILTERBANKS = len(SUB_BANDS_HZ)
SUB_BAND_HIGH_HZ = max(band[1] for band in SUB_BANDS_HZ)  # 子带最高截止；2f 不得越过它
CIRCLES_SIZE_SCALE = 1.30
BLOCK_SIZE_SCALE = 0.8
SQUARE_WAVE = True


def verify_against_acquisition() -> list[str]:
    """逐项比对 B 组与采集配置，返回不一致项（空列表=一致）。

    只在启动时调用；不一致不代表配置错，只代表"两边此刻不同步"。
    """
    problems: list[str] = []
    try:
        import config as acq
    except Exception as error:  # pragma: no cover - 环境异常
        return ["无法导入采集配置 config.py：{}".format(error)]

    checks = [
        ("刷新率", REFRESH_HZ, getattr(acq, "PIANO_DISPLAY_REFRESH_RATE_HZ", None)),
        ("采样率", SAMPLE_RATE_HZ, getattr(acq, "SAMPLE_RATE", None)),
        ("试次时长", TRIAL_SECONDS,
         (getattr(acq, "PIANO_COMPARE_TIME_WINDOWS_SECONDS", (0,)) or (0,))[-1]),
        ("视觉延迟", STIM_LATENCY_S, getattr(acq, "PIANO_COMPARE_LATENCY_SECONDS", None)),
        ("时间窗", TIME_WINDOWS_SECONDS,
         getattr(acq, "PIANO_COMPARE_TIME_WINDOWS_SECONDS", None)),
        ("确认次数", CONFIRMATIONS, getattr(acq, "PIANO_COMPARE_CONFIRMATIONS", None)),
        ("带通", BANDPASS_HZ,
         (getattr(acq, "PIANO_COMPARE_BANDPASS_LOW_HZ", None),
          getattr(acq, "PIANO_COMPARE_BANDPASS_HIGH_HZ", None))),
        ("子带", SUB_BANDS_HZ,
         getattr(acq, "PIANO_FBCCA_SUB_BANDS_HZ", None)
         or getattr(acq, "FBCCA_SUB_BANDS_HZ", None)),
        ("谐波数", NUM_HARMONICS, getattr(acq, "PIANO_SSVEP_NUM_HARMONICS", None)),
        ("圆形尺寸", CIRCLES_SIZE_SCALE,
         getattr(acq, "PIANO_CIRCLES_STIMULUS_SIZE_SCALE", None)),
        ("方块尺寸", BLOCK_SIZE_SCALE,
         getattr(acq, "PIANO_BLOCK_STIMULUS_SIZE_SCALE", None)),
    ]
    for name, ours, theirs in checks:
        if theirs is None:
            problems.append("{}：采集侧未定义".format(name))
            continue
        try:
            same = bool(ours == theirs) if isinstance(ours, (tuple, str)) else \
                abs(float(ours) - float(theirs)) < 1e-9
        except (TypeError, ValueError):
            same = False
        if not same:
            problems.append("{}：校准={} ≠ 采集={}".format(name, ours, theirs))
    return problems
