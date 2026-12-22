# -*- coding: utf-8 -*-
"""SSVEP 检测与钢琴块实验：原版钢琴窗口 + EEG 控制台。

标准模式提供四个闪烁目标；钢琴模式保留 piano_ssvep 的原始界面，
并额外运行 PyQt EEG 控制台，把曲谱根音识别结果送入和弦判定。
"""

import argparse
import logging
import math
import os
import random
import faulthandler
import subprocess
import sys
import traceback
import threading
import time
from pathlib import Path
from collections import deque


# pythonw 启动时 sys.stdout/stderr 是 None，任何 print 都会抛 AttributeError。
# 这里兜到文件里（而不是 devnull），这样静默启动崩了还能从日志里看到 traceback。
if sys.stdout is None or sys.stderr is None:
    try:
        _fallback_stream = open(
            Path(__file__).resolve().parent / "pythonw_output.log", "a", encoding="utf-8")
    except Exception:
        _fallback_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _fallback_stream
    if sys.stderr is None:
        sys.stderr = _fallback_stream

_CRASH_LOG = Path(__file__).resolve().parent / "crash.log"
try:
    _crash_handle = open(_CRASH_LOG, "a", encoding="utf-8")
    faulthandler.enable(file=_crash_handle, all_threads=True)
except Exception:  # noqa: BLE001
    _crash_handle = None


def _dump_unhandled(exc_type, exc_value, exc_tb):
    """未捕获异常的落盘钩子。

    PyQt5 在槽里抛异常时会走 sys.excepthook，然后调用 qFatal 让进程直接
    abort（WER 里表现为 Qt5Core.dll / c0000409）。把栈写进 crash.log，
    pythonw 启动也能事后查。
    """
    text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    try:
        with open(_CRASH_LOG, "a", encoding="utf-8") as fh:
            fh.write("\n=== {} 未捕获异常 ===\n".format(
                time.strftime("%Y-%m-%d %H:%M:%S")))
            fh.write(text)
            fh.flush()
    except Exception:  # noqa: BLE001
        pass
    logging.error("未捕获异常：\n%s", text)


sys.excepthook = _dump_unhandled


def _safe_slot(fn):
    """把槽包一层 try/except：单帧数据异常不要升级成进程 abort。"""
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:  # noqa: BLE001
            logging.exception("槽执行异常：%s", getattr(fn, "__name__", fn))
    return wrapper


import numpy as np
import serial
from PyQt5 import QtCore
from PyQt5.QtCore import Qt, QTimer, QRectF
from PyQt5.QtGui import QColor, QGuiApplication, QPainter, QPainterPath, QPen, QKeySequence
from PyQt5.QtWidgets import (
    QApplication, QAbstractItemView, QDialog, QHeaderView, QLabel, QMessageBox, QShortcut,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from scipy.signal import butter, iirnotch, lfilter, lfilter_zi, sosfilt, sosfilt_zi

from src.FBCCA2 import fbcca_realtime, fbcca_realtime_features, jfpm_realtime
from core import FrameDecoder
from config import (
    BAUD_RATE, CHANNEL_COUNT, CHANNEL_NAMES, DEFAULT_PORT, SAMPLE_RATE,
    SSVEP_DATA_LENGTH, SSVEP_DEFAULT_CHANNEL_MAPPING,
    SSVEP_DISPLAY_REFRESH_RATE_HZ, SSVEP_LATENCY_SECONDS,
    SSVEP_NOTCH_FREQ_HZ, SSVEP_NOTCH_QUALITY_FACTOR,
    SSVEP_TARGET_FREQUENCIES_HZ, SSVEP_TAIL_SECONDS,
    SSVEP_JFPM_PHASES_RAD,
    SSVEP_TRIAL_DURATION_SECONDS, SSVEP_UPDATE_INTERVAL_MS,
    SSVEP_USE_SQUARE_WAVE, SSVEP_WARMUP_TIMEOUT_SECONDS,
    STIMULUS_PARADIGM, NEWTON_RING_RM, NEWTON_RING_GRID_STEP,
    NEWTON_RING_C, NEWTON_RING_CONTRAST, NEWTON_RING_RADIUS_FRACTION,
    NEWTON_RING_PHASE_OFFSET, NEWTON_RING_REFRESH_RATE_HZ,
    PIANO_SSVEP_TARGET_FREQUENCIES_HZ, PIANO_DISPLAY_REFRESH_RATE_HZ,
    FBCCA_NUM_FILTERBANKS, FBCCA_NUM_HARMONICS,
    PIANO_SSVEP_NUM_FILTERBANKS, PIANO_SSVEP_NUM_HARMONICS,
    PIANO_USE_JFPM_PHASES, PIANO_SSVEP_TARGET_PHASES_RAD,
    PIANO_JFPM_LATENCY_SECONDS, PIANO_JFPM_NUM_HARMONICS,
    PIANO_USE_JFPM_DECODER,
    PIANO_BETA_WINDOW_SECONDS, PIANO_BETA_UPDATE_INTERVAL_SECONDS,
    PIANO_BETA_START_DELAY_SECONDS,
    PIANO_BETA_CONFIRMATIONS, PIANO_BETA_REFRACTORY_SECONDS,
    PIANO_BETA_AUDIO_DELAY_SECONDS,
    PIANO_COMPARE_WINDOW_SECONDS, PIANO_COMPARE_UPDATE_INTERVAL_SECONDS,
    PIANO_COMPARE_CAPTURE_INTERVAL_MS, PIANO_COMPARE_DATA_DIRECTORY,
    PIANO_COMPARE_BANDPASS_LOW_HZ, PIANO_COMPARE_BANDPASS_HIGH_HZ,
    PIANO_COMPARE_LATENCY_SECONDS, PIANO_COMPARE_TIME_WINDOWS_SECONDS,
    PIANO_COMPARE_CONFIRMATIONS,
    PIANO_COMPARE_SINGLE_WINDOW_SECONDS, PIANO_COMPARE_SINGLE_END_SECONDS,
    PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
    PIANO_SINGLE_TARGET_FREQUENCIES_HZ, PIANO_SINGLE_TARGET_REPETITIONS,
    PIANO_SINGLE_TARGET_LATENCY_SECONDS,
    LEADOFF_CURRENT_PEAK_A, LEADOFF_FREQUENCY_HZ,
    IMPEDANCE_ACTIVE_CHANNEL_INDICES,
    OCCIPITAL_CHANNELS,
    FILTER_LOW_HZ, FILTER_HIGH_HZ, FIXED_Y_LIMIT_UV,
    EEG_WEAR_CHECK_WINDOW_SECONDS, EEG_WEAR_CHECK_UPDATE_INTERVAL_MS,
    EEG_WEAR_CHECK_SPECTRUM_MAX_HZ, EEG_WEAR_CHECK_SPECTRUM_TICK_INTERVAL_HZ,
    EEG_WEAR_CHECK_SNR_NEIGHBOR_BIN_OFFSETS,
)
from ui.ui import initUI, refresh_serial_ports
from stimulus_backend import FlickerBlockBackend, NewtonRingBackend
from piano_compare_data import PianoCompareRecorder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

BUILD_TAG = "2026-12-11-jfpm-linked"
logging.info("构建版本 %s（预热停流检测/帧同步重置已启用）", BUILD_TAG)
print("构建版本", BUILD_TAG, flush=True)


class SerialThread(QtCore.QThread):
    data_received = QtCore.pyqtSignal(str)
    error_occurred = QtCore.pyqtSignal(str)
    connection_changed = QtCore.pyqtSignal(bool)

    def __init__(self, com_port, sample_rate=SAMPLE_RATE):
        super().__init__()
        self.com_port = com_port
        self.sample_rate = sample_rate
        self.serial_port = None
        self.running = False
        self.failure_message = None
        self._write_lock = threading.Lock()

        # 固定大小的环形缓存避免 500Hz 下列表持续扩容和 pop(0) 搬移数据。
        # 写线程只更新一个采样槽，读取线程在锁内复制快照后即可独立处理。
        self._buffer_lock = threading.Lock()
        self._data_ring = np.zeros(
            (SSVEP_DATA_LENGTH, CHANNEL_COUNT), dtype=np.float64
        )
        self._raw_data_ring = np.zeros(
            (SSVEP_DATA_LENGTH, CHANNEL_COUNT), dtype=np.float64
        )
        self.write_index = 0
        self.max_data_length = SSVEP_DATA_LENGTH
        self._buffer_count = 0

        self.zi_notch = [np.zeros(2) for _ in range(CHANNEL_COUNT)]

        # 陷波归一化频率依赖实际采样率，因此使用本次运行的 Fs。
        nyquist = 0.5 * self.sample_rate
        freq = SSVEP_NOTCH_FREQ_HZ / nyquist
        self.b_notch, self.a_notch = iirnotch(freq, SSVEP_NOTCH_QUALITY_FACTOR)
        self.sos_bandpass = butter(
            4, (PIANO_COMPARE_BANDPASS_LOW_HZ, PIANO_COMPARE_BANDPASS_HIGH_HZ),
            btype="bandpass", fs=self.sample_rate, output="sos",
        )
        self.zi_bandpass = np.repeat(
            sosfilt_zi(self.sos_bandpass)[:, :, np.newaxis], CHANNEL_COUNT, axis=2
        )

        for i in range(CHANNEL_COUNT):
            self.zi_notch[i] = lfilter_zi(self.b_notch, self.a_notch)
        self._last_signal_time = 0.0
        self.invalid_frame_count = 0
        self._resync_requested = False

        # 独立统计锁：串口线程累加计数，UI 线程通过 stats_snapshot() 安全读取。
        self._stats_lock = threading.Lock()
        self.rx_bytes_total = 0
        self.valid_frames = 0
        self.tail_error_frames = 0
        self.nan_inf_frames = 0

    def _add_stat(self, name, amount=1):
        with self._stats_lock:
            setattr(self, name, getattr(self, name) + amount)

    def request_resync(self):
        """请求在接收线程里重建帧解码器并清掉输入缓存（帧错位时用）。"""
        self._resync_requested = True

    def restart_stream(self):
        """向下位机重发启动指令，尝试恢复推流。"""
        port = self.serial_port
        if port is None or not getattr(port, "is_open", False):
            return False
        try:
            with self._write_lock:
                port.write(b'1')
                port.flush()
            return True
        except Exception:  # noqa: BLE001
            logging.exception("重发启动指令失败")
            return False

    def stats_snapshot(self):
        """在线程锁保护下读取串口诊断计数快照。"""
        with self._stats_lock:
            return {
                "rx_bytes_total": self.rx_bytes_total,
                "valid_frames": self.valid_frames,
                "tail_error_frames": self.tail_error_frames,
                "nan_inf_frames": self.nan_inf_frames,
            }

    def send_mode(self, mode):
        """请求下位机切换模式；串口读取仍由接收线程独占。"""
        if mode not in (b"1", b"2", b"3"):
            raise ValueError("无效的下位机模式命令")
        port = self.serial_port
        if port is None or not port.is_open:
            raise RuntimeError("串口尚未连接")
        with self._write_lock:
            port.write(mode)
            port.flush()

    def run(self):
        decoder = FrameDecoder()
        last_tail_errors = 0
        last_nan_inf = 0
        try:
            # 短超时让 stop() 能及时结束阻塞读取。
            self.serial_port = serial.Serial(
                self.com_port, baudrate=BAUD_RATE, timeout=0.1
            )
            self.serial_port.write(b'1')  # 发送模式1启动指令给下位机
            self.serial_port.reset_input_buffer()  # 清空启动时的冗余字符串
            self.connection_changed.emit(True)

            while self.running:
                if self._resync_requested:
                    self._resync_requested = False
                    decoder = FrameDecoder()
                    try:
                        self.serial_port.reset_input_buffer()
                    except Exception:  # noqa: BLE001
                        logging.exception("重置串口输入缓存失败")
                    logging.warning("串口帧同步已重置（解码器重建、输入缓存清空）")
                available = self.serial_port.in_waiting
                chunk = self.serial_port.read(available if available > 0 else 1)
                if not chunk:
                    continue
                self._add_stat("rx_bytes_total", len(chunk))

                # 帧同步解析统一由 core.FrameDecoder 处理，不依赖一次 read()
                # 恰好返回一整帧；此处只做滤波、入环和统计。
                for ch_data in decoder.feed(chunk):
                    self._update_buffer(ch_data)
                    self._add_stat("valid_frames")

                    # 状态信号仅作心跳提示，限制频率，避免 500Hz 事件挤占 UI 队列。
                    now = time.monotonic()
                    if now - self._last_signal_time >= SSVEP_UPDATE_INTERVAL_MS / 1000.0:
                        self.data_received.emit("Data OK")
                        self._last_signal_time = now

                if decoder.tail_errors != last_tail_errors:
                    # 错位或损坏时解码器会逐字节滑动重同步。
                    self._add_stat(
                        "tail_error_frames", decoder.tail_errors - last_tail_errors
                    )
                    last_tail_errors = decoder.tail_errors

                if decoder.nan_inf_frames != last_nan_inf:
                    delta = decoder.nan_inf_frames - last_nan_inf
                    last_nan_inf = decoder.nan_inf_frames
                    self._add_stat("nan_inf_frames", delta)
                    previous = self.invalid_frame_count
                    self.invalid_frame_count += delta
                    if any(count % 100 == 1
                           for count in range(previous + 1, self.invalid_frame_count + 1)):
                        logging.warning(
                            "收到非有限 EEG 浮点值，累计坏帧：%d", self.invalid_frame_count
                        )
        except serial.SerialException as error:
            self.failure_message = "串口 {} 通信失败：{}".format(
                self.com_port, error
            )
            logging.error("串口 %s 打开或通信失败：%s", self.com_port, error)
            if self.running:
                self.error_occurred.emit(self.failure_message)
        except Exception as error:
            self.failure_message = "串口 {} 接收异常：{}".format(
                self.com_port, error
            )
            logging.exception("串口接收线程异常")
            if self.running:
                self.error_occurred.emit(self.failure_message)
        finally:
            self.running = False
            try:
                if self.serial_port and self.serial_port.is_open:
                    self.serial_port.close()
            except Exception:
                logging.exception("关闭串口 %s 失败", self.com_port)
            finally:
                self.connection_changed.emit(False)

    def _update_buffer(self, values):
        # 滤波计算在接收线程中完成，不占用 Qt 主线程。
        filtered_values = []
        for i in range(CHANNEL_COUNT):
            # 使用 lfilter 进行实时 50Hz 陷波
            filtered_value, self.zi_notch[i] = lfilter(
                self.b_notch, self.a_notch, [values[i]], zi=self.zi_notch[i]
            )
            bandpassed, self.zi_bandpass[:, :, i] = sosfilt(
                self.sos_bandpass, filtered_value, zi=self.zi_bandpass[:, :, i]
            )
            filtered_values.append(bandpassed[0])

        # O(1) 环形写入；每次覆盖最旧采样，不移动其余缓存内容。
        with self._buffer_lock:
            slot = self.write_index % self.max_data_length
            self._raw_data_ring[slot, :] = values
            self._data_ring[slot, :] = filtered_values
            self.write_index += 1
            self._buffer_count = min(self._buffer_count + 1, self.max_data_length)

    @property
    def available_samples(self):
        """当前环形缓存中的有效帧数；读取与接收线程写入使用同一把锁。"""
        with self._buffer_lock:
            return self._buffer_count

    def get_write_index(self):
        """读取单调递增的有效帧索引，用于精确标记一轮刺激的起点。"""
        with self._buffer_lock:
            return self.write_index

    def get_data_range(self, start_index, num):
        """复制指定绝对帧区间，返回形状为 (通道数, num) 的数据。"""
        return self._get_data_range(start_index, num, self._data_ring)

    def get_raw_data_range(self, start_index, num):
        """复制指定绝对帧区间的未滤波 EEG，形状为 (通道数, num)。"""
        return self._get_data_range(start_index, num, self._raw_data_ring)

    def _get_data_range(self, start_index, num, source_ring):
        start_index = int(start_index)
        num = int(num)
        if start_index < 0 or num <= 0:
            raise ValueError("EEG 帧区间参数无效")

        with self._buffer_lock:
            end_index = start_index + num
            oldest_index = self.write_index - self._buffer_count
            if start_index < oldest_index:
                raise RuntimeError("本轮 EEG 数据已被环形缓存覆盖")
            if end_index > self.write_index:
                raise RuntimeError(
                    "本轮 EEG 新帧不足：需要 {} 点，当前新增 {} 点".format(
                        num, max(0, self.write_index - start_index)
                    )
                )

            start_slot = start_index % self.max_data_length
            first_count = min(num, self.max_data_length - start_slot)
            snapshot = np.empty((num, CHANNEL_COUNT), dtype=np.float64)
            snapshot[:first_count] = source_ring[start_slot:start_slot + first_count]
            remaining = num - first_count
            if remaining:
                snapshot[first_count:] = source_ring[:remaining]

        return snapshot.T

    def stop(self):
        self.running = False
        if self.isRunning():
            self.wait(5000)
        return not self.isRunning()


class BlinkProcessingWorker(QtCore.QThread):
    """后台执行 FBCCA、JFPM 或 SVM 分类，并将结果发回 UI 线程。"""

    result_ready = QtCore.pyqtSignal(object)

    def __init__(self, eeg_data, channels, frequencies, sample_rate, use_svm=False,
                 decoder_mode="fbcca", num_harms=None, num_fbs=None,
                 phases_rad=None, sub_bands_hz=None, latency_seconds=0.0):
        super().__init__()
        # 输入是接收线程环形缓存的快照，复制后与后续采样完全隔离。
        self.eeg_data = np.array(eeg_data, copy=True)
        self.channels = list(channels)
        self.frequencies = list(frequencies)
        self.sample_rate = sample_rate
        self.use_svm = bool(use_svm)
        self.decoder_mode = str(decoder_mode).lower()
        self.num_harms = num_harms
        self.num_fbs = num_fbs
        self.phases_rad = phases_rad
        self.sub_bands_hz = sub_bands_hz
        self.latency_seconds = float(latency_seconds or 0.0)

    def run(self):
        confidence = None
        try:
            safe_channels = [
                channel for channel in self.channels
                if 0 <= channel < self.eeg_data.shape[0]
            ]
            if not safe_channels:
                safe_channels = list(
                    range(min(CHANNEL_COUNT, self.eeg_data.shape[0]))
                )
            selected_data = self.eeg_data[safe_channels, :]
            if self.use_svm:
                try:
                    from src.svm_classifier import predict_fbcca_svm
                except ImportError as error:
                    raise RuntimeError(
                        "SVM 模式需要安装 scikit-learn 和 joblib，FBCCA 模式仍可使用"
                    ) from error
                index, score = predict_fbcca_svm(
                    selected_data, self.frequencies, self.sample_rate
                )
                method = "RBF-SVM"
            elif self.decoder_mode == "jfpm":
                if self.phases_rad is None:
                    raise ValueError("JFPM 需要与候选频率一一对应的固定初相")
                index, score = jfpm_realtime(
                    selected_data, self.frequencies, self.sample_rate,
                    self.phases_rad, num_harms=self.num_harms,
                    num_fbs=self.num_fbs,
                    latency_seconds=self.latency_seconds,
                )
                method = "JFPM"
            else:
                index, fused_scores, _ = fbcca_realtime_features(
                    selected_data,
                    self.frequencies,
                    self.sample_rate,
                    num_harms=(FBCCA_NUM_HARMONICS
                               if self.num_harms is None else self.num_harms),
                    num_fbs=(FBCCA_NUM_FILTERBANKS
                             if self.num_fbs is None else self.num_fbs),
                    sub_bands_hz=self.sub_bands_hz,
                )
                score = (float(fused_scores[index])
                         if np.isfinite(fused_scores[index]) else 0.0)
                others = np.delete(fused_scores, index)
                others = others[np.isfinite(others)]
                top_other = float(others.max()) if others.size else 0.0
                confidence = (score / top_other) if top_other > 1e-12 else float("inf")
                method = "FBCCA"
            self.result_ready.emit({
                "index": index,
                "score": score,
                "confidence": confidence,
                "method": method,
                "frequencies": list(self.frequencies),
            })
        except Exception as error:
            logging.exception("FBCCA 识别失败")
            self.result_ready.emit({"error": str(error)})


class SSVEPApp(QWidget):
    """4 目标 SSVEP 检测窗口。"""

    def __init__(self):
        super().__init__()
        self.serial_thread = None
        self._serial_port_name = None
        self._serial_connected = False
        self._svm_mode = False
        self._decoder_mode = "fbcca"

        self._blink_worker = None
        self._processing_blink = False
        self._waiting_for_data = False
        self._warmup_required_samples = 0
        self._warmup_deadline = 0.0
        self._normal_mode_start_index = None
        self._impedance_mode = False
        self._wear_check_window = None
        self._impedance_timer = QTimer(self)
        self._impedance_timer.setInterval(1000)
        self._impedance_timer.timeout.connect(self._update_impedance_display)

        self._trial_start_index = None
        self._blink_started_ns = 0

        self.timer = QTimer()
        self.timer.setTimerType(Qt.PreciseTimer)
        self.count = 0

        self.key_fre = []       # [[f0, f1, f2, f3]]
        self.key_phr = []       # [[phase0, phase1, phase2, phase3]]
        self.buttons = []
        self.history = []

        self._frequencies = list(SSVEP_TARGET_FREQUENCIES_HZ)
        self.paradigm = STIMULUS_PARADIGM
        self.stimulus_backend = None
        self._stimulus_frame_index = 0
        self._last_frame_time_ns = None
        self._frame_intervals = []
        self._channel = list(SSVEP_DEFAULT_CHANNEL_MAPPING)
        self.orgFs = SAMPLE_RATE
        self.tlen = SSVEP_TRIAL_DURATION_SECONDS

    # ---------------- 参数 ----------------

    def target_frequencies(self):
        """界面上各刺激目标对应的频率。"""
        return list(self._frequencies)

    def target_labels(self):
        return ["F{}".format(index + 1) for index in range(len(self.target_frequencies()))]

    def initPara(self, serial_port=None, Fs=SAMPLE_RATE,
                 tlen=SSVEP_TRIAL_DURATION_SECONDS, channel=None):
        """校验并写入本轮实验参数。"""
        if Fs < 250:
            raise ValueError("在线采集采样率必须不低于 250 Hz")
        if not 0.5 <= tlen <= 30:
            raise ValueError("刺激时长应在 0.5 到 30 秒之间")

        self.orgFs = int(Fs)
        self.tlen = float(tlen)
        self._channel = list(channel if channel else SSVEP_DEFAULT_CHANNEL_MAPPING)
        if len(set(self._channel)) != len(self._channel) or any(
            not isinstance(item, int) or item < 0 or item >= CHANNEL_COUNT
            for item in self._channel
        ):
            raise ValueError("通道必须是 0 到 7 之间不重复的整数")

        self._frequencies = list(self.target_frequencies())
        target_count = len(self._frequencies)
        if getattr(self, "piano_mode", False):
            if not 2 <= target_count <= len(PIANO_SSVEP_TARGET_FREQUENCIES_HZ):
                raise ValueError("钢琴模式需有 2 到 {} 个根音目标".format(
                    len(PIANO_SSVEP_TARGET_FREQUENCIES_HZ)
                ))
        elif target_count != 4:
            raise ValueError("标准模式固定为 4 个刺激目标")

        # key_fre / key_phr 按旧布局保留二维结构，便于逐目标取相位。
        self.key_fre = [self._frequencies]
        self.key_phr = [[(index * 0.5) % 1.0 for index in range(target_count)]]
        self._setup_stimulus_backend()

        self._serial_port_name = serial_port or DEFAULT_PORT
        logging.info("刺激频率：%s，单轮时长 %.1fs，Fs=%d",
                     self._frequencies, self.tlen, self.orgFs)

    def initEvent(self):
        """绑定定时器与按钮事件。"""
        refresh_rate = (
            PIANO_DISPLAY_REFRESH_RATE_HZ if getattr(self, "piano_mode", False)
            else SSVEP_DISPLAY_REFRESH_RATE_HZ
        )
        interval = max(1, int(round(1000.0 / refresh_rate)))
        self.timer.setInterval(interval)
        self.timer.timeout.connect(self.onTimerOut)
        self.buttonAbove.clicked.connect(self._on_start_clicked)
        self._space_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._space_shortcut.setContext(Qt.WindowShortcut)
        self._space_shortcut.activated.connect(self._on_space_shortcut)
        self.buttonMode.clicked.connect(self._toggle_classifier_mode)
        self.buttonTraining.clicked.connect(self._toggle_training_capture)
        self.buttonImpedance.clicked.connect(self._toggle_impedance_observation)
        self.buttonWearCheck.clicked.connect(self._open_wear_check_window)
        self.comboParadigm.currentIndexChanged.connect(self._on_paradigm_changed)
        self.comboDecoder.currentIndexChanged.connect(self._on_decoder_mode_changed)
        combo_mode = getattr(self, "comboMode", None)
        if combo_mode is not None:
            combo_mode.currentIndexChanged.connect(self._on_mode_changed)

        if self._serial_port_name:
            self._connect_serial(self._serial_port_name)

    def _setup_stimulus_backend(self):
        targets = [
            {"id": index, "frequency": frequency,
             "phase": self.key_phr[0][index] * math.pi}
            for index, frequency in enumerate(self._frequencies)
        ]
        if self.paradigm == "ring":
            backend = NewtonRingBackend(
                rm=NEWTON_RING_RM, grid_step=NEWTON_RING_GRID_STEP,
                spatial_scale=NEWTON_RING_C,
                contrast=NEWTON_RING_CONTRAST,
                radius_fraction=NEWTON_RING_RADIUS_FRACTION,
                phase_offset=NEWTON_RING_PHASE_OFFSET,
            )
        else:
            backend = FlickerBlockBackend(square_wave=SSVEP_USE_SQUARE_WAVE)
        backend.setup(targets, NEWTON_RING_REFRESH_RATE_HZ)
        self.stimulus_backend = backend

    def _on_paradigm_changed(self, _index):
        paradigm = self.comboParadigm.currentData()
        if paradigm not in ("block", "ring", "circles"):
            return
        self.set_stimulus_paradigm(paradigm)

    def _on_mode_changed(self, _index):
        """顶部“模式”下拉：切到别的钢琴模式时重启整程序。"""
        combo = getattr(self, "comboMode", None)
        if combo is None:
            return
        target = combo.currentData()
        if target == getattr(self, "_mode_name", "acquire"):
            return
        self._relaunch_mode(target)

    def _relaunch_mode(self, target):
        from PyQt5.QtCore import QProcess

        labels = {"acquire": "七键采集", "calibrate": "频率校准",
                  "single": "单目标随机", "beta": "正常模式"}
        answer = QMessageBox.question(
            self, "切换模式",
            "切换到「{}」会重启程序（串口自动重连），确定吗？".format(
                labels.get(target, target)),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            combo = getattr(self, "comboMode", None)
            if combo is not None:
                combo.blockSignals(True)
                combo.setCurrentIndex(
                    max(0, combo.findData(getattr(self, "_mode_name", "acquire"))))
                combo.blockSignals(False)
            return

        script = Path(__file__).resolve()
        args = [str(script)]
        if target == "calibrate":
            args.append("--piano-calibrate")
        elif target == "single":
            args.append("--piano-single-target-random")
        elif target == "beta":
            args.append("--piano-beta")
        else:
            args.append("--piano")
        args += ["--paradigm", getattr(self, "paradigm", "circles")]
        port = getattr(self, "_serial_port_name", None)
        if port:
            args[1:1] = ["--port", port]

        exe = sys.executable
        pythonw = Path(exe).with_name("pythonw.exe")
        if pythonw.exists():
            exe = str(pythonw)
        workdir = script.parent
        log_path = workdir / "mode_switch.log"
        try:
            # 用 python.exe + CREATE_NO_WINDOW 起子进程，把输出落到 mode_switch.log；
            # pythonw 会把 stdout 置空，一旦有新 print 就静默崩，排查起来完全是黑的。
            log_handle = open(log_path, "ab")
            log_handle.write(
                "\n=== {} : {} -> {} ===\n".format(
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    getattr(self, "_mode_name", "?"), target).encode("utf-8"))
            log_handle.write(("exe: {}\nargs: {!r}\n".format(exe, args)).encode("utf-8"))
            log_handle.flush()
            self._switch_log_handle = log_handle
            subprocess.Popen(
                [exe] + args, cwd=str(workdir),
                stdin=subprocess.DEVNULL, stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        except Exception as exc:
            logging.exception("切换模式启动失败")
            QMessageBox.warning(self, "切换模式", "新窗口启动失败：{}".format(exc))
            return
        logging.info("切换模式：%s → %s", getattr(self, "_mode_name", "?"), target)
        self.close()

    def set_stimulus_paradigm(self, paradigm):
        """切换刺激绘制后端；只允许在试次空闲时切换。"""
        if paradigm not in ("block", "ring", "circles"):
            raise ValueError("刺激范式必须是 block、ring 或 circles")
        if self.timer.isActive() or self._waiting_for_data or self._processing_blink:
            if hasattr(self, "comboParadigm"):
                previous = self.comboParadigm.findData(self.paradigm)
                self.comboParadigm.blockSignals(True)
                self.comboParadigm.setCurrentIndex(previous)
                self.comboParadigm.blockSignals(False)
            QMessageBox.information(self, "当前正在进行实验", "请在试次结束后切换刺激范式。")
            return
        self.paradigm = paradigm
        if self._frequencies:
            self._setup_stimulus_backend()
        if hasattr(self, "piano"):
            self.piano.set_stimulus_paradigm(paradigm)
        logging.info("刺激范式：%s；刷新率配置：%.3f Hz", paradigm,
                     NEWTON_RING_REFRESH_RATE_HZ)

    def _toggle_classifier_mode(self, enabled):
        self._svm_mode = bool(enabled)
        self.buttonMode.setText(
            "识别模式：FBCCA-SVM" if self._svm_mode else "识别模式：FBCCA MAX"
        )
        if self._svm_mode:
            self.labelScore.setText("SVM 模式：需预先训练并保存模型")
        elif not self.timer.isActive() and not self._processing_blink:
            self.labelScore.setText("等待采集")

    def _on_decoder_mode_changed(self, _index):
        if self.timer.isActive() or self._waiting_for_data or self._processing_blink:
            previous = self.comboDecoder.findData(self._decoder_mode)
            self.comboDecoder.blockSignals(True)
            self.comboDecoder.setCurrentIndex(max(0, previous))
            self.comboDecoder.blockSignals(False)
            QMessageBox.information(self, "当前正在进行实验", "请在试次结束后切换识别算法。")
            return
        self._decoder_mode = self.comboDecoder.currentData() or "fbcca"
        # 钢琴这套（三范式/单目标/校准）自己解码，把选择同步过去；
        # 下一次试次生效，不需要重启程序。
        if getattr(self, "piano_mode", False):
            enabled = self._decoder_mode == "jfpm"
            self.piano_decode_jfpm = enabled
            self.piano_use_jfpm_phases = enabled
            self._refresh_piano_phases()
            logging.info("钢琴 JFPM 切换：%s（渲染+解码）", enabled)
            if hasattr(self, "labelStatus"):
                self.labelStatus.setText(
                    "钢琴：{}".format(
                        "JFPM（按初相闪烁 + 相位敏感解码，需先校准潜伏期）"
                        if enabled else "FBCCA（普通闪烁 + 相位无关解码）"))

    def _toggle_training_capture(self, enabled):
        self.buttonTraining.setText("训练采集：开启" if enabled else "训练采集：关闭")
        self.comboTrainingTarget.setEnabled(bool(enabled))
        self.comboTrainingSplit.setEnabled(bool(enabled))
        if enabled:
            QMessageBox.information(
                self, "训练数据采集",
                "每轮开始前选择本轮要注视的目标，并在刺激期间持续注视该目标。"
                "选择“训练集”用于训练模型；选择“留出测试集”用于独立评估，"
                "两类数据分别保存。",
            )

    # ---------------- 串口 ----------------

    def _connect_serial(self, port):
        """建立（或重建）串口接收线程。"""
        if self.serial_thread is not None:
            self.serial_thread.stop()
            self.serial_thread = None

        self._serial_connected = False
        self._normal_mode_start_index = None
        thread = SerialThread(port, sample_rate=self.orgFs)
        thread.error_occurred.connect(self._on_serial_error)
        thread.connection_changed.connect(self._on_serial_connection_changed)
        # 在线程开始运行前设置标志，避免立刻关闭时 run() 覆盖 stop()。
        # 漏掉这一行会让 run() 里的 while self.running 直接跳过，串口刚打开就退出。
        thread.running = True
        thread.start()

        self.serial_thread = thread
        self._serial_port_name = port
        self.labelStatus.setText("正在连接 {}…".format(port))
        self.labelStatus.setStyleSheet("color: #93A1B3; font-size: 13px;")

    def _on_serial_connection_changed(self, connected):
        self._serial_connected = connected
        if connected:
            self.labelStatus.setText("已连接 {}".format(self._serial_port_name))
            self.labelStatus.setStyleSheet("color: #4CC2C4; font-size: 13px;")
        else:
            self.labelStatus.setText("串口未连接")
            self.labelStatus.setStyleSheet("color: #93A1B3; font-size: 13px;")

    def _on_serial_error(self, message):
        """串口打不开时的提示：端口占用是最常见原因，提供一键重试。"""
        logging.error("串口错误：%s", message)
        self.labelStatus.setText("串口错误")
        self.labelStatus.setStyleSheet("color: #E06C75; font-size: 13px;")
        self.buttonAbove.setEnabled(True)
        self.buttonAbove.setText("开始")

        access_denied = any(
            marker in message.lower()
            for marker in ("permissionerror(13", "access is denied", "拒绝访问")
        )
        if access_denied:
            message = (
                "Windows 拒绝打开串口 {}。该端口通常已被其他程序占用。\n\n"
                "请关闭串口监视器、Arduino IDE 的 Serial Monitor/Plotter、"
                "或其他旧的上位机进程后重试。\n\n原始信息：{}"
            ).format(self._serial_port_name, message)

        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Critical)
        dialog.setWindowTitle("脑电串口连接失败")
        dialog.setText(message)
        retry_button = dialog.addButton("关闭占用后重试", QMessageBox.AcceptRole)
        dialog.addButton("关闭", QMessageBox.RejectRole)
        dialog.exec_()
        if dialog.clickedButton() is retry_button:
            QtCore.QTimer.singleShot(0, self._retry_serial_connection)

    def _retry_serial_connection(self):
        """关闭占用后重新连接所选串口。"""
        if self.serial_thread is not None and self.serial_thread.isRunning():
            if not self.serial_thread.wait(1000):
                QMessageBox.warning(self, "串口仍在关闭", "请稍候再重试。")
                return
        port = self._serial_port_name or (
            self.comboPort.currentData() if self.comboPort.count() else None
        )
        if not port:
            QMessageBox.warning(self, "无法重新连接", "没有可用的串口。")
            return
        self._connect_serial(port)

    # ---------------- 控制 ----------------

    def _open_wear_check_window(self):
        """显示与主程序共享串口数据的独立佩戴检查窗口。"""
        if self._wear_check_window is None:
            self._wear_check_window = WearCheckWindow(self)
        self._wear_check_window.show()
        self._wear_check_window.raise_()
        self._wear_check_window.activateWindow()

    def _toggle_impedance_observation(self):
        """切换 ADS1299 阻抗激励模式，并每秒更新全部通道的阻抗估算。"""
        thread = self.serial_thread
        if thread is None or not thread.isRunning():
            QMessageBox.warning(self, "串口未连接", "请先连接 EEG 设备，再开启阻抗观察。")
            return
        piano_recording_active = any(
            getattr(getattr(self, controller_name, None), "recorder", None) is not None
            for controller_name in ("_compare_controller", "_single_target_controller")
        )
        if self._impedance_mode:
            try:
                self._stop_impedance_observation()
            except Exception as error:
                QMessageBox.warning(self, "阻抗模式切换失败", str(error))
            return
        if (self.timer.isActive() or self._waiting_for_data or
                self._processing_blink or piano_recording_active):
            QMessageBox.information(
                self, "当前正在进行实验",
                "正在采集试次或整组数据时不能开启阻抗激励；请在采集开始前或结束后测量。",
            )
            return
        try:
            thread.send_mode(b"2")
            self._impedance_mode = True
            self.buttonImpedance.setText("停止阻抗")
            self.labelImpedance.setText("阻抗测量启动中…")
            self._impedance_timer.start()
        except Exception as error:
            QMessageBox.warning(self, "阻抗模式切换失败", str(error))

    def _stop_impedance_observation(self):
        self._impedance_timer.stop()
        thread = self.serial_thread
        if thread is not None and thread.isRunning():
            thread.send_mode(b"1")
            self._normal_mode_start_index = thread.get_write_index()
        self._impedance_mode = False
        self.buttonImpedance.setText("观察阻抗")
        self.labelImpedance.setText("阻抗观察已停止")

    def _update_impedance_display(self):
        thread = self.serial_thread
        if not self._impedance_mode or thread is None or not thread.isRunning():
            return
        end_index = thread.get_write_index()
        sample_count = min(int(self.orgFs * 2.0), end_index)
        if sample_count < int(self.orgFs):
            self.labelImpedance.setText("阻抗数据预热：{:.1f}/1.0 秒".format(sample_count / self.orgFs))
            return
        try:
            # 仅对固件已启用并施加激励的通道估算阻抗。
            eeg = thread.get_data_range(end_index - sample_count, sample_count)
            eeg = eeg - np.mean(eeg, axis=1, keepdims=True)
            window = np.hanning(sample_count)
            spec = 2.0 * np.abs(np.fft.rfft(eeg * window, axis=1)) / np.sum(window)
            bins = np.fft.rfftfreq(sample_count, d=1.0 / self.orgFs)
            band = np.flatnonzero((bins >= 20.0) & (bins <= 150.0))
            if not band.size:
                return
            active_channels = np.asarray(IMPEDANCE_ACTIVE_CHANNEL_INDICES, dtype=int)
            active_spec = spec[active_channels, :]
            peak_bins = band[np.argmax(active_spec[:, band], axis=1)]
            peak_v = active_spec[np.arange(active_channels.size), peak_bins]
            peak_hz = bins[peak_bins]
            kohm = peak_v / LEADOFF_CURRENT_PEAK_A / 1e3
            measurements = {
                int(channel): (value, frequency)
                for channel, value, frequency in zip(active_channels, kohm, peak_hz)
            }
            readings = []
            for channel in range(CHANNEL_COUNT):
                if channel in measurements:
                    value, frequency = measurements[channel]
                    readings.append(
                        "CH{} {:.1f} kΩ ({:.1f} Hz)".format(
                            channel + 1, value, frequency
                        )
                    )
                else:
                    readings.append("CH{} 未启用".format(channel + 1))
            self.labelImpedance.setText(
                "阻抗估算（24 nA AC）：\n{}\n{}".format(
                    "  ·  ".join(readings[:4]),
                    "  ·  ".join(readings[4:]),
                )
            )
        except (RuntimeError, ValueError):
            return

    def _on_start_clicked(self):
        if self.timer.isActive():
            self._stop_blink()
            return
        if self._processing_blink or self._waiting_for_data:
            return

        if self._impedance_mode:
            try:
                self._stop_impedance_observation()
                self.labelStatus.setText(
                    "已关闭阻抗激励；等待正常 EEG 数据后开始实验。"
                )
            except Exception as error:
                QMessageBox.warning(
                    self, "无法开始实验",
                    "切回正常 EEG 模式失败，请检查设备连接后重试：{}".format(error),
                )
                return

        if self.serial_thread is None or not self.serial_thread.isRunning():
            if not self.comboPort.currentData():
                # 支持先开程序后插设备：点开始时自动重新枚举串口。
                refresh_serial_ports(self)
            port = self.comboPort.currentData() if self.comboPort.count() else None
            if not port:
                QMessageBox.warning(
                    self, "没有可用串口",
                    "未发现脑电设备串口。请确认 USB 已连接、驱动已安装"
                    "（设备管理器中应出现 COM 端口），然后点“刷新”重试。",
                )
                return
            self._connect_serial(port)

        self._start_warmup()

    def _on_space_shortcut(self):
        """对比采集时空格只启动一次刺激，不用作中途停止键。"""
        if getattr(self, "piano_compare_mode", False) and self.timer.isActive():
            return
        self._on_start_clicked()

    def _start_warmup(self):
        """等待环形缓存积累足够一轮刺激的数据。"""
        self._waiting_for_data = True
        self._warmup_required_samples = int(self.orgFs * (self.tlen + 0.5))
        self._warmup_deadline = time.monotonic() + SSVEP_WARMUP_TIMEOUT_SECONDS
        self._warmup_last_write = None
        self._warmup_last_growth = time.monotonic()
        self._warmup_restarted = False
        self.buttonAbove.setEnabled(False)
        self.buttonAbove.setText("准备中…")
        QTimer.singleShot(50, self._poll_serial_warmup)

    def _poll_serial_warmup(self):
        try:
            self._poll_warmup_body()
        except Exception as error:  # noqa: BLE001
            logging.exception("预热轮询异常")
            self._cancel_warmup("预热过程出错：{}".format(error))

    def _poll_warmup_body(self):
        if not self._waiting_for_data:
            return
        self._warmup_last_growth = getattr(
            self, "_warmup_last_growth", time.monotonic())
        self._warmup_restarted = getattr(self, "_warmup_restarted", False)
        self._warmup_last_write = getattr(self, "_warmup_last_write", None)
        if (self.serial_thread is None or not self.serial_thread.isRunning()
                or not self._serial_connected):
            self._cancel_warmup("设备未就绪或数据流已断开，请检查下位机和串口连接。")
            return

        write_index = self.serial_thread.get_write_index()
        if self._warmup_last_write is None or write_index > self._warmup_last_write:
            self._warmup_last_write = write_index
            self._warmup_last_growth = time.monotonic()
        elif time.monotonic() - self._warmup_last_growth > 1.5:
            if not self._warmup_restarted:
                self._warmup_restarted = True
                sent = self.serial_thread.restart_stream()
                self.serial_thread.request_resync()
                stats = self.serial_thread.stats_snapshot()
                self.labelStatus.setText(
                    "数据流停止（收 {} 字节 / {} 帧），已{}启动指令并重置帧同步，等待数据…".format(
                        stats.get("rx_bytes_total", 0),
                        stats.get("valid_frames", 0),
                        "重发" if sent else "无法发送"))
                self._warmup_last_growth = time.monotonic()
                QTimer.singleShot(50, self._poll_serial_warmup)
                return
            stats = self.serial_thread.stats_snapshot()
            self._cancel_warmup(
                "数据流已停止：最近 {:.1f} 秒没有收到新采样"
                "（写索引停在 {}，缓存 {} 点）。\n\n"
                "已自动重发启动指令并重置帧同步仍无新帧。\n"
                "累计接收 {} 字节、有效帧 {}、NaN/Inf 帧 {}、帧尾错误 {}。\n\n"
                "若字节数仍在增长说明是数据格式/帧同步问题；"
                "若字节数也不动，则是下位机停了推流，请检查供电与连接。".format(
                    time.monotonic() - self._warmup_last_growth,
                    write_index, self.serial_thread.available_samples,
                    stats.get("rx_bytes_total", 0),
                    stats.get("valid_frames", 0),
                    stats.get("nan_inf_frames", 0),
                    stats.get("tail_error_frames", 0)))
            return

        available = self.serial_thread.available_samples
        ready_samples = available
        if self._normal_mode_start_index is not None:
            fresh_samples = max(
                0, self.serial_thread.get_write_index() -
                self._normal_mode_start_index,
            )
            ready_samples = min(available, fresh_samples)
        if ready_samples >= self._warmup_required_samples:
            self._waiting_for_data = False
            self._normal_mode_start_index = None
            self.buttonAbove.setEnabled(True)
            self._begin_blink_timer()
            return

        if time.monotonic() >= self._warmup_deadline:
            self._cancel_warmup(
                    "等待 {:.0f} 秒后仍只有 {}/{} 个有效点。".format(
                    SSVEP_WARMUP_TIMEOUT_SECONDS, ready_samples, self._warmup_required_samples
                )
            )
            return

        self.labelStatus.setText(
            "数据预热 {}/{}".format(ready_samples, self._warmup_required_samples)
        )
        QTimer.singleShot(50, self._poll_serial_warmup)

    def _cancel_warmup(self, message):
        self._waiting_for_data = False
        self.buttonAbove.setText("开始")
        self.buttonAbove.setEnabled(True)
        self.labelStatus.setText("设备未就绪")
        self.labelStatus.setStyleSheet("color: #E06C75; font-size: 13px;")
        QMessageBox.warning(self, "设备未就绪", message)

    def _begin_blink_timer(self):
        if self.timer.isActive():
            return
        self.count = 0
        self._trial_start_index = None
        self.buttonAbove.setEnabled(False)
        self.buttonMode.setEnabled(False)
        self.buttonAbove.setText("刺激进行中…")
        self.labelFreq.setText("…")
        self.labelScore.setText("采集中，请注视目标")
        self._stimulus_frame_index = 0
        self._last_frame_time_ns = None
        self._frame_intervals = []
        self.timer.start()
        logging.info("开始刺激：范式=%s，目标频率=%s，时长=%.3fs，刷新率配置=%.3f Hz",
                     self.paradigm, self.key_fre[0], self.tlen,
                     NEWTON_RING_REFRESH_RATE_HZ)

    def _log_stimulus_frame_timing(self):
        """汇总刺激回调间隔；这是软件节拍，不代表屏幕实际发光时刻。"""
        if not self._frame_intervals:
            return
        target_rate = (
            PIANO_DISPLAY_REFRESH_RATE_HZ if getattr(self, "piano_mode", False)
            else SSVEP_DISPLAY_REFRESH_RATE_HZ
        )
        expected_period = 1.0 / float(target_rate)
        intervals = np.asarray(self._frame_intervals, dtype=np.float64)
        measured_rate = 1.0 / float(np.mean(intervals))
        missed = int(np.count_nonzero(intervals > expected_period * 1.5))
        logging.info(
            "刺激软件回调节拍：目标刷新率=%.3f Hz，实测平均=%.3f Hz，"
            "回调间隔 P95=%.3f ms、最大=%.3f ms，疑似漏周期=%d/%d（阈值=%.3f ms）",
            target_rate, measured_rate,
            float(np.percentile(intervals, 95) * 1000.0),
            float(np.max(intervals) * 1000.0), missed, len(intervals),
            expected_period * 1.5 * 1000.0,
        )

    def _stop_blink(self):
        """中途停止：只停定时器，不触发识别。"""
        self.timer.stop()
        if self.stimulus_backend is not None:
            self.stimulus_backend.stop()
        self.count = 0
        for button in self.buttons:
            button.changeColor(255)
        self.buttonAbove.setText("开始")
        self.buttonAbove.setEnabled(True)
        self.buttonMode.setEnabled(True)
        self.labelScore.setText("已手动停止")

    # ---------------- 闪烁 ----------------

    def onTimerOut(self):
        self.count += 1
        now_ns = time.perf_counter_ns()
        if self._last_frame_time_ns is not None:
            self._frame_intervals.append((now_ns - self._last_frame_time_ns) / 1e9)
        self._last_frame_time_ns = now_ns
        if self.count == 1:
            self._blink_started_ns = now_ns
            if self.serial_thread is not None:
                self._trial_start_index = self.serial_thread.get_write_index()
            for index, frequency in enumerate(self.key_fre[0]):
                self.stimulus_backend.start(
                    index, frequency, self.key_phr[0][index] * math.pi, self.tlen
                )

        # 方块后端沿用原单调时钟相位；牛顿环使用帧编号离散相位。
        x = (now_ns - self._blink_started_ns) / 1e9
        for index in range(min(len(self.key_fre[0]), len(self.buttons))):
            if self.paradigm == "ring":
                frame = self.stimulus_backend.next_frame(
                    index, self._stimulus_frame_index, x,
                    (self.buttons[index].width(), self.buttons[index].height()),
                )
                self.buttons[index].setStimulusFrame(frame)
            else:
                color = self.stimulus_backend.next_frame(
                    index, self._stimulus_frame_index, x,
                    (self.buttons[index].width(), self.buttons[index].height()),
                )
                self.buttons[index].changeColor(color)
        self._stimulus_frame_index += 1

        if x >= self.tlen:
            self.end_blink()

    def calculate_color(self, x, index):
        """按目标频率计算该时刻的灰度值（0~255）。"""
        frequency = self.key_fre[0][index]
        phase = self.key_phr[0][index]
        if SSVEP_USE_SQUARE_WAVE:
            half_period = 0.5 / frequency
            cycles = int(x / half_period)
            return 255 if cycles % 2 == 0 else 0
        value = 1 + math.sin(2 * math.pi * frequency * x + phase * math.pi)
        return int(255 * value * 0.5)

    def end_blink(self):
        self.timer.stop()
        if self.stimulus_backend is not None:
            self.stimulus_backend.stop()
        if self._processing_blink:
            return

        elapsed_ms = (time.perf_counter_ns() - self._blink_started_ns) / 1e6
        logging.info(
            "闪烁结束：目标 %.3fs，实测 %.1fms（含调度开销）", self.tlen, elapsed_ms
        )
        if self._frame_intervals:
            measured_rate = 1.0 / float(np.mean(self._frame_intervals))
            logging.info("刺激帧统计：帧数=%d，Qt 回调平均刷新率=%.3f Hz，配置刷新率=%.3f Hz",
                         len(self._frame_intervals) + 1, measured_rate,
                         NEWTON_RING_REFRESH_RATE_HZ)
            self._log_stimulus_frame_timing()
            if self.paradigm == "ring":
                estimated = [
                    frequency * measured_rate / NEWTON_RING_REFRESH_RATE_HZ
                    for frequency in self.key_fre[0]
                ]
                logging.info("牛顿环估算实际频率（按 Qt 回调帧率）：%s Hz",
                             [round(value, 4) for value in estimated])

        for button in self.buttons:
            button.changeColor(255)
        self.count = 0
        self._processing_blink = True
        self.labelScore.setText("识别中…")

        frequencies = list(self.key_fre[0])
        # 先让界面完成最后一帧绘制，并继续接收尾部 EEG 数据。
        QtCore.QTimer.singleShot(
            int(SSVEP_TAIL_SECONDS * 1000),
            lambda: self._launch_blink_processing(frequencies),
        )

    def _launch_blink_processing(self, frequencies):
        try:
            if self.serial_thread is None or not self.serial_thread.isRunning():
                raise RuntimeError("串口线程未运行，无法读取本轮 EEG 数据")

            latency_samples = int(round(self.orgFs * SSVEP_LATENCY_SECONDS))
            requested = int(self.orgFs * self.tlen) - latency_samples
            if self._trial_start_index is None:
                raise RuntimeError("本轮刺激起点帧索引未记录")

            segment_start = self._trial_start_index + latency_samples
            new_samples = self.serial_thread.get_write_index() - segment_start
            if new_samples < requested:
                raise RuntimeError(
                    "本轮有效新帧不足：需要 {} 点，实际 {} 点。"
                    "请确认设备稳定输出 {} SPS。".format(
                        requested, max(0, new_samples), self.orgFs
                    )
                )

            eeg_data = self.serial_thread.get_data_range(
                segment_start, requested
            )
            if self.buttonTraining.isChecked():
                from src.svm_classifier import save_training_trial
                training_label = int(self.comboTrainingTarget.currentData())
                training_split = self.comboTrainingSplit.currentData()
                data_path, total_trials = save_training_trial(
                    eeg_data[list(self._channel), :], training_label, self.orgFs,
                    dataset=training_split,
                )
                self.labelStatus.setText(
                    "{}已记录：{}（共 {} 轮）".format(
                        "留出测试数据" if training_split == "holdout" else "训练数据",
                        data_path.name, total_trials,
                    )
                )
            worker = BlinkProcessingWorker(
                eeg_data, self._channel, frequencies, self.orgFs,
                use_svm=self._svm_mode,
                decoder_mode=self._decoder_mode,
                num_harms=FBCCA_NUM_HARMONICS,
                num_fbs=FBCCA_NUM_FILTERBANKS,
                phases_rad=SSVEP_JFPM_PHASES_RAD,
            )
            self._blink_worker = worker
            worker.result_ready.connect(self._on_blink_result)
            worker.finished.connect(self._on_blink_worker_finished)
            worker.start()
        except Exception as error:
            logging.exception("启动本轮识别失败")
            self._show_result_error(str(error))
            self._finish_blink_processing()

    # ---------------- 结果 ----------------

    def _on_blink_result(self, result):
        if "error" in result:
            self._show_result_error(result["error"])
            return

        index = result["index"]
        score = result["score"]
        method = result.get("method", "FBCCA")
        frequencies = result["frequencies"]
        if not 0 <= index < len(frequencies):
            self._show_result_error("识别返回了无效目标索引：{}".format(index))
            return

        frequency = frequencies[index]
        target_label = self.target_labels()[index]
        self.labelFreq.setText("{:.2f} Hz".format(frequency))
        self.labelScore.setText(
            "目标 {} · {} {} {:.3f}".format(
                target_label, method,
                "置信度" if method == "RBF-SVM" else "分数", score,
            )
        )

        self.history.insert(
            0, "{} {:.2f}Hz [{} {:.2f}]".format(target_label, frequency, method, score)
        )
        self.history = self.history[:8]
        self.labelHistory.setText("历史：" + "  →  ".join(self.history))

        for position, button in enumerate(self.buttons):
            button.changeColor("#E8B04B" if position == index else "white")

        confidence = result.get("confidence")
        logging.info("识别结果：%s F%d %.2fHz 分数 %.4f 置信度 %s",
                     method, index + 1, frequency, score, confidence)
        self.on_target_recognized(index, confidence)

    def on_target_recognized(self, index, confidence=None):
        """供实验模式把分类结果接到对应任务逻辑。

        confidence 为当前窗口 top/second 判别比，供界面做信号质量监控。
        """

    def _show_result_error(self, message):
        self.labelFreq.setText("—")
        self.labelScore.setText("识别失败：{}".format(message))
        logging.error("本轮识别失败：%s", message)

    def _on_blink_worker_finished(self):
        worker = self._blink_worker
        self._blink_worker = None
        self._finish_blink_processing()
        if worker is not None:
            worker.deleteLater()

    def _finish_blink_processing(self):
        self._processing_blink = False
        self._trial_start_index = None
        self.buttonAbove.setEnabled(True)
        self.buttonMode.setEnabled(True)
        self.buttonAbove.setText("下一轮")

    # ---------------- 收尾 ----------------

    def closeEvent(self, event):
        self.timer.stop()
        if self._impedance_mode:
            try:
                self._stop_impedance_observation()
            except Exception:
                logging.exception("退出时切回正常 EEG 模式失败")
        if self.serial_thread is not None:
            if not self.serial_thread.stop():
                QMessageBox.warning(
                    self, "串口线程未退出",
                    "串口接收线程未能在 5 秒内结束，请检查设备连接。",
                )
                event.ignore()
                return
        if self._blink_worker is not None and self._blink_worker.isRunning():
            self._blink_worker.wait()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)


class PianoCompareController:
    """为钢琴块控制台提供可选的独立对比采集生命周期。"""

    def __init__(self, app):
        self.app = app
        self.recorder = None
        self.last_sample_index = None
        self.stimulation_start_index = None
        self.trial_score_index = None
        self.trial_repeat_index = None
        self.target_index = 0
        self.target_repeat_count = 0
        self.trial_number = 0
        self.trial_id = None
        self.pending_window = None
        self.window_index = 0
        self.trial_open = False
        self.saved_path = None
        self.trial_result_index = None
        self.prediction_streak_index = None
        self.prediction_streak_count = 0
        # 滚动置信度监控：每窗口记录 top/second，用 20 窗中位数检测信号质量漂移。
        self.conf_window = deque(maxlen=20)
        # 实时准确率：按试次记，每个试次只用"最新一窗"的猜测，避免逐窗重复计数
        self.trial_verdict = {}
        # 分目标准确率：true_index → [命中数, 总次数]
        self.key_verdict = {}
        self.conf_baseline = None
        self.conf_warned = False
        # 信号质量：开采前静息 RMS 基线 + 运行期每 N 试次复查。
        self.quality_state = "idle"          # idle / rest / ready / running / blocked
        self.quality_baseline = None         # 每通道 RMS 基线（µV），取自运行初期若干试次
        self.quality_run_samples = []        # 运行初期空闲段 RMS 样本，用来建立基线
        self.quality_rest_start = None       # 静息窗口起点（帧索引）
        self.quality_rest_read = None        # 静息窗口已累计到的帧索引
        self.quality_rest_sum_sq = None      # 静息窗口平方和（每通道）
        self.quality_rest_count = 0          # 静息窗口已累计样本数
        self.quality_rest_deadline = None    # 静息结束时刻（monotonic）
        self.quality_last_check_trial = 0    # 上次复查时的试次号
        self.capture_timer = QTimer(app)
        self.capture_timer.setTimerType(Qt.PreciseTimer)
        self.capture_timer.setInterval(PIANO_COMPARE_CAPTURE_INTERVAL_MS)
        self.capture_timer.timeout.connect(_safe_slot(self.capture_samples))

    def start(self):
        app = self.app
        if self.recorder is not None:
            if not self.sequence_complete:
                self.begin_trial()
            return
        if app.serial_thread is None or not app.serial_thread.isRunning():
            return

        start_index = app.serial_thread.get_write_index()
        self.last_sample_index = start_index
        self.stimulation_start_index = start_index
        self.saved_path = None
        self.trial_number = 0
        self.trial_id = None
        self.target_index = 0
        self.target_repeat_count = 0
        self._sync_piano_target()
        requested_session_id = (
            app._session_id if app.piano_single_target_mode
            else app._compare_session_id
        )
        session_id = requested_session_id or time.strftime("piano_%Y%m%d_%H%M%S")
        self.recorder = PianoCompareRecorder(
            Path(__file__).resolve().parent / PIANO_COMPARE_DATA_DIRECTORY,
            session_id, app.paradigm, start_index,
            {
                "score_name": "七白键固定采集序列",
                "score_chords": list(app.target_labels()),
                "score_step_info": [],
                "acquisition_order": list(app.target_labels()),
                "repetitions_per_white_key": int(
                    PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY
                ),
                "target_roots": app.target_labels(),
                "target_frequencies_hz": app.target_frequencies(),
                "sample_rate": float(app.orgFs),
                "channel_indices": list(app._channel),
                "eeg": "50 Hz notch and {:.1f}-{:.1f} Hz Butterworth bandpass filtered; used for online and offline FBCCA".format(
                    PIANO_COMPARE_BANDPASS_LOW_HZ,
                    PIANO_COMPARE_BANDPASS_HIGH_HZ,
                ),
                "eeg_raw": "unfiltered float32 frame values converted to float64 volts",
                "online_window_seconds": float(PIANO_COMPARE_WINDOW_SECONDS),
                "online_time_windows_seconds": list(
                    PIANO_COMPARE_TIME_WINDOWS_SECONDS
                ),
                "online_update_interval_seconds": float(
                    PIANO_COMPARE_UPDATE_INTERVAL_SECONDS
                ),
                "visual_latency_seconds": float(PIANO_COMPARE_LATENCY_SECONDS),
                "target_phases_rad": [
                    float(value) * math.pi for value in self.app.key_phr[0]
                ] if getattr(self.app, "key_phr", None) else [],
                "jfpm_phases_enabled": bool(
                    getattr(self.app, "piano_use_jfpm_phases", False)
                ),
                "decoder_mode": (
                    "jfpm" if getattr(self.app, "piano_decode_jfpm", False)
                    else "fbcca"
                ),
                "jfpm_latency_seconds": float(
                    getattr(self.app, "piano_jfpm_latency_seconds", 0.0)
                ),
            },
        )
        self.recorder.add_event("stimulation_start", start_index,
                                paradigm=app.paradigm)
        self.begin_trial(start_index)
        app.labelStatus.setText(
            "三范式采集记录中：{}；按七个白键顺序各完成 {} 次后可切换范式。".format(
                app.paradigm, PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY
            )
        )
        self.capture_timer.start()

    def trial_total(self):
        """本次采集的总试次数（单目标随机按序列长度，三范式按键数×重复数）。"""
        sequence = getattr(self, "sequence", None)
        if getattr(self.app, "piano_single_target_mode", False) and sequence:
            return len(sequence)
        return len(self.app.target_labels()) * PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY

    def refresh_trial_label(self, status=""):
        """常驻显示当前第几次试次，不依赖识别结果刷新。"""
        label = getattr(self.app, "labelTrial", None)
        if label is None:
            return
        total = self.trial_total()
        if status:
            label.setText("第 {}/{} 次 · {}".format(self.trial_number, total, status))
        else:
            label.setText("第 {}/{} 次".format(self.trial_number, total))

    def request_trial(self):
        """空格推进：会话进行中且上一试次已结束时，开始下一个试次。"""
        if self.recorder is None or self.trial_open:
            return
        if getattr(self, "paused", False):
            return
        self.begin_trial()

    def begin_trial(self, sample_index=None):
        """记录一次由空格触发的独立刺激起点。"""
        app = self.app
        if self.recorder is None or self.sequence_complete:
            return
        if sample_index is None:
            sample_index = app.serial_thread.get_write_index()
        self.stimulation_start_index = int(sample_index)
        self.trial_score_index = self.target_index
        self.trial_repeat_index = self.target_repeat_count
        self._sync_piano_target()
        self.trial_number += 1
        self.trial_id = "{}-{}".format(self.recorder.session_id, self.trial_number)
        self.window_index = 0
        self.trial_result_index = None
        self.prediction_streak_index = None
        self.prediction_streak_count = 0
        self.trial_open = True
        self.record_current_target(self.stimulation_start_index)
        self.recorder.add_event(
            "trial_start", self.stimulation_start_index,
            trial_id=self.trial_id,
            score_index=self.trial_score_index,
            target_index=self.target_index,
            white_key_number=self.target_index + 1,
            repeat_index=self.trial_repeat_index,
            repeat_number=self.trial_repeat_index + 1,
            true_index=self._current_true_index(),
            true_root=self._current_true_root(),
            chord=self._current_chord(),
            paradigm=app.paradigm,
        )
        self.refresh_trial_label("采集中")

    def _current_true_index(self):
        if 0 <= self.target_index < len(self.app.target_labels()):
            return self.target_index
        return None

    def _sync_piano_target(self):
        """同步钢琴窗口的粉色高亮，使其跟随当前待采集白键。"""
        if hasattr(self.app, "piano"):
            target_index = self.target_index
            if not 0 <= target_index < len(self.app.target_labels()):
                target_index = None
            self.app.piano.comparison_target_index = target_index

    def _current_true_root(self):
        index = self._current_true_index()
        return self.app.target_labels()[index] if index is not None else None

    def _current_chord(self):
        index = self.target_index
        if not 0 <= index < len(self.app.target_labels()):
            return None
        return self.app.target_labels()[index]

    def end_trial(self, sample_index=None):
        app = self.app
        if self.recorder is None or not self.trial_open:
            return
        end_index = (self.recorder.next_sample_index if sample_index is None
                     else int(sample_index))
        self.recorder.add_event(
            "trial_end", end_index,
            trial_id=self.trial_id,
            score_index=self.trial_score_index,
            target_index=self.target_index,
            white_key_number=self.target_index + 1,
            repeat_index=self.trial_repeat_index,
            repeat_number=self.trial_repeat_index + 1,
            paradigm=app.paradigm,
        )
        self.recorder.add_event(
            "target_end", end_index,
            trial_id=self.trial_id,
            score_index=self.trial_score_index,
            target_index=self.target_index,
            white_key_number=self.target_index + 1,
            repeat_index=self.trial_repeat_index,
            repeat_number=self.trial_repeat_index + 1,
        )
        self.trial_open = False
        self.trial_id = None
        self.target_repeat_count += 1
        if self.target_repeat_count >= PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY:
            self.target_index += 1
            self.target_repeat_count = 0
        self._sync_piano_target()
        if not self.sequence_complete:
            next_target_label = (
                app.target_labels()[self.target_index]
                if self.target_index < len(app.target_labels()) else "全部完成"
            )
            result_text = ""
            result_index = getattr(self, "trial_result_index", None)
            if (result_index is not None and
                    0 <= int(result_index) < len(app.target_labels())):
                correct = int(result_index) == int(self.trial_score_index)
                result_text = " · 第 {}/{} 次 · 识别 {}（{}）".format(
                    self.trial_number,
                    self.trial_total(),
                    app.target_labels()[int(result_index)],
                    "正确" if correct else "错误",
                )
            app.labelScore.setText(
                "完成：白键 {}/{} 第 {}/{} 次{}；下一次按空格采集 {}".format(
                    self.trial_score_index + 1,
                    len(app.target_labels()),
                    self.trial_repeat_index + 1,
                    PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
                    result_text,
                    next_target_label,
                )
            )
            self.refresh_trial_label("已完成")

    @property
    def sequence_complete(self):
        return self.target_index >= len(self.app.target_labels())

    def record_current_target(self, sample_index):
        app = self.app
        if self.recorder is None or self._current_true_index() is None:
            return
        root_index = self._current_true_index()
        self.recorder.add_event(
            "target_start", sample_index,
            trial_id=self.trial_id,
            score_index=self.target_index,
            target_index=self.target_index,
            white_key_number=self.target_index + 1,
            repeat_index=self.trial_repeat_index,
            repeat_number=self.trial_repeat_index + 1,
            chord=app.target_labels()[root_index],
            true_index=root_index,
            true_root=app.target_labels()[root_index],
        )

    def capture_samples(self):
        app = self.app
        if self.recorder is None:
            return
        if app.serial_thread is None or not app.serial_thread.isRunning():
            # 接收线程结束后环形缓存仍可读取；先补收最后一段，再保存中断数据。
            capture_error = None
            try:
                self._collect_samples()
            except Exception as error:
                capture_error = error
                logging.exception("串口停止后补收 EEG 数据失败")
            self.stop_stimulation()
            reason = "serial_stopped"
            serial_error = getattr(app.serial_thread, "failure_message", None)
            if serial_error:
                reason += ":{}".format(serial_error)
            if capture_error is not None:
                reason += ";final_capture_error"
            saved_path = self.finish(reason, capture_final=False)
            details = "；原因：{}".format(serial_error) if serial_error else ""
            if capture_error is not None:
                details += "；末段 EEG 补收失败：{}".format(capture_error)
            if saved_path is not None:
                details += "；部分数据已保存：{}".format(saved_path)
            app.labelStatus.setText("串口采集已中断{}".format(details))
            app.labelScore.setText("本次采集已中断；请检查串口/USB 连接后重新开始。")
            app.buttonAbove.setText("采集已中断")
            app.buttonAbove.setEnabled(True)
            return
        try:
            self._collect_samples()
        except Exception as error:
            logging.exception("三范式对比 EEG 数据记录失败")
            app.labelStatus.setText("数据记录失败：{}".format(error))
            self.stop_stimulation()
            self.finish("capture_error", capture_final=False)
            return

    def _collect_samples(self):
        app = self.app
        end_index = app.serial_thread.get_write_index()
        sample_count = end_index - self.last_sample_index
        if sample_count <= 0:
            return
        raw_data = app.serial_thread.get_raw_data_range(
            self.last_sample_index, sample_count
        )
        filtered_data = app.serial_thread.get_data_range(
            self.last_sample_index, sample_count
        )
        self.recorder.append_samples(
            self.last_sample_index,
            raw_data[app._channel, :], filtered_data[app._channel, :],
        )
        self.last_sample_index = end_index

    def online_time_windows(self):
        """返回当前采集模式使用的累计分类窗长。"""
        if getattr(self.app, "piano_single_target_mode", False):
            count = int(round(
                (PIANO_COMPARE_SINGLE_END_SECONDS -
                 PIANO_COMPARE_SINGLE_WINDOW_SECONDS) /
                PIANO_COMPARE_UPDATE_INTERVAL_SECONDS
            )) + 1
            return tuple(
                float(PIANO_COMPARE_SINGLE_WINDOW_SECONDS) +
                index * float(PIANO_COMPARE_UPDATE_INTERVAL_SECONDS)
                for index in range(count)
            )
        return tuple(PIANO_COMPARE_TIME_WINDOWS_SECONDS)

    def process_window(self):
        app = self.app
        if (self.recorder is None or not app._compare_trial_active or
                app._processing_blink or
                app._waiting_for_data or app.serial_thread is None or
                not app.serial_thread.isRunning()):
            return
        if self.sequence_complete:
            app._beta_timer.stop()
            return

        time_windows = self.online_time_windows()
        if self.window_index >= len(time_windows):
            if (getattr(app, "piano_single_target_mode", False) and
                    self.trial_open):
                app.end_blink()
            return
        window_seconds = float(time_windows[self.window_index])
        latency_seconds = (
            PIANO_SINGLE_TARGET_LATENCY_SECONDS
            if getattr(app, "piano_single_target_mode", False)
            else PIANO_COMPARE_LATENCY_SECONDS
        )
        latency_samples = int(round(app.orgFs * latency_seconds))
        window_samples = int(round(app.orgFs * window_seconds))
        start_index = self.stimulation_start_index + latency_samples
        end_index = start_index + window_samples
        if app.serial_thread.get_write_index() < end_index:
            return
        try:
            eeg_data = app.serial_thread.get_data_range(start_index, window_samples)
            self.pending_window = {
                "window_start_index": start_index,
                "window_end_index": end_index,
                "window_seconds": window_seconds,
                "trial_id": self.trial_id,
                "score_index": self.trial_score_index,
                "white_key_number": self.trial_score_index + 1,
                "repeat_index": self.trial_repeat_index,
                "repeat_number": self.trial_repeat_index + 1,
                "true_index": self._current_true_index(),
            }
            if (getattr(app, "piano_single_target_mode", False) and
                    self.window_index == len(time_windows) - 1):
                self.final_window_end_index = end_index
            decode_jfpm = bool(getattr(app, "piano_decode_jfpm", False))
            worker = BlinkProcessingWorker(
                eeg_data, app._channel, app.key_fre[0], app.orgFs,
                use_svm=False,
                decoder_mode=("jfpm" if decode_jfpm else "fbcca"),
                num_harms=(PIANO_JFPM_NUM_HARMONICS if decode_jfpm
                           else PIANO_SSVEP_NUM_HARMONICS),
                num_fbs=PIANO_SSVEP_NUM_FILTERBANKS,
                phases_rad=([phase * math.pi for phase in app.key_phr[0]]
                            if decode_jfpm and getattr(app, "key_phr", None) else None),
                latency_seconds=PIANO_JFPM_LATENCY_SECONDS,
            )
            app._processing_blink = True
            app._blink_worker = worker
            worker.result_ready.connect(self.on_result)
            worker.finished.connect(app._on_blink_worker_finished)
            worker.start()
            self.window_index += 1
        except Exception as error:
            logging.exception("三范式对比滑窗识别失败")
            app.labelScore.setText("对比采集识别错误：{}".format(error))

    def on_result(self, result):
        if self.pending_window is not None and self.recorder is not None:
            pending = self.pending_window
            if "error" in result:
                self.recorder.add_event(
                    "classification_error", pending["window_end_index"],
                    trial_id=pending["trial_id"],
                    score_index=pending["score_index"],
                    repeat_index=pending["repeat_index"],
                    white_key_number=self.trial_score_index + 1,
                    repeat_number=self.trial_repeat_index + 1,
                    message=str(result["error"]),
                    window_start_index=pending["window_start_index"],
                    window_end_index=pending["window_end_index"],
                    window_seconds=pending["window_seconds"],
                )
            else:
                pending["score"] = float(result["score"])
        self.app._on_blink_result(result)
        if "error" in result:
            self.pending_window = None

    def _track_confidence(self, confidence):
        """滚动监控窗口置信度，判断信号质量是否明显下降。

        置信度 = 当前窗口第一名得分 / 第二名得分。它衡量本窗口判决的
        判别裕度，而不是绝对信号强度；中位数明显下降意味着试次变得更
        “模棱两可”，是最贴近主观“不稳定”的在线指标。
        """
        if confidence is None or not np.isfinite(confidence) or confidence > 1e3:
            return
        self.conf_window.append(float(confidence))
        if len(self.conf_window) < self.conf_window.maxlen:
            return
        median_conf = float(np.median(self.conf_window))
        if self.conf_baseline is None:
            self.conf_baseline = median_conf
            return
        if self.conf_baseline <= 0:
            return
        ratio = median_conf / self.conf_baseline
        if ratio < 0.75 and not self.conf_warned:
            self.conf_warned = True
            self.app.labelStatus.setText(
                "信号质量下降：置信度中位 {:.2f}（基线 {:.2f}，低 {:.0f}%），"
                "建议休息或重新校准".format(
                    median_conf, self.conf_baseline, (1.0 - ratio) * 100.0)
            )
            self.app.labelStatus.setStyleSheet("color: #E06C75; font-size: 13px;")
        elif ratio >= 0.9 and self.conf_warned:
            self.conf_warned = False
            self.app.labelStatus.setText(
                "信号质量已恢复：置信度中位 {:.2f}（基线 {:.2f}）".format(
                    median_conf, self.conf_baseline)
            )
            self.app.labelStatus.setStyleSheet("color: #4CC2C4; font-size: 13px;")

    def on_target_recognized(self, index, confidence=None):
        app = self.app
        pending = self.pending_window
        labels = app.target_labels()
        if (self.trial_score_index is None or
                not 0 <= int(index) < len(labels)):
            return
        self._track_confidence(confidence)
        true_index = pending.get("true_index") if pending else None
        correct = true_index is not None and int(index) == int(true_index)
        if self.trial_id is not None and true_index is not None:
            self.trial_verdict[self.trial_id] = bool(correct)
            bucket = self.key_verdict.setdefault(int(true_index), [0, 0])
            bucket[1] += 1
            if correct:
                bucket[0] += 1
            self._refresh_key_accuracy()
        # 连续相同判决达到确认次数后锁定本试次最终结果，屏幕不再逐窗刷新，
        # 避免把"当前窗口猜测"误读成"本次试次结果"。
        if self.trial_result_index is None:
            if int(index) == self.prediction_streak_index:
                self.prediction_streak_count += 1
            else:
                self.prediction_streak_index = int(index)
                self.prediction_streak_count = 1
            if self.prediction_streak_count >= PIANO_COMPARE_CONFIRMATIONS:
                self.trial_result_index = int(index)
                if pending is not None and self.recorder is not None:
                    self.recorder.add_event(
                        "trial_result", pending["window_end_index"],
                        trial_id=self.trial_id,
                        true_index=true_index,
                        predicted_index=int(index),
                        correct=bool(correct),
                        selection="first_three_same",
                        consecutive_count=self.prediction_streak_count,
                    )
                app.labelScore.setText(
                    "第 {}/{} 次 · 已确认：{}（{}）· {}".format(
                        self.trial_number,
                        len(labels) * PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
                        labels[int(index)],
                        "正确" if correct else "错误",
                        self._accuracy_text(),
                    )
                )
                self.refresh_trial_label("已确认")
        if self.trial_result_index is None:
            app.labelScore.setText(
                "第 {}/{} 次 · 白键 {} · 窗口 {:.2f}s · 识别 {}（{}）· {}".format(
                    self.trial_number,
                    len(labels) * PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
                    labels[self.trial_score_index],
                    pending["window_seconds"] if pending else 0.0,
                    labels[int(index)], "正确" if correct else "错误",
                    self._accuracy_text(),
                )
            )
            self.refresh_trial_label()
        if pending is not None and self.recorder is not None:
            self.recorder.add_event(
                "decision", pending["window_end_index"],
                trial_id=pending["trial_id"],
                score_index=pending["score_index"],
                repeat_index=pending["repeat_index"],
                white_key_number=self.trial_score_index + 1,
                repeat_number=self.trial_repeat_index + 1,
                true_index=pending["true_index"],
                true_root=(labels[pending["true_index"]]
                           if pending["true_index"] is not None else None),
                predicted_index=int(index),
                predicted_root=labels[int(index)],
                score=pending.get("score"),
                window_start_index=pending["window_start_index"],
                window_end_index=pending["window_end_index"],
                window_seconds=pending["window_seconds"],
                correct=bool(correct),
            )
        self.pending_window = None

    def _refresh_key_accuracy(self):
        """把 7 个目标各自的准确率写到 labelHistory（自动换行那一行）。"""
        label = getattr(self.app, "labelHistory", None)
        if label is None:
            return
        try:
            labels = self.app.target_labels()
        except Exception:  # noqa: BLE001
            return
        parts = []
        for index, name in enumerate(labels):
            right, total = self.key_verdict.get(index, [0, 0])
            if total == 0:
                parts.append("{} —".format(name))
            else:
                parts.append("{} {:.0f}%（{}/{}）".format(
                    name, 100.0 * right / total, right, total))
        label.setText("各键准确率：" + " · ".join(parts))

    def _accuracy_text(self):
        """实时准确率：全部已开试次 + 最近 10 个试次。"""
        values = list(self.trial_verdict.values())
        if not values:
            return "准确率 —"
        total = len(values)
        right = sum(1 for v in values if v)
        text = "准确率 {:.1f}%（{}/{}）".format(100.0 * right / total, right, total)
        recent = values[-10:]
        if len(recent) >= 5:
            text += " · 近 {} 次 {:.0f}%".format(
                len(recent), 100.0 * sum(1 for v in recent if v) / len(recent))
        return text

    def after_worker(self):
        self.complete_if_ready()

    def complete_if_ready(self):
        if (not self.sequence_complete or self.app._processing_blink or
                self.recorder is None):
            return
        self.stop_stimulation()
        path = self.finish("sequence_completed")
        if path is not None:
            self.app.labelScore.setText(
                "七个白键各采集 {} 次；数据已保存。".format(
                    PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY
                )
            )
            self.app.labelStatus.setText("数据文件：{}".format(path))
            self.app.buttonAbove.setText("本范式采集完成")
            self.app.buttonAbove.setEnabled(False)
            self.app.buttonMode.setEnabled(True)

    def stop_stimulation(self):
        app = self.app
        app._beta_timer.stop()
        app.timer.stop()
        if hasattr(app, "piano"):
            app.piano.stop_hosted_stimulation()

    def finish(self, reason, capture_final=True):
        if self.recorder is None:
            return self.saved_path
        self.capture_timer.stop()
        if (capture_final and self.app.serial_thread is not None and
                self.app.serial_thread.isRunning()):
            try:
                self._collect_samples()
            except Exception:
                logging.exception("停止时补记 EEG 数据失败")
                reason = "{};final_capture_error".format(reason)
        end_index = self.recorder.next_sample_index
        try:
            self.end_trial(end_index)
            self.saved_path = self.recorder.save(end_index, reason)
            logging.info("三范式对比数据已保存：%s", self.saved_path)
            return self.saved_path
        except Exception as error:
            logging.exception("保存三范式对比数据失败")
            self.app.labelStatus.setText("数据保存失败：{}".format(error))
            return None
        finally:
            self.recorder = None
            self.pending_window = None


class PianoSingleTargetController(PianoCompareController):
    """为随机单目标实验生成随机目标顺序并记录七频率 EEG。"""

    def __init__(self, app):
        super().__init__(app)
        self.sequence = []
        self.sequence_position = 0
        self.trial_result_index = None
        self.last_prediction_index = None
        self.prediction_streak_index = None
        self.prediction_streak_count = 0
        self.final_window_end_index = None

    def reset_sequence(self):
        """按轮次平衡地随机排列七个目标，并重置采集计数。"""
        self.sequence_position = 0
        self.trial_result_index = None
        self.last_prediction_index = None
        self.prediction_streak_index = None
        self.prediction_streak_count = 0
        self.app.piano.single_target_completed_indices.clear()
        self.sequence = []
        if self.app.piano_single_target_mode:
            rng = random.SystemRandom()
            for repeat_index in range(int(PIANO_SINGLE_TARGET_REPETITIONS)):
                round_order = list(range(len(PIANO_SINGLE_TARGET_FREQUENCIES_HZ)))
                rng.shuffle(round_order)
                self.sequence.extend(
                    (target_index, repeat_index) for target_index in round_order
                )
        self._load_current_target()

    @property
    def sequence_complete(self):
        return bool(self.sequence) and self.sequence_position >= len(self.sequence)

    def start(self):
        if self.recorder is not None:
            if not self.sequence_complete:
                self.begin_trial()
            return
        # 界面初始化时已生成并显示首个随机目标；开始采集时沿用该顺序，
        # 避免第一次按空格后提示目标被重新洗牌。
        if not self.sequence:
            self.reset_sequence()
        super().start()
        if self.recorder is not None:
            self.recorder.metadata.update({
                "score_name": "七频率随机单目标采集",
                "acquisition_order": [
                    {"target_index": target_index, "repeat_index": repeat_index}
                    for target_index, repeat_index in self.sequence
                ],
                "repetitions_per_white_key": int(PIANO_SINGLE_TARGET_REPETITIONS),
                "repetitions_per_target": int(PIANO_SINGLE_TARGET_REPETITIONS),
                "target_roots": self.app.target_labels(),
                "target_frequencies_hz": self.app.target_frequencies(),
                "online_time_windows_seconds": [
                    float(value) for value in self.online_time_windows()
                ],
                "online_window_start_offset_seconds": float(
                    PIANO_SINGLE_TARGET_LATENCY_SECONDS
                ),
            })

    def _load_current_target(self):
        if not self.sequence or self.sequence_complete:
            return
        self.target_index, self.target_repeat_count = self.sequence[self.sequence_position]
        if hasattr(self.app, "piano"):
            self.app.piano.single_target_index = self.target_index
            self.app.piano.single_target_round = self.target_repeat_count + 1

    def begin_trial(self, sample_index=None):
        self._load_current_target()
        self.trial_result_index = None
        self.last_prediction_index = None
        self.prediction_streak_index = None
        self.prediction_streak_count = 0
        self.final_window_end_index = None
        super().begin_trial(sample_index)

    def _current_true_index(self):
        return self.target_index if 0 <= self.target_index < 7 else None

    def _current_chord(self):
        return self._current_true_root()

    def end_trial(self, sample_index=None):
        if not self.trial_open or self.sequence_complete:
            return super().end_trial(sample_index)
        completed_target, completed_repeat = self.sequence[self.sequence_position]
        if (sample_index is None and self.final_window_end_index is not None and
                self.window_index >= len(self.online_time_windows())):
            sample_index = self.final_window_end_index
        if (self.trial_result_index is None and
                self.last_prediction_index is not None and
                self.recorder is not None):
            self.trial_result_index = self.last_prediction_index
            end_index = (self.recorder.next_sample_index if sample_index is None
                         else int(sample_index))
            self.recorder.add_event(
                "trial_result", end_index,
                trial_id=self.trial_id,
                true_index=completed_target,
                predicted_index=self.trial_result_index,
                correct=bool(self.trial_result_index == completed_target),
                selection="last_window_fallback",
            )
        # 先推进随机序列，使父类结束处理知道当前是否已到最后一个目标。
        self.sequence_position += 1
        super().end_trial(sample_index)
        if self.trial_open:
            self.sequence_position -= 1
            return
        if completed_repeat + 1 >= int(PIANO_SINGLE_TARGET_REPETITIONS):
            self.app.piano.single_target_completed_indices.add(completed_target)
        self._load_current_target()
        if not self.sequence_complete:
            # 试次结束后固定显示本次的最终判决（四连确认值或末窗兜底值），
            # 不再被“下一目标”提示冲掉。
            result_index = getattr(self, "trial_result_index", None)
            result_text = ""
            if (result_index is not None and
                    0 <= int(result_index) < len(self.app.target_labels())):
                correct = int(result_index) == int(completed_target)
                result_text = " · 本次识别 {}（{}）".format(
                    self.app.target_labels()[int(result_index)],
                    "正确" if correct else "错误",
                )
            self.app.labelScore.setText(
                "已完成 {}/{} 次{}；下一目标 {}（第 {} 次）".format(
                    self.sequence_position, len(self.sequence),
                    result_text,
                    self.app.target_labels()[self.target_index],
                    self.target_repeat_count + 1,
                )
            )

    def on_target_recognized(self, index, confidence=None):
        if not 0 <= int(index) < 7:
            return super().on_target_recognized(index, confidence)
        prediction = int(index)
        super().on_target_recognized(prediction, confidence)
        self.last_prediction_index = prediction

    def _sync_piano_target(self):
        self._load_current_target()

    def complete_if_ready(self):
        was_complete = self.sequence_complete
        super().complete_if_ready()
        if was_complete and self.saved_path is not None:
            self.app.labelScore.setText(
                "七个目标各采集 {} 次；随机采集数据已保存。".format(
                    PIANO_SINGLE_TARGET_REPETITIONS
                )
            )

    def after_worker(self):
        if (self.recorder is not None and self.trial_open and
                self.window_index >= len(self.online_time_windows()) and
                not self.app._processing_blink):
            self.app.end_blink()
        super().after_worker()


class PianoSSVEPApp(SSVEPApp):
    """钢琴块模式：按导入曲谱根音数量动态设置 FBCCA 目标。"""

    piano_mode = True
    beta_mode = False
    piano_compare_mode = False
    piano_single_target_mode = False
    piano_calibration_mode = False

    def __init__(self):
        super().__init__()
        self.beta_mode = bool(type(self).beta_mode)
        self.piano_compare_mode = bool(type(self).piano_compare_mode)
        self.piano_decode_jfpm = bool(PIANO_USE_JFPM_DECODER)
        self.piano_use_jfpm_phases = self.piano_decode_jfpm
        # 识别算法下拉里选 "JFPM（实验）" 时，钢琴采集/校准也切到相位敏感解码。
        if str(getattr(self, "_decoder_mode", "fbcca")).lower() == "jfpm":
            self.piano_decode_jfpm = True
        self.piano_jfpm_latency_seconds = float(PIANO_JFPM_LATENCY_SECONDS)
        self.piano_single_target_mode = bool(type(self).piano_single_target_mode)
        self._beta_mode_before_compare = self.beta_mode
        self._single_mode_restore_beta = self.beta_mode
        self._session_id = None
        self._compare_session_id = None
        self._compare_controller = PianoCompareController(self)
        self._single_target_controller = PianoSingleTargetController(self)
        self._compare_trial_active = False
        self._piano_target_labels = ["C", "D", "E"]
        self._piano_target_frequencies = list(PIANO_SSVEP_TARGET_FREQUENCIES_HZ[:3])
        self._calibration_phases = None
        self._calibration_result = None
        self._beta_timer = QTimer(self)
        self._beta_timer.setTimerType(Qt.PreciseTimer)
        update_seconds = (
            PIANO_COMPARE_UPDATE_INTERVAL_SECONDS if self.piano_compare_mode
            else PIANO_BETA_UPDATE_INTERVAL_SECONDS
        )
        self._beta_timer.setInterval(max(1, int(round(update_seconds * 1000))))
        self._beta_timer.timeout.connect(_safe_slot(self._process_beta_window))
        self._beta_candidate = None
        self._beta_candidate_count = 0
        self._beta_latched_target = None
        self._beta_last_trigger_time = 0.0
        self._beta_cycle_start_index = None
        self._beta_window_index = 0
        self._beta_window_seconds = PIANO_BETA_WINDOW_SECONDS
        self._beta_prediction_streak_index = None
        self._beta_prediction_streak_count = 0
        self._beta_locked_index = None
        self._beta_last_prediction_index = None
        self._piano_window_start_index = None
        self._piano_prediction_streak_index = None
        self._piano_prediction_streak_count = 0
        self._piano_last_prediction_index = None
        self._piano_final_prediction_index = None
        self._piano_stimulus_finished = False

    def target_frequencies(self):
        return list(self._piano_target_frequencies)

    def target_labels(self):
        return list(self._piano_target_labels)

    def apply_calibration_result(self, result) -> bool:
        """把一次频率校准的结果套到采集窗口上。

        需要 7 个槽位全部锁定才生效；缺槽位时返回 False，采集继续用
        ``config.PIANO_SSVEP_TARGET_FREQUENCIES_HZ``。
        """
        if not result:
            return False
        frequencies = result.get("frequencies_hz") or result.get("fixed_hz") or []
        if len(frequencies) != 7 or any(value is None for value in frequencies):
            logging.warning("校准结果未填满 7 个槽位，采集沿用配置文件频率")
            return False
        frequencies = [float(value) for value in frequencies]
        # PIANO_USE_JFPM_PHASES 关掉时只套频率，相位一律回到旧的两两 90° 交替。
        use_jfpm = bool(PIANO_USE_JFPM_PHASES)
        if use_jfpm:
            phases = result.get("phases_rad")
            if not phases or len(phases) != 7:
                phases = [2.0 * math.pi * ((3 * index) % 7) / 7
                          for index in range(7)]
            phases = [float(value) for value in phases]
            self._calibration_phases = list(phases)
        else:
            phases = [index * 0.5 * math.pi for index in range(7)]
            self._calibration_phases = None
        self._calibration_result = result
        self.piano_decode_jfpm = bool(use_jfpm)
        self.piano_use_jfpm_phases = self.piano_decode_jfpm
        self._piano_target_labels = ["C", "D", "E", "F", "G", "A", "B"]
        self._piano_target_frequencies = list(frequencies)
        self._frequencies = list(frequencies)
        self.key_fre = [list(frequencies)]
        self.key_phr = [[value / math.pi for value in phases]]
        piano = getattr(self, "piano", None)
        if piano is not None:
            piano.set_comparison_mode(True)
            piano.set_target_frequencies(frequencies)
            piano.set_target_phases(phases)
        self._setup_stimulus_backend()
        if hasattr(self, "labelStatus"):
            self.labelStatus.setText(
                "已套用频率校准 {}：{}；相位{}".format(
                    result.get("session_id", "?"),
                    "、".join("{:.3f}".format(value) for value in frequencies),
                    "已开" if use_jfpm else "已关"))


        logging.info("套用校准结果：%s 相位已开=%s", frequencies, use_jfpm)
        return True

    def _apply_latest_calibration(self):
        """启动采集窗口时套用最近一次完成的校准表（没有就保持配置表）。"""
        try:
            from piano_calibrate import load_latest_result
        except Exception:  # noqa: BLE001
            logging.exception("加载校准结果模块失败")
            return
        result = load_latest_result()
        if not result:
            return
        if self.apply_calibration_result(result):
            self.labelStatus.setText(
                "已套用上次频率校准 {}；要换表请先在启动时做校准。".format(
                    result.get("session_id", "?")))

    def _refresh_piano_phases(self):
        """按当前 JFPM 开关重算初相，并推给渲染层与刺激后端。"""
        frequencies = list(getattr(self, "_piano_target_frequencies", None) or [])
        if not frequencies:
            return
        phases = self._piano_phases(len(frequencies))
        self.key_phr = [[phase / math.pi for phase in phases]]
        piano = getattr(self, "piano", None)
        if piano is not None and hasattr(piano, "set_target_phases"):
            try:
                piano.set_target_phases(phases)
            except Exception:  # noqa: BLE001
                logging.exception("刷新钢琴初相失败")
        try:
            self._setup_stimulus_backend()
        except Exception:  # noqa: BLE001
            logging.exception("刷新刺激后端失败")

    def _piano_phases(self, count):
        """返回 count 个目标的初相（弧度）。

        优先级：本次校准结果 > JFPM 配置表 > 旧的两两 90° 交替。
        """
        calibration_phases = getattr(self, "_calibration_phases", None)
        if (calibration_phases is not None and
                len(calibration_phases) == count):
            return tuple(float(value) for value in calibration_phases)
        if (getattr(self, "piano_use_jfpm_phases", PIANO_USE_JFPM_PHASES) and
                count == len(PIANO_SSVEP_TARGET_PHASES_RAD)):
            return tuple(float(value) for value in PIANO_SSVEP_TARGET_PHASES_RAD)
        return tuple(index * 0.5 * math.pi for index in range(count))

    def _on_piano_targets_changed(self, roots, frequencies):
        logging.info("钢琴目标：%s -> %s", list(roots), list(frequencies))
        self._piano_target_labels = list(roots)
        self._piano_target_frequencies = list(frequencies)
        self._frequencies = list(frequencies)
        self.key_fre = [list(frequencies)]
        phases = self._piano_phases(len(frequencies))
        self.key_phr = [[phase / math.pi for phase in phases]]
        if hasattr(self, "piano") and hasattr(self.piano, "set_target_phases"):
            self.piano.set_target_phases(phases)
        self._setup_stimulus_backend()
        if hasattr(self, "labelScore"):
            self.labelScore.setText(
                ("白键目标：{}（按 C4–B4 顺序）" if self.piano_compare_mode else
                 "曲谱根音目标：{}（按琴键位置排列）").format("、".join(roots))
            )
        if hasattr(self, "_piano_help_label"):
            if self.piano_compare_mode:
                self._piano_help_label.setText(
                    "选择方块、牛顿环或圆形加八点范式。七个白键按顺序各采集 {} 次；"
                    "每按一次空格采集一次，不因识别错误重采。完成一个范式后再切换下一个。"
                    .format(PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY)
                )
            else:
                self._piano_help_label.setText(
                    "钢琴键盘与曲谱在独立窗口中显示。识别目标按曲谱根音自动排列：{}。\n"
                    "本窗口用于串口连接、阻抗观察和查看脑电识别结果。".format(
                        " / ".join(roots)
                    )
                )

    def _on_start_clicked(self):
        active_controller = (
            self._single_target_controller if self.piano_single_target_mode
            else self._compare_controller
        )
        if ((self.piano_compare_mode or self.piano_single_target_mode) and
                (active_controller.sequence_complete or
                 self.timer.isActive() or self._waiting_for_data or
                 self._processing_blink)):
            return
        if (self.beta_mode and not self.piano_compare_mode and
                not self.piano_single_target_mode and
                hasattr(self, "piano") and not self.piano.score_loaded):
            QMessageBox.information(
                self, "请先导入曲谱",
                "正常模式需要导入曲谱，用于判断识别和弦是否正确。",
            )
            return
        super()._on_start_clicked()

    def initEvent(self):
        super().initEvent()
        combo = getattr(self, "comboDecoder", None)
        if combo is not None:
            index = combo.findData("jfpm" if self.piano_decode_jfpm else "fbcca")
            if index >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)
            combo.setToolTip(
                "钢琴采集/校准用自己的解码器；选 JFPM 需要先做视觉潜伏期校准")
        self.buttonBetaMode.clicked.connect(self._set_beta_mode)
        self.buttonSingleTargetMode.clicked.connect(self._set_single_target_mode)
        self.editSessionId.editingFinished.connect(self._on_compare_session_changed)
        self.editSessionId.installEventFilter(self)
        try:
            from piano_ssvep import SSVEP_Piano
            self.piano = SSVEP_Piano(
                hosted=True, beta_mode=self.beta_mode,
                # 采集模式（非正常模式）固定 7 个白键目标；正常模式仍按曲谱根音
                comparison_mode=(
                    self.piano_compare_mode
                    or (not self.beta_mode and not self.piano_single_target_mode)
                ),
                single_target_mode=self.piano_single_target_mode,
                target_frequencies_hz=(
                    PIANO_SINGLE_TARGET_FREQUENCIES_HZ
                    if self.piano_single_target_mode else None
                ),
                paradigm=self.paradigm,
                on_targets_changed=self._on_piano_targets_changed,
                can_import_score=lambda: (
                    not self.timer.isActive() and
                    not self._waiting_for_data and
                    not self._processing_blink
                ),
            )
        except Exception as error:
            try:
                import pygame
                pygame.quit()
            except ImportError:
                pass
            QMessageBox.critical(
                self, "钢琴块模块启动失败",
                "无法启动钢琴显示或音频：{}\n请确认已安装 pygame，并检查显示环境。".format(error),
            )
            self.close()
            raise
        # 240 Hz 这类帧率除不尽毫秒（1000/240=4.17 ms），QTimer 只能填整数毫秒，
        # 直接 setInterval(4) 会跑成 250 Hz。改成按绝对时间轴排下一帧，误差不累积。
        # 钢琴构造时就会回调 _on_piano_targets_changed，那时 self.piano 还没赋值，
        # 初相没设进去；这里补一次。
        try:
            self.piano.set_target_phases(
                self._piano_phases(len(self.piano.target_frequencies)))
        except Exception:  # noqa: BLE001
            logging.exception("设置钢琴初相失败")
        self._piano_frame_period = 1.0 / float(PIANO_DISPLAY_REFRESH_RATE_HZ)
        self._piano_next_deadline = None
        self._piano_timer = QTimer(self)
        self._piano_timer.setTimerType(Qt.PreciseTimer)
        self._piano_timer.setSingleShot(True)
        self._piano_timer.timeout.connect(_safe_slot(self._update_piano))
        self._piano_next_deadline = time.perf_counter()
        self._piano_timer.start(0)
        if self.piano_single_target_mode:
            self._single_target_controller.reset_sequence()
        if not (self.piano_calibration_mode or self.piano_single_target_mode or
                self.beta_mode):
            self._apply_latest_calibration()

    def eventFilter(self, watched, event):
        """编号框有焦点时拦截空格，避免空格被当作编号字符输入。"""
        if (watched is getattr(self, "editSessionId", None) and
                event.type() == QtCore.QEvent.KeyPress):
            if (event.key() == Qt.Key_Space and
                    (self.piano_single_target_mode or self.piano_compare_mode)):
                self._on_space_shortcut()
                return True
        return super().eventFilter(watched, event)

    def _update_piano(self):
        now = time.perf_counter()
        self.piano.update_frame()
        if not self.piano.running:
            self.close()
            return
        if self._piano_next_deadline is None:
            self._piano_next_deadline = now
        self._piano_next_deadline += self._piano_frame_period
        # 落后超过 50 ms 说明被系统调度打断，重新对齐，避免连续补帧刷屏。
        if self._piano_next_deadline < now - 0.05:
            self._piano_next_deadline = now + self._piano_frame_period
        delay_ms = int(round((self._piano_next_deadline - now) * 1000.0))
        self._piano_timer.start(max(0, delay_ms))

    def _begin_blink_timer(self):
        self._compare_trial_active = bool(
            self.piano_compare_mode or self.piano_single_target_mode
        )
        super()._begin_blink_timer()
        single_target_started = False
        if self.piano_single_target_mode:
            self._single_target_controller.start()
            single_target_started = (
                self._single_target_controller.recorder is not None
            )
            if not single_target_started:
                self.timer.stop()
                self._compare_trial_active = False
                self.buttonAbove.setEnabled(True)
                self.buttonAbove.setText("开始")
                return
        self.buttonBetaMode.setEnabled(False)
        self.buttonSingleTargetMode.setEnabled(False)
        if hasattr(self, "piano"):
            self.piano.start_hosted_stimulation()
        if self.beta_mode:
            self._beta_candidate = None
            self._beta_candidate_count = 0
            self._beta_latched_target = None
            self._beta_last_trigger_time = 0.0
            self._beta_cycle_start_index = None
            self._reset_beta_decision()
            self._beta_timer.start()
            self.labelScore.setText(
                "正常模式：跳过 {:.1f}s，窗 1.0–3.0s 共 {} 个，连续 {} 次同判锁定".format(
                    PIANO_COMPARE_LATENCY_SECONDS,
                    len(PIANO_COMPARE_TIME_WINDOWS_SECONDS),
                    PIANO_COMPARE_CONFIRMATIONS,
                )
            )
        elif not self.piano_compare_mode and not self.piano_single_target_mode:
            self._piano_window_start_index = None
            self._piano_prediction_streak_index = None
            self._piano_prediction_streak_count = 0
            self._piano_last_prediction_index = None
            self._piano_final_prediction_index = None
            self._piano_stimulus_finished = False
            self._beta_timer.start()
        if self.piano_compare_mode or self.piano_single_target_mode:
            controller = (self._single_target_controller
                          if self.piano_single_target_mode
                          else self._compare_controller)
            if not single_target_started:
                controller.start()
            self.labelScore.setText(
                "采集目标：白键 {} 第 {}/{} 次；窗长 {:.2f}–{:.2f}s".format(
                    self.target_labels()[controller.target_index],
                    controller.target_repeat_count + 1,
                    PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
                    PIANO_COMPARE_TIME_WINDOWS_SECONDS[0],
                    PIANO_COMPARE_TIME_WINDOWS_SECONDS[-1],
                )
            )

    def _set_beta_mode(self, enabled):
        """由钢琴块窗口切换识别模式；只允许在刺激开始前调用。"""
        if self.piano_compare_mode or self.piano_single_target_mode:
            self.buttonBetaMode.setChecked(False)
            return
        if self.timer.isActive() or self._waiting_for_data or self._processing_blink:
            return
        self.beta_mode = bool(enabled)
        if hasattr(self, "piano"):
            self.piano.beta_mode = self.beta_mode
        self.setWindowTitle(
            "YuEEG · 钢琴块 正常模式（连续识别）" if self.beta_mode
            else "YuEEG · 钢琴块 SSVEP（曲谱根音）"
        )
        if hasattr(self, "_piano_title_label"):
            self._piano_title_label.setText(
                "钢琴块 正常模式实验控制台" if self.beta_mode else "钢琴块实验控制台"
            )
        if hasattr(self, "_piano_help_label"):
            self._piano_help_label.setText(
                "钢琴键盘与曲谱在独立窗口中显示。请先导入曲谱；正常模式在稳定识别后延迟演奏，不匹配当前和弦时跳过。\n"
                "本窗口用于串口连接、阻抗观察和查看曲谱根音脑电识别结果。"
                if self.beta_mode else
                "钢琴键盘与曲谱在独立窗口中显示。请在钢琴窗口导入曲谱；\n"
                "本窗口用于串口连接、阻抗观察和查看曲谱根音脑电识别结果。"
            )
        self._beta_candidate = None
        self._beta_candidate_count = 0
        self._beta_latched_target = None
        self._reset_beta_decision()
        if hasattr(self, "labelScore"):
            self.labelScore.setText(
                "正常模式已开启：启动后连续识别" if self.beta_mode else "标准单轮识别模式"
            )
        if hasattr(self, "buttonBetaMode"):
            self.buttonBetaMode.setChecked(self.beta_mode)
            self.buttonBetaMode.setText(
                "正常模式：已开启" if self.beta_mode else "启用正常模式"
            )

    def _set_single_target_mode(self, enabled):
        """切换随机单目标采集模式，仅允许在采集轮次之间切换。"""
        enabled = bool(enabled)
        if enabled == self.piano_single_target_mode:
            return
        controller = self._single_target_controller
        if (self.timer.isActive() or self._waiting_for_data or
                self._processing_blink or controller.recorder is not None):
            self.buttonSingleTargetMode.setChecked(self.piano_single_target_mode)
            QMessageBox.information(
                self, "当前正在进行实验", "请完成或停止当前采集后再切换目标模式。"
            )
            return
        if enabled:
            self._single_mode_restore_beta = self.beta_mode
            self.piano_single_target_mode = True
            self.beta_mode = True
            self.piano.set_single_target_mode(
                True, PIANO_SINGLE_TARGET_FREQUENCIES_HZ
            )
            controller.reset_sequence()
        else:
            self.piano_single_target_mode = False
            self.beta_mode = self._single_mode_restore_beta
            self.piano.set_single_target_mode(False)
        self.piano.beta_mode = self.beta_mode
        update_seconds = (
            PIANO_COMPARE_UPDATE_INTERVAL_SECONDS if enabled
            else PIANO_BETA_UPDATE_INTERVAL_SECONDS
        )
        self._beta_timer.setInterval(max(1, int(round(update_seconds * 1000))))
        self.buttonSingleTargetMode.setChecked(enabled)
        self.buttonSingleTargetMode.setText(
            "七频率同时闪烁采集：已开启" if enabled
            else "七频率同时闪烁采集"
        )
        self.buttonBetaMode.setChecked(self.beta_mode and not enabled)
        self.buttonBetaMode.setEnabled(not enabled and not self.piano_compare_mode)
        self.setWindowTitle(
            "YuEEG · 钢琴块随机单目标采集" if enabled else
            "YuEEG · 钢琴块 正常模式（连续识别）" if self.beta_mode else
            "YuEEG · 钢琴块 SSVEP（曲谱根音）"
        )
        self._piano_title_label.setText(
            "钢琴块随机单目标采集控制台" if enabled else
            "钢琴块 正常模式实验控制台" if self.beta_mode else "钢琴块实验控制台"
        )
        self._piano_help_label.setText(
            "七个目标频率同时闪烁；随机指定本试次评估目标，每个目标采集 {} 次；"
            "首次三连作为结果，观察结束仍无三连时使用最后一个窗口。按空格开始试次。".format(
                PIANO_SINGLE_TARGET_REPETITIONS
            ) if enabled else
            "钢琴键盘与曲谱在独立窗口中显示。请先导入曲谱；正常模式在稳定识别后延迟演奏，不匹配当前和弦时跳过。"
            if self.beta_mode else
            "钢琴键盘与曲谱在独立窗口中显示。请在钢琴窗口导入曲谱；本窗口用于串口连接和查看识别结果。"
        )
        self.labelScore.setText(
            "七频率同时闪烁采集已开启：选择视觉范式后按空格开始试次。"
            if enabled else "标准单轮识别模式"
        )

    def _on_compare_session_changed(self):
        """验证手动输入的数据编号；空白时让采集器自动生成编号。"""
        if (self._single_target_controller.recorder is not None or
                self._compare_controller.recorder is not None):
            self.editSessionId.setText(str(self._session_id or ""))
            QMessageBox.information(self, "采集编号已锁定", "请在开始采集前修改数据编号。")
            return
        value = self.editSessionId.text().strip()
        valid_subject_id = bool(value) and not value.startswith(".") and all(
            character.isalnum() or character in "_.-"
            for character in value
        )
        if value and (len(value) > 64 or not valid_subject_id):
            self.editSessionId.setText(str(self._session_id or ""))
            QMessageBox.warning(
                self, "受试者编号无效",
                "编号可包含中文、字母、数字、点、下划线和连字符，长度不超过 64 个字符。",
            )
            return
        self._session_id = value or None
        self._compare_session_id = value or None

    def _start_warmup(self):
        if not self.beta_mode:
            return super()._start_warmup()
        self._waiting_for_data = True
        window_seconds = (
            PIANO_COMPARE_WINDOW_SECONDS if (
                self.piano_compare_mode or self.piano_single_target_mode
            ) else PIANO_BETA_WINDOW_SECONDS
        )
        self._warmup_required_samples = int(self.orgFs * window_seconds)
        self._warmup_deadline = time.monotonic() + SSVEP_WARMUP_TIMEOUT_SECONDS
        self._warmup_last_write = None
        self._warmup_last_growth = time.monotonic()
        self._warmup_restarted = False
        self.buttonAbove.setEnabled(False)
        self.buttonAbove.setText("准备中…")
        QTimer.singleShot(50, self._poll_serial_warmup)

    def _cancel_warmup(self, message):
        super()._cancel_warmup(message)
        self.buttonBetaMode.setEnabled(
            not self.piano_compare_mode and not self.piano_single_target_mode
        )
        self.buttonSingleTargetMode.setEnabled(True)

    def onTimerOut(self):
        if self.piano_compare_mode:
            return SSVEPApp.onTimerOut(self)
        if not self.beta_mode:
            first_frame = self.count == 0
            result = super().onTimerOut()
            if (first_frame and self.piano_mode and
                    not self.piano_compare_mode and
                    not self.piano_single_target_mode and
                    self._trial_start_index is not None):
                latency = int(round(self.orgFs * SSVEP_LATENCY_SECONDS))
                self._piano_window_start_index = self._trial_start_index + latency
            return result
        if self.count == 0:
            self._blink_started_ns = time.perf_counter_ns()
            self._last_frame_time_ns = None
            self._frame_intervals = []
            if self.serial_thread is not None:
                self._trial_start_index = self.serial_thread.get_write_index()
                if (not self.piano_compare_mode and
                        not self.piano_single_target_mode):
                    self._beta_cycle_start_index = self._trial_start_index
                    self._reset_beta_decision()
        now_ns = time.perf_counter_ns()
        if self._last_frame_time_ns is not None:
            self._frame_intervals.append(
                (now_ns - self._last_frame_time_ns) / 1e9
            )
        self._last_frame_time_ns = now_ns
        self.count += 1
        elapsed = (time.perf_counter_ns() - self._blink_started_ns) / 1e9
        for index in range(min(len(self.key_fre[0]), len(self.buttons))):
            self.buttons[index].changeColor(self.calculate_color(elapsed, index))

    def _piano_decoder_params(self):
        """钢琴各在线模式共用的解码参数，避免 正常模式与采集各走一套设置。"""
        decode_jfpm = bool(getattr(self, "piano_decode_jfpm", False))
        return {
            "decoder_mode": "jfpm" if decode_jfpm else "fbcca",
            "num_harms": (PIANO_JFPM_NUM_HARMONICS if decode_jfpm
                          else PIANO_SSVEP_NUM_HARMONICS),
            "num_fbs": PIANO_SSVEP_NUM_FILTERBANKS,
            "phases_rad": ([phase * math.pi for phase in self.key_phr[0]]
                           if decode_jfpm and getattr(self, "key_phr", None)
                           else None),
            "latency_seconds": PIANO_JFPM_LATENCY_SECONDS,
        }

    def _beta_time_windows(self):
        """正常模式与采集共用同一套累计窗长（1.0–3.0 s，9 个）。"""
        return tuple(float(value) for value in PIANO_COMPARE_TIME_WINDOWS_SECONDS)

    def _reset_beta_decision(self):
        """把一轮正常模式 的窗口与连续判决清回初始状态。"""
        self._beta_window_index = 0
        self._beta_window_seconds = PIANO_BETA_WINDOW_SECONDS
        self._beta_window_end_index = None
        self._beta_prediction_streak_index = None
        self._beta_prediction_streak_count = 0
        self._beta_locked_index = None
        self._beta_last_prediction_index = None

    def _reset_beta_cycle(self):
        """一轮正常模式 结束：下一次从当前写指针重新起算。"""
        if (self.serial_thread is not None and
                self.serial_thread.isRunning()):
            self._beta_cycle_start_index = self.serial_thread.get_write_index()
        self._reset_beta_decision()

    def _finalize_beta_cycle(self, selection, index=None):
        """按采集口径给本轮正常模式 定案：连续确认值，或末窗兜底值。"""
        if index is None:
            index = self._beta_last_prediction_index
        labels = self.target_labels()
        if index is None or not 0 <= int(index) < len(labels):
            self.labelScore.setText("正常模式本轮无有效判决，重新开始")
            self._reset_beta_cycle()
            return
        index = int(index)
        self._beta_locked_index = index
        accepted = self.piano.submit_ssvep_result(index)
        if accepted:
            self.labelScore.setText(
                "正常模式已确认 {} · {:.1f}s 后演奏（{}）".format(
                    labels[index], PIANO_BETA_AUDIO_DELAY_SECONDS,
                    "连续确认" if selection == "first_confirmed" else "末窗兜底",
                )
            )
        else:
            expected = (
                self.piano.score_chords[self.piano.score_index]
                if self.piano.score_index < len(self.piano.score_chords)
                else "无待演奏和弦"
            )
            self.labelScore.setText(
                "正常模式识别为 {}，当前应弹 {}；未演奏".format(labels[index], expected)
            )
        logging.info(
            "正常模式判决：%s（%s）· 窗口 %.2f s",
            labels[index], selection, self._beta_window_seconds,
        )
        self._reset_beta_cycle()

    def _process_beta_window(self):
        if self.piano_single_target_mode:
            self._single_target_controller.process_window()
            return
        if self.piano_compare_mode:
            self._compare_controller.process_window()
            return
        if not self.beta_mode and self.piano_mode:
            self._process_piano_window()
            return
        if (not self.beta_mode or self._processing_blink or self._waiting_for_data or
                self.serial_thread is None or not self.serial_thread.isRunning()):
            return
        if self._beta_cycle_start_index is None:
            return
        windows = self._beta_time_windows()
        if self._beta_window_index >= len(windows):
            # 和采集一致：九窗判完仍没锁定时，用末窗预测兜底。
            self._finalize_beta_cycle("last_window_fallback")
            return
        window_seconds = float(windows[self._beta_window_index])
        start_index = self._beta_cycle_start_index + int(round(
            self.orgFs * PIANO_COMPARE_LATENCY_SECONDS
        ))
        window_samples = int(round(self.orgFs * window_seconds))
        end_index = start_index + window_samples
        if self.serial_thread.get_write_index() < end_index:
            return
        try:
            eeg_data = self.serial_thread.get_data_range(
                start_index, window_samples
            )
            self._beta_window_end_index = end_index
            self._beta_window_seconds = window_seconds
            worker = BlinkProcessingWorker(
                eeg_data, self._channel, self.key_fre[0], self.orgFs,
                use_svm=False, **self._piano_decoder_params()
            )
            self._processing_blink = True
            self._blink_worker = worker
            worker.result_ready.connect(self._on_blink_result)
            worker.finished.connect(self._on_blink_worker_finished)
            worker.start()
            self._beta_window_index += 1
        except Exception as error:
            logging.exception("正常模式滑窗识别失败")
            self.labelScore.setText("正常模式识别错误：{}".format(error))

    def _process_piano_window(self):
        """累计钢琴模式的 EEG 窗口，并在稳定判断或刺激结束时收敛结果。"""
        if (self._processing_blink or self._piano_stimulus_finished or
                self._piano_final_prediction_index is not None or
                self._piano_window_start_index is None or
                not self.timer.isActive() or self.serial_thread is None or
                not self.serial_thread.isRunning()):
            return
        end_index = self.serial_thread.get_write_index()
        window_samples = end_index - self._piano_window_start_index
        if window_samples < int(round(self.orgFs * PIANO_BETA_WINDOW_SECONDS)):
            return
        try:
            eeg_data = self.serial_thread.get_data_range(
                self._piano_window_start_index, window_samples
            )
            worker = BlinkProcessingWorker(
                eeg_data, self._channel, self.key_fre[0], self.orgFs,
                use_svm=False, **self._piano_decoder_params()
            )
            self._processing_blink = True
            self._blink_worker = worker
            worker.result_ready.connect(self._on_piano_window_result)
            worker.finished.connect(self._on_blink_worker_finished)
            worker.start()
        except Exception as error:
            logging.exception("钢琴累计窗口识别失败")
            self.labelScore.setText("识别错误：{}".format(error))

    def _on_piano_window_result(self, result):
        if "error" in result:
            self._show_result_error(result["error"])
            return
        index = int(result["index"])
        self._piano_last_prediction_index = index
        if index == self._piano_prediction_streak_index:
            self._piano_prediction_streak_count += 1
        else:
            self._piano_prediction_streak_index = index
            self._piano_prediction_streak_count = 1
        self.labelFreq.setText("{:.2f} Hz".format(result["frequencies"][index]))
        if self._piano_prediction_streak_count >= PIANO_BETA_CONFIRMATIONS:
            self._piano_final_prediction_index = index
            self.labelScore.setText(
                "连续稳定识别：{}；等待刺激结束".format(self.target_labels()[index])
            )
        else:
            elapsed = (
                self.serial_thread.get_write_index() - self._piano_window_start_index
            ) / float(self.orgFs)
            self.labelScore.setText(
                "累计窗口 {:.2f}s：{}（稳定确认 {}/{}）".format(
                    elapsed, self.target_labels()[index],
                    self._piano_prediction_streak_count, PIANO_BETA_CONFIRMATIONS,
                )
            )

    def _stop_blink(self):
        self._beta_timer.stop()
        self._log_stimulus_frame_timing()
        super()._stop_blink()
        self.buttonBetaMode.setEnabled(
            not self.piano_compare_mode and not self.piano_single_target_mode
        )
        self.buttonSingleTargetMode.setEnabled(True)
        if hasattr(self, "piano"):
            self.piano.stop_hosted_stimulation()
        if self.piano_compare_mode or self.piano_single_target_mode:
            controller = (self._single_target_controller
                          if self.piano_single_target_mode
                          else self._compare_controller)
            path = controller.finish("manual_stop")
            if path is not None:
                self.labelStatus.setText("部分采集数据已保存：{}".format(path))

    def end_blink(self):
        if self.piano_compare_mode or self.piano_single_target_mode:
            self._log_stimulus_frame_timing()
            controller = (self._single_target_controller
                          if self.piano_single_target_mode
                          else self._compare_controller)
            controller.end_trial()
            self.timer.stop()
            if self.stimulus_backend is not None:
                self.stimulus_backend.stop()
            self._beta_timer.stop()
            self._compare_trial_active = False
            self.count = 0
            for button in self.buttons:
                button.changeColor(255)
            if hasattr(self, "piano"):
                self.piano.stop_hosted_stimulation()
            if getattr(controller, "trial_result_index", None) is None:
                self.labelScore.setText("本次刺激结束；按空格触发下一次刺激")
            if not self._processing_blink:
                self._finish_blink_processing()
            controller.complete_if_ready()
            return
        if self.piano_mode and not self.beta_mode:
            self._beta_timer.stop()
            self.timer.stop()
            if self.stimulus_backend is not None:
                self.stimulus_backend.stop()
            for button in self.buttons:
                button.changeColor(255)
            if hasattr(self, "piano"):
                self.piano.stop_hosted_stimulation()
            self._piano_stimulus_finished = True
            if self._piano_final_prediction_index is None:
                self._piano_final_prediction_index = self._piano_last_prediction_index
            if self._piano_final_prediction_index is None:
                self.labelScore.setText("本轮没有可用的稳定识别结果")
            if not self._processing_blink:
                self._finish_blink_processing()
            return
        if hasattr(self, "piano"):
            self.piano.stop_hosted_stimulation()
        super().end_blink()

    def on_target_recognized(self, index, confidence=None):
        if self.piano_single_target_mode:
            return self._single_target_controller.on_target_recognized(index, confidence)
        if self.piano_compare_mode:
            return self._compare_controller.on_target_recognized(index, confidence)
        if not self.beta_mode:
            accepted = self.piano.submit_ssvep_result(index)
            if not accepted:
                expected = (
                    self.piano.score_chords[self.piano.score_index]
                    if self.piano.score_index < len(self.piano.score_chords)
                    else "无待演奏和弦"
                )
                self.labelScore.setText(
                    "识别为 {}，当前应弹 {}；未演奏".format(
                        self.target_labels()[index], expected
                    )
                )
            return accepted
        if self._beta_locked_index is not None:
            return
        if index == self._beta_prediction_streak_index:
            self._beta_prediction_streak_count += 1
        else:
            self._beta_prediction_streak_index = int(index)
            self._beta_prediction_streak_count = 1
        self._beta_last_prediction_index = int(index)
        if self._beta_prediction_streak_count < PIANO_COMPARE_CONFIRMATIONS:
            self.labelScore.setText(
                "正常模式候选 {}：稳定确认 {}/{} · 窗口 {:.2f}s".format(
                    self.target_labels()[index],
                    self._beta_prediction_streak_count,
                    PIANO_COMPARE_CONFIRMATIONS,
                    self._beta_window_seconds,
                )
            )
            return
        self._finalize_beta_cycle("first_confirmed", int(index))

    def _finish_blink_processing(self):
        if self.piano_compare_mode or self.piano_single_target_mode:
            controller = (self._single_target_controller
                          if self.piano_single_target_mode
                          else self._compare_controller)
            self._processing_blink = False
            self._trial_start_index = None
            self.buttonMode.setEnabled(True)
            self.buttonBetaMode.setEnabled(False)
            self.buttonSingleTargetMode.setEnabled(True)
            if controller.sequence_complete:
                return
            if not self._compare_trial_active:
                self.buttonAbove.setEnabled(True)
                self.buttonAbove.setText("按空格触发下一次刺激")
            return
        if self.piano_mode and not self.beta_mode:
            self._processing_blink = False
            if self._piano_stimulus_finished:
                if self._piano_final_prediction_index is not None:
                    self.on_target_recognized(self._piano_final_prediction_index)
                self._trial_start_index = None
                self.buttonAbove.setEnabled(True)
                self.buttonMode.setEnabled(True)
                self.buttonBetaMode.setEnabled(True)
                self.buttonSingleTargetMode.setEnabled(True)
                self.buttonAbove.setText("下一轮")
            return
        if not self.beta_mode:
            super()._finish_blink_processing()
            self.buttonBetaMode.setEnabled(True)
            return
        self._processing_blink = False
        self._trial_start_index = None
        self.buttonAbove.setEnabled(False)
        self.buttonMode.setEnabled(False)
        self.buttonBetaMode.setEnabled(False)
        self.buttonAbove.setText("正常模式识别中…")

    def _on_blink_worker_finished(self):
        if self.piano_mode and not self.beta_mode and not (
                self.piano_compare_mode or self.piano_single_target_mode):
            worker = self._blink_worker
            self._blink_worker = None
            self._processing_blink = False
            if self._piano_stimulus_finished:
                self._finish_blink_processing()
            if worker is not None:
                worker.deleteLater()
            return
        super()._on_blink_worker_finished()
        if self.piano_single_target_mode:
            self._single_target_controller.after_worker()
        elif self.piano_compare_mode:
            self._compare_controller.after_worker()

    def closeEvent(self, event):
        self._compare_controller.finish("window_closed")
        super().closeEvent(event)
        if not event.isAccepted():
            return
        if hasattr(self, "_piano_timer"):
            self._piano_timer.stop()
        self._beta_timer.stop()
        if hasattr(self, "piano"):
            self.piano.running = False
            import pygame
            pygame.quit()


class PianoBetaSSVEPApp(PianoSSVEPApp):
    """命令行直启正常模式；图形界面从钢琴块窗口中的开关切换。"""

    beta_mode = True


class PianoSingleTargetRandomSSVEPApp(PianoSSVEPApp):
    """随机单目标采集入口：七频率刺激，每目标重复十次。"""

    beta_mode = True
    piano_single_target_mode = True

    def initEvent(self):
        super().initEvent()
        self.buttonSingleTargetMode.setEnabled(False)

    def _on_piano_targets_changed(self, roots, frequencies):
        self._piano_target_labels = list(roots)
        self._piano_target_frequencies = list(frequencies)
        self._frequencies = list(frequencies)
        self.key_fre = [list(frequencies)]
        phases = self._piano_phases(len(frequencies))
        self.key_phr = [[phase / math.pi for phase in phases]]
        if hasattr(self, "piano") and hasattr(self.piano, "set_target_phases"):
            self.piano.set_target_phases(phases)
        self._setup_stimulus_backend()
        if hasattr(self, "labelScore"):
            self.labelScore.setText("随机单目标采集：每个目标 {} 次".format(
                PIANO_SINGLE_TARGET_REPETITIONS
            ))
        if hasattr(self, "labelTrial"):
            self.labelTrial.setText("第 0/{} 次 · 按空格开始".format(
                len(frequencies) * int(PIANO_SINGLE_TARGET_REPETITIONS)
            ))


class PianoCalibrationSSVEPApp(PianoSSVEPApp):
    """频率校准入口：7 键同时呈现，逐个槽位试选，最后整体验收。

    与三范式采集分开：配置走 ``config_calib``，数据落
    ``data_save/piano_calibration/``，状态机在 ``piano_calibrate``。
    """

    beta_mode = False
    piano_compare_mode = False
    piano_single_target_mode = False
    piano_calibration_mode = True
    flow_mode = False          # True：校准完（或跳过）自动切到采集窗口

    def __init__(self):
        super().__init__()
        from piano_calibrate import PianoCalibrationController
        self._calibration_controller = PianoCalibrationController(self)
        self._calibration_controller.on_finished = self._on_calibration_finished
        self._calib_problems = []
        self._switching = False
        self._launch_port = None
        self._acquisition_window = None

    def _on_piano_targets_changed(self, roots, frequencies):
        # 曲谱根音只决定钢琴键盘显示；校准的刺激频率固定是 7 个槽位，
        # 否则会跟着当前小节的不同根音变成 3 个、5 个方块。
        self._piano_target_labels = list(roots)
        self._apply_calibration_composition()

    def _add_skip_button(self):
        from PyQt5.QtWidgets import QPushButton
        button = QPushButton("跳过校准，直接采集")
        button.setMinimumHeight(48)
        button.setCursor(Qt.PointingHandCursor)
        button.setStyleSheet(
            "QPushButton { background: #3B4A55; border: 1px solid #7A8C9E; "
            "border-radius: 8px; padding: 8px 16px; font-size: 16px; }"
        )
        button.setToolTip("不校准，直接用 config.PIANO_SSVEP_TARGET_FREQUENCIES_HZ")
        button.clicked.connect(self._skip_calibration)
        anchor = (getattr(self, "buttonSingleTargetMode", None) or
                  getattr(self, "buttonBetaMode", None))
        parent = anchor.parentWidget() if anchor is not None else None
        layout = parent.layout() if parent is not None else None
        if layout is not None:
            layout.insertWidget(0, button)
        else:
            button.setParent(self)
            button.move(24, 24)
            button.show()
        self.buttonSkipCalibration = button

    def _skip_calibration(self):
        if self._switching:
            return
        controller = self._calibration_controller
        self._switching = True
        try:
            if controller.recorder is not None:
                controller.finish("skipped_by_user")
        except Exception:
            logging.exception("跳过校准时收尾失败")
        finally:
            self._switching = False
        # 同进程换窗在真机上会让 Qt5Core 崩（WER: AppCrash ... Qt5Core.dll），
        # 改成重启一个采集子进程，校准窗自己退出。
        if self._restart_into_acquisition(apply_latest=False):
            QApplication.quit()

    def _on_calibration_finished(self, payload):
        if self._switching:
            return
        if not self.flow_mode:
            return
        result_path = (payload or {}).get("result_path")
        logging.info("校准完成：%s（结果 %s）", (payload or {}).get("reason"), result_path)
        if self._restart_into_acquisition(apply_latest=True):
            QApplication.quit()

    def _restart_into_acquisition(self, apply_latest=True):
        """重启到采集模式（子进程）。

        真机上同进程销毁校准窗再建采集窗会让 Qt5Core 崩（WER 里
        pythonw.exe / python.exe + Qt5Core.dll），所以这里只负责起子进程、
        写日志，然后让本进程退出。
        """
        script = Path(__file__).resolve()
        args = [str(script), "--piano", "--paradigm", self.paradigm]
        args.append("--resume-acquisition" if apply_latest else "--skip-calibration")
        port = self._launch_port or getattr(self, "_serial_port_name", None)
        if port:
            args[1:1] = ["--port", port]

        exe = sys.executable
        pythonw = Path(exe).with_name("pythonw.exe")
        if pythonw.exists():
            exe = str(pythonw)
        log_path = script.parent / "acquisition.log"
        try:
            log_handle = open(log_path, "ab")
            log_handle.write(
                "\n=== {} : {} -> acquire ===\n".format(
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    getattr(self, "_mode_name", "?")).encode("utf-8"))
            log_handle.write(("exe: {}\nargs: {!r}\n".format(exe, args)).encode("utf-8"))
            log_handle.flush()
            self._switch_log_handle = log_handle
            subprocess.Popen(
                [exe] + args, cwd=str(script.parent),
                stdin=subprocess.DEVNULL, stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        except Exception:  # noqa: BLE001
            logging.exception("重启采集窗口失败")
            QMessageBox.critical(
                None, "切换到采集失败",
                "新窗口启动失败，详见 acquisition.log")
            return False
        logging.info("校准流程：已启动采集子进程（套用校准=%s，日志 acquisition.log）",
                     apply_latest)
        return True

    def _apply_calibration_composition(self):
        controller = getattr(self, "_calibration_controller", None)
        if controller is None:
            return
        freqs = controller.composition()
        self._piano_target_frequencies = list(freqs)
        self._frequencies = list(freqs)
        self.key_fre = [list(freqs)]
        phases = self._piano_phases(len(freqs))
        self.key_phr = [[phase / math.pi for phase in phases]]
        if hasattr(self, "piano") and hasattr(self.piano, "set_target_phases"):
            self.piano.set_target_phases(phases)
        self._setup_stimulus_backend()
        logging.info("校准槽位频率（%d 键）：%s", len(freqs), freqs)
        piano = getattr(self, "piano", None)
        if piano is not None:
            for position, key in enumerate(piano.keys):
                if position < len(freqs):
                    key.frequency_hz = float(freqs[position])
            # 键面上显示的数字取的是 piano.target_frequencies，必须一起同步，
            # 否则槽位频率变了、屏幕上还是旧表。
            try:
                piano.set_target_frequencies(freqs)
            except Exception:  # noqa: BLE001
                logging.exception("同步钢琴显示频率失败")
            piano.comparison_target_index = controller.slot

    def initEvent(self):
        super().initEvent()
        self._apply_calibration_composition()
        for name in ("buttonSingleTargetMode", "buttonBetaMode", "buttonMode"):
            button = getattr(self, name, None)
            if button is not None:
                button.setEnabled(False)
        # 校准中途换范式会重建键盘、打断槽位试选，直接锁住。
        combo = getattr(self, "comboParadigm", None)
        if combo is not None:
            combo.setEnabled(False)
        self.setWindowTitle("YuEEG · 频率校准（7 键同时）")
        try:
            import config_calib
            self._calib_problems = config_calib.verify_against_acquisition()
        except Exception as error:  # noqa: BLE001
            self._calib_problems = ["校准配置自检失败：{}".format(error)]
        if self._calib_problems:
            self.labelStatus.setText(
                "校准配置与采集不同步（已暂停核对）：" +
                "；".join(self._calib_problems))
        else:
            self.labelStatus.setText(
                "频率校准就绪：按空格开始；7 键同时闪，先试槽位 1。"
                + ("（也可点左上角跳过校准直接采集）"
                   if self.flow_mode else ""))
        if self.flow_mode:
            self._add_skip_button()
        self.labelScore.setText("校准模式：{}".format(
            "自检通过" if not self._calib_problems else "自检有差异"))

    def _on_space_shortcut(self):
        controller = self._calibration_controller
        if controller.recorder is None:
            self._on_start_clicked()
            return
        controller.request_trial()

    def _on_start_clicked(self):
        controller = self._calibration_controller
        if controller.recorder is not None:
            controller.request_trial()
            return
        super()._on_start_clicked()

    def _begin_blink_timer(self):
        controller = self._calibration_controller
        if controller.recorder is None:
            controller.start()
        else:
            controller.request_trial()

    def closeEvent(self, event):
        try:
            if getattr(self, "_calibration_controller", None) is not None:
                self._calibration_controller.finish("window_closed")
        finally:
            super().closeEvent(event)


class WearCheckPlot(QWidget):
    """绘制枕区平均功率谱及全部 EEG 通道的波形和频谱。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(650)
        self.raw = None
        self.sample_rate = float(SAMPLE_RATE)
        self.frequencies = []
        self.channel_stats = []
        self.spectra_db = []
        self.occipital_average_spectrum_db = None
        self.impedance_frequency = None
        self.times = np.array([], dtype=np.float64)
        self.message = "等待 EEG 数据流…"

    def set_message(self, message):
        self.raw = None
        self.impedance_frequency = None
        self.message = str(message)
        self.update()

    def set_data(self, raw, filtered, sample_rate, frequencies,
                 impedance_frequency=None):
        raw = np.asarray(raw, dtype=np.float64)
        filtered = np.asarray(filtered, dtype=np.float64)
        if (raw.ndim != 2 or raw.shape[0] != CHANNEL_COUNT or raw.shape[1] < 16 or
                filtered.shape != raw.shape):
            self.set_message("EEG 数据形状无效")
            return
        self.raw = raw
        self.filtered = filtered
        self.sample_rate = float(sample_rate)
        self.frequencies = list(frequencies)
        self.impedance_frequency = impedance_frequency
        self.times = np.arange(raw.shape[1], dtype=np.float64) / self.sample_rate
        self.channel_stats = []
        self.spectra_db = []
        filtered_channel_psd = []
        window = np.hanning(raw.shape[1])
        scale = self.sample_rate * max(float(np.sum(window * window)), 1e-20)
        bins = np.fft.rfftfreq(raw.shape[1], d=1.0 / self.sample_rate)
        for channel, channel_data in enumerate(raw):
            centered = channel_data - np.median(channel_data)
            centered_uv = centered * 1e6
            rms_uv = float(np.sqrt(np.mean(centered_uv * centered_uv)))
            filtered_center = filtered[channel] - np.median(filtered[channel])
            filtered_rms_uv = float(np.sqrt(np.mean((filtered_center * 1e6) ** 2)))
            span_uv = float(
                np.percentile(centered_uv, 99) - np.percentile(centered_uv, 1)
            )
            peak_to_peak_uv = float(np.max(centered_uv) - np.min(centered_uv))
            spectrum = np.abs(np.fft.rfft(centered * window)) ** 2 / scale
            if spectrum.size > 2:
                spectrum[1:-1] *= 2.0
            spectrum_uv = spectrum * 1e12
            spectrum_db = 10.0 * np.log10(
                np.maximum(spectrum_uv, np.finfo(np.float64).tiny)
            )
            self.channel_stats.append((filtered_rms_uv, rms_uv, span_uv, peak_to_peak_uv))
            self.spectra_db.append((bins, spectrum_db))
            filtered_channel = filtered[channel]
            filtered_centered = filtered_channel - np.median(filtered_channel)
            filtered_spectrum = np.abs(
                np.fft.rfft(filtered_centered * window)
            ) ** 2 / scale
            if filtered_spectrum.size > 2:
                filtered_spectrum[1:-1] *= 2.0
            filtered_channel_psd.append(filtered_spectrum)

        occipital_rows = [int(OCCIPITAL_CHANNELS[name])
                          for name in ("O1", "Oz", "O2")]
        average_psd = np.mean(
            np.asarray(filtered_channel_psd)[occipital_rows], axis=0
        )
        self.occipital_average_spectrum_db = 10.0 * np.log10(
            np.maximum(average_psd * 1e12, np.finfo(np.float64).tiny)
        )
        self.message = ""
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151A20"))
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QColor("#E6EAF0"))
        title = (
            "阻抗测量中：枕区平均功率谱（O1/Oz/O2；50 Hz 陷波后；橙线={:.1f} Hz LOFF）"
            .format(self.impedance_frequency)
            if self.impedance_frequency is not None else
            "枕区平均功率谱（O1/Oz/O2；50 Hz 陷波后，dB µV²/Hz；灰线=目标基频，橙线=50 Hz）"
        )
        painter.drawText(QRectF(12, 5, self.width() - 24, 23),
                         Qt.AlignLeft | Qt.AlignVCenter, title)
        if self.raw is None:
            painter.setPen(QColor("#AAB2BD"))
            painter.drawText(self.rect(), Qt.AlignCenter, self.message)
            painter.end()
            return

        margin_left = 112.0
        margin_right = 16.0
        plot_gap = 34.0
        usable_width = self.width() - margin_left - margin_right - plot_gap
        wave_left = margin_left
        wave_right = wave_left + usable_width * 0.49
        spec_left = wave_right + plot_gap
        spec_right = self.width() - margin_right
        average_left = margin_left
        average_right = self.width() - margin_right
        average_top = 31.0
        average_bottom = 131.0
        top = 170.0
        bottom = self.height() - 28.0
        row_height = max(1.0, (bottom - top) / float(CHANNEL_COUNT))
        wave_color = QColor("#4CC2C4")
        spectrum_color = QColor("#E8B04B")
        grid_color = QColor("#303842")
        labels = CHANNEL_NAMES
        max_time = self.times[-1] if self.times.size else 0.0
        max_freq = min(EEG_WEAR_CHECK_SPECTRUM_MAX_HZ, self.sample_rate / 2.0)
        spectrum_ticks = np.arange(
            0.0, max_freq + EEG_WEAR_CHECK_SPECTRUM_TICK_INTERVAL_HZ * 0.5,
            EEG_WEAR_CHECK_SPECTRUM_TICK_INTERVAL_HZ,
        )

        if self.occipital_average_spectrum_db is not None:
            bins = np.fft.rfftfreq(self.raw.shape[1], d=1.0 / self.sample_rate)
            visible = (bins >= 0.0) & (bins <= max_freq)
            visible_bins = bins[visible]
            values = self.occipital_average_spectrum_db[visible]
            low_db = float(np.percentile(values, 5))
            high_db = float(np.max(values))
            if high_db - low_db < 12.0:
                low_db -= 6.0
                high_db += 6.0
            painter.setPen(QPen(grid_color, 1))
            for fraction in (0.0, 0.5, 1.0):
                y_grid = average_top + fraction * (average_bottom - average_top)
                painter.drawLine(int(average_left), int(y_grid),
                                 int(average_right), int(y_grid))
            for tick_frequency in spectrum_ticks:
                x = average_left + tick_frequency / max_freq * (average_right - average_left)
                painter.drawLine(int(x), int(average_top), int(x), int(average_bottom))
            for target in self.frequencies:
                if 0 < target < max_freq:
                    x = average_left + target / max_freq * (average_right - average_left)
                    painter.setPen(QPen(QColor("#657180"), 1, Qt.DotLine))
                    painter.drawLine(int(x), int(average_top), int(x), int(average_bottom))
            marker_frequency = (
                float(self.impedance_frequency)
                if self.impedance_frequency is not None else 50.0
            )
            if 0.0 < marker_frequency < max_freq:
                x = average_left + marker_frequency / max_freq * (average_right - average_left)
                painter.setPen(QPen(QColor("#E87522"), 1, Qt.DashLine))
                painter.drawLine(int(x), int(average_top), int(x), int(average_bottom))

            average_path = QPainterPath()
            for point_index, (frequency, value) in enumerate(zip(visible_bins, values)):
                x = average_left + float(frequency) / max_freq * (average_right - average_left)
                clipped = min(high_db, max(low_db, float(value)))
                y = average_bottom - (clipped - low_db) / (high_db - low_db) * (
                    average_bottom - average_top
                )
                if point_index == 0:
                    average_path.moveTo(x, y)
                else:
                    average_path.lineTo(x, y)
            painter.save()
            painter.setClipRect(QRectF(
                average_left, average_top,
                average_right - average_left, average_bottom - average_top,
            ))
            painter.setPen(QPen(QColor("#4CC2C4"), 1.6))
            painter.drawPath(average_path)
            painter.restore()

            painter.setPen(QColor("#9AA6B2"))
            painter.drawText(QRectF(3, average_top, margin_left - 9, 18),
                             Qt.AlignRight | Qt.AlignVCenter,
                             "{:.0f}".format(high_db))
            painter.drawText(QRectF(3, average_bottom - 18, margin_left - 9, 18),
                             Qt.AlignRight | Qt.AlignVCenter,
                             "{:.0f}".format(low_db))
            for tick_frequency in spectrum_ticks:
                x = average_left + tick_frequency / max_freq * (average_right - average_left)
                painter.drawText(QRectF(x - 21, average_bottom + 1, 42, 16),
                                 Qt.AlignCenter, "{:.0f}".format(tick_frequency))

        painter.setPen(QColor("#E6EAF0"))
        painter.drawText(QRectF(12, 151, self.width() - 24, 16),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         "逐通道：波形 {:.0f}–{:.0f} Hz 带通、固定 ±{:.0f} µV          频谱未滤波（dB µV²/Hz；灰虚线=目标基频）".format(
                             FILTER_LOW_HZ, FILTER_HIGH_HZ, FIXED_Y_LIMIT_UV))

        for channel in range(CHANNEL_COUNT):
            y_top = top + channel * row_height
            y_bottom = y_top + row_height - 2
            y_mid = (y_top + y_bottom) / 2.0
            painter.setPen(QColor("#D4DCE6"))
            filtered_rms_uv, rms_uv, span_uv, peak_to_peak_uv = self.channel_stats[channel]
            painter.drawText(
                QRectF(10, y_top, margin_left - 15, row_height),
                Qt.AlignLeft | Qt.AlignVCenter,
                "CH{} {}\n滤RMS {:.1f}\n原RMS {:.1f}\nP99-P1 {:.1f}\nP2P {:.1f}".format(
                    channel + 1, labels[channel], filtered_rms_uv, rms_uv,
                    span_uv, peak_to_peak_uv
                ),
            )
            painter.setPen(QPen(grid_color, 1))
            for fraction in (0.0, 0.5, 1.0):
                y_grid = y_top + fraction * (y_bottom - y_top)
                painter.drawLine(int(wave_left), int(y_grid), int(wave_right), int(y_grid))
                painter.drawLine(int(spec_left), int(y_grid), int(spec_right), int(y_grid))
            for tick in range(5):
                wave_x = wave_left + tick * (wave_right - wave_left) / 4.0
                painter.drawLine(int(wave_x), int(y_top), int(wave_x), int(y_bottom))
            for tick_frequency in spectrum_ticks:
                spec_x = spec_left + tick_frequency / max_freq * (spec_right - spec_left)
                painter.drawLine(int(spec_x), int(y_top), int(spec_x), int(y_bottom))
            painter.drawLine(int(wave_left), int(y_mid), int(wave_right), int(y_mid))

            signal_uv = (self.filtered[channel] - np.median(self.filtered[channel])) * 1e6
            plot_limit = float(FIXED_Y_LIMIT_UV)
            painter.setPen(QColor("#8793A1"))
            painter.drawText(QRectF(wave_left + 3, y_top + 1, 95, 13),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             "{:.0f}–{:.0f} Hz 固定 ±{:.0f} µV".format(
                                 FILTER_LOW_HZ, FILTER_HIGH_HZ, plot_limit))
            stride = max(1, int(math.ceil(signal_uv.size / max(300.0, wave_right - wave_left))))
            wave = signal_uv[::stride]
            wave_path = QPainterPath()
            for point_index, value in enumerate(wave):
                x = wave_left + (point_index * stride / max(1, signal_uv.size - 1)) * (wave_right - wave_left)
                y = y_mid - (float(value) / plot_limit) * (y_bottom - y_top) * 0.46
                if point_index == 0:
                    wave_path.moveTo(x, y)
                else:
                    wave_path.lineTo(x, y)
            painter.save()
            painter.setClipRect(QRectF(wave_left, y_top, wave_right - wave_left, y_bottom - y_top))
            painter.setPen(QPen(wave_color, 1.0))
            painter.drawPath(wave_path)
            painter.restore()

            bins, spectrum_db = self.spectra_db[channel]
            visible = (bins >= 0.0) & (bins <= max_freq)
            values = spectrum_db[visible]
            visible_bins = bins[visible]
            if values.size:
                low_db = float(np.percentile(values, 5))
                high_db = float(np.max(values))
                if high_db - low_db < 12.0:
                    low_db -= 6.0
                    high_db += 6.0
                spectrum_path = QPainterPath()
                for point_index, (freq, value) in enumerate(zip(visible_bins, values)):
                    x = spec_left + (float(freq) / max_freq) * (spec_right - spec_left)
                    clipped = min(high_db, max(low_db, float(value)))
                    y = y_bottom - (clipped - low_db) / (high_db - low_db) * (y_bottom - y_top)
                    if point_index == 0:
                        spectrum_path.moveTo(x, y)
                    else:
                        spectrum_path.lineTo(x, y)
                painter.save()
                painter.setClipRect(QRectF(spec_left, y_top, spec_right - spec_left, y_bottom - y_top))
                painter.setPen(QPen(spectrum_color, 1.2))
                painter.drawPath(spectrum_path)
                # 竖线标出当前候选基频，供逐通道查看峰值是否对准目标频率。
                painter.setPen(QPen(QColor("#E87522"), 1, Qt.DashLine)
                               if self.impedance_frequency is not None else
                               QPen(QColor("#657180"), 1, Qt.DotLine))
                for target in self.frequencies:
                    if 0 < target < max_freq:
                        x = spec_left + target / max_freq * (spec_right - spec_left)
                        painter.drawLine(int(x), int(y_top), int(x), int(y_bottom))
                if self.impedance_frequency is not None and 0 < self.impedance_frequency < max_freq:
                    x = spec_left + self.impedance_frequency / max_freq * (spec_right - spec_left)
                    painter.drawLine(int(x), int(y_top), int(x), int(y_bottom))
                painter.restore()

            if channel == CHANNEL_COUNT - 1:
                painter.setPen(QColor("#9AA6B2"))
                for tick in range(5):
                    x = wave_left + tick * (wave_right - wave_left) / 4.0
                    seconds = -max_time + tick * max_time / 4.0
                    painter.drawText(QRectF(x - 22, y_bottom + 1, 44, 16),
                                     Qt.AlignCenter, "{:.0f}".format(seconds))
                for tick_frequency in spectrum_ticks:
                    x = spec_left + tick_frequency / max_freq * (spec_right - spec_left)
                    painter.drawText(QRectF(x - 22, y_bottom + 1, 44, 16),
                                     Qt.AlignCenter, "{:.0f}".format(tick_frequency))

        painter.setPen(QColor("#9AA6B2"))
        painter.drawText(QRectF(wave_left, self.height() - 20, wave_right - wave_left, 18),
                         Qt.AlignCenter, "相对当前时刻的时间（秒）")
        painter.drawText(QRectF(spec_left, self.height() - 20, spec_right - spec_left, 18),
                         Qt.AlignCenter, "频率（Hz）")
        painter.end()


class WearCheckWindow(QDialog):
    """主程序串口数据的非模态佩戴检查窗口，不另开串口。"""

    def __init__(self, app_window):
        super().__init__(app_window, Qt.Window)
        self.app_window = app_window
        self._impedance_mode_seen = False
        self._impedance_start_index = None
        self._normal_eeg_start_index = None
        self.setWindowTitle("YuEEG · EEG 佩戴与信号检查")
        self.resize(1540, 1030)
        self.setMinimumSize(1100, 760)
        self.setStyleSheet(
            "QDialog { background: #101317; color: #E6EAF0; }"
            "QTableWidget { background: #151A20; color: #E6EAF0; "
            "gridline-color: #303842; selection-background-color: #263844; }"
            "QHeaderView::section { background: #202830; color: #D4DCE6; "
            "padding: 5px; border: 1px solid #303842; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(7)
        self.status_label = QLabel("等待 EEG 数据流…")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 14px; color: #C9D3E0;")
        layout.addWidget(self.status_label)
        self.table = QTableWidget(CHANNEL_COUNT, 4, self)
        self._target_headers = None
        self._update_target_headers()
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFixedHeight(275)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        self.plot = WearCheckPlot(self)
        layout.addWidget(self.plot, 1)
        self.hint_label = QLabel(
            "逐通道波形显示 {:.0f}–{:.0f} Hz 带通后数据、纵轴固定 ±{:.0f} µV"
            "（便于跨通道比较幅值）；逐通道频谱未滤波；"
            "枕区平均功率谱和 SNR 使用主程序 50 Hz 陷波后的数据。"
            " SNR 是目标频率及谐波相对邻频背景的谱峰值"
            "（背景排除了本组候选频率及其谐波），不是分类概率；"
            "无闪烁时仅作静息基线参考。".format(
                FILTER_LOW_HZ, FILTER_HIGH_HZ, FIXED_Y_LIMIT_UV)
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #93A1B3; font-size: 12px;")
        layout.addWidget(self.hint_label)
        self.timer = QTimer(self)
        self.timer.setInterval(EEG_WEAR_CHECK_UPDATE_INTERVAL_MS)
        self.timer.timeout.connect(self.refresh_data)

    @staticmethod
    def _target_snr_db(eeg, sample_rate, target_frequency, harmonics,
                       all_target_frequencies):
        sample_count = eeg.size
        if sample_count < 128:
            return float("nan")
        centered = eeg - np.mean(eeg)
        window = np.hanning(sample_count)
        spectrum = np.abs(np.fft.rfft(centered * window)) ** 2
        frequencies = np.fft.rfftfreq(sample_count, d=1.0 / sample_rate)
        if frequencies.size < 2:
            return float("nan")
        bin_width = frequencies[1] - frequencies[0]
        target_bins = {
            int(round(float(other_frequency) * harmonic / bin_width))
            for other_frequency in all_target_frequencies
            for harmonic in range(1, int(harmonics) + 1)
            if float(other_frequency) * harmonic < frequencies[-1]
        }
        scores = []
        tiny = np.finfo(np.float64).tiny
        for harmonic in range(1, int(harmonics) + 1):
            target = float(target_frequency) * harmonic
            if target >= frequencies[-1]:
                continue
            center = int(round(target / bin_width))
            noise_indices = [center + shift
                             for shift in EEG_WEAR_CHECK_SNR_NEIGHBOR_BIN_OFFSETS
                             if (0 <= center + shift < spectrum.size and
                                 all(abs(center + shift - target_bin) > 1
                                     for target_bin in target_bins))]
            if not noise_indices:
                continue
            signal_power = float(np.interp(target, frequencies, spectrum))
            noise_power = float(np.mean(spectrum[noise_indices]))
            scores.append(10.0 * np.log10(max(signal_power, tiny) /
                                          max(noise_power, tiny)))
        return float(np.mean(scores)) if scores else float("nan")

    def _set_status(self, text, warning=False):
        color = "#E8B04B" if warning else "#C9D3E0"
        self.status_label.setStyleSheet("font-size: 14px; color: {};".format(color))
        self.status_label.setText(text)

    def _update_target_headers(self):
        frequencies = self.app_window.target_frequencies()
        labels = self.app_window.target_labels()
        headers = ["通道", "滤波RMS (µV)", "原始RMS (µV)", "P99-P1 (µV)", "P2P (µV)"]
        headers.extend("{} {:.3f} Hz SNR".format(label, frequency)
                       for label, frequency in zip(labels, frequencies))
        signature = tuple(headers)
        if signature != self._target_headers:
            self._target_headers = signature
            self.table.setColumnCount(len(headers))
            self.table.setHorizontalHeaderLabels(headers)
        return frequencies, labels

    def _clear_table(self, text):
        for row in range(CHANNEL_COUNT):
            for column in range(self.table.columnCount()):
                item = QTableWidgetItem("—" if column == 0 else text)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, column, item)

    def refresh_data(self):
        thread = self.app_window.serial_thread
        if thread is None or not thread.isRunning():
            self._impedance_mode_seen = False
            self._impedance_start_index = None
            self._normal_eeg_start_index = None
            self._set_status("串口未连接：请先在主窗口连接 EEG 设备。", warning=True)
            self.plot.set_message("等待 EEG 数据流…")
            self._clear_table("—")
            return
        if self.app_window._impedance_mode:
            if not self._impedance_mode_seen:
                self._impedance_start_index = thread.get_write_index()
            self._impedance_mode_seen = True
            self._normal_eeg_start_index = None
            sample_count = int(round(
                float(self.app_window.orgFs) * EEG_WEAR_CHECK_WINDOW_SECONDS
            ))
            end_index = thread.get_write_index()
            fresh_samples = max(0, end_index - self._impedance_start_index)
            if fresh_samples < sample_count:
                self._set_status(
                    "阻抗激励中：当前不是正常 EEG；正在积累新数据 {:.1f}/{:.1f} 秒。"
                    "图表将标出 {:.1f} Hz LOFF 频率。".format(
                        fresh_samples / float(self.app_window.orgFs),
                        EEG_WEAR_CHECK_WINDOW_SECONDS, LEADOFF_FREQUENCY_HZ,
                    ),
                    warning=True,
                )
                self.plot.set_message("阻抗激励中；等待 {:.1f} 秒新数据".format(
                    EEG_WEAR_CHECK_WINDOW_SECONDS,
                ))
                self._clear_table("阻抗预热")
                return
            start_index = max(end_index - sample_count, self._impedance_start_index)
            try:
                raw = thread.get_raw_data_range(start_index, sample_count)
                filtered = thread.get_data_range(start_index, sample_count)
            except (RuntimeError, ValueError):
                return
            stats = thread.stats_snapshot()
            self._set_status(
                "阻抗激励中（不是正常 EEG）：Fs {:.0f} Hz；窗口 {:.1f} 秒；"
                "橙线标出 {:.1f} Hz LOFF。此数据仅用于观察阻抗激励峰，不用于 SSVEP 判读。"
                " 帧尾错误 {}；NaN/Inf 帧 {}。".format(
                    self.app_window.orgFs, EEG_WEAR_CHECK_WINDOW_SECONDS,
                    LEADOFF_FREQUENCY_HZ, stats["tail_error_frames"],
                    stats["nan_inf_frames"],
                ),
                warning=True,
            )
            self._clear_table("阻抗模式")
            self.plot.set_data(
                raw, filtered, self.app_window.orgFs, (),
                impedance_frequency=LEADOFF_FREQUENCY_HZ,
            )
            return

        sample_count = int(round(
            float(self.app_window.orgFs) * EEG_WEAR_CHECK_WINDOW_SECONDS
        ))
        end_index = thread.get_write_index()
        if self._impedance_mode_seen:
            self._impedance_mode_seen = False
            self._impedance_start_index = None
            self._normal_eeg_start_index = end_index
        available = min(thread.available_samples, end_index)
        fresh_samples = (
            max(0, end_index - self._normal_eeg_start_index)
            if self._normal_eeg_start_index is not None else available
        )
        if fresh_samples < sample_count:
            self._set_status("正常 EEG 数据预热：{:.1f}/{:.1f} 秒".format(
                min(fresh_samples, sample_count) / float(self.app_window.orgFs),
                EEG_WEAR_CHECK_WINDOW_SECONDS,
            ), warning=True)
            self.plot.set_message("至少积累 {:.1f} 秒 EEG 后开始绘图".format(
                EEG_WEAR_CHECK_WINDOW_SECONDS,
            ))
            self._clear_table("预热")
            return
        start_index = max(end_index - sample_count, self._normal_eeg_start_index or 0)
        self._normal_eeg_start_index = None
        try:
            raw = thread.get_raw_data_range(start_index, sample_count)
            filtered = thread.get_data_range(start_index, sample_count)
        except (RuntimeError, ValueError):
            return

        stats = thread.stats_snapshot()
        self._set_status(
            "实时 EEG：Fs {:.0f} Hz；有效帧 {}；帧尾错误 {}；NaN/Inf 帧 {}。"
            " 监视窗 {:.1f} 秒。".format(
                self.app_window.orgFs, stats["valid_frames"],
                stats["tail_error_frames"], stats["nan_inf_frames"],
                EEG_WEAR_CHECK_WINDOW_SECONDS,
            ),
            warning=bool(stats["tail_error_frames"] or stats["nan_inf_frames"]),
        )
        frequencies, labels = self._update_target_headers()
        harmonics = (PIANO_SSVEP_NUM_HARMONICS
                     if getattr(self.app_window, "piano_mode", False)
                     else FBCCA_NUM_HARMONICS)
        for channel in range(CHANNEL_COUNT):
            centered_uv = (raw[channel] - np.median(raw[channel])) * 1e6
            rms = float(np.sqrt(np.mean(centered_uv ** 2)))
            filtered_uv = (filtered[channel] - np.median(filtered[channel])) * 1e6
            filtered_rms = float(np.sqrt(np.mean(filtered_uv ** 2)))
            span = float(np.percentile(centered_uv, 99) - np.percentile(centered_uv, 1))
            peak_to_peak = float(np.max(centered_uv) - np.min(centered_uv))
            values = ["CH{} {}".format(channel + 1, CHANNEL_NAMES[channel]),
                      "{:.1f}".format(filtered_rms), "{:.1f}".format(rms),
                      "{:.1f}".format(span), "{:.1f}".format(peak_to_peak)]
            for frequency in frequencies:
                snr = self._target_snr_db(
                    filtered[channel], self.app_window.orgFs, frequency,
                    harmonics, frequencies,
                )
                values.append("{:.1f}".format(snr) if np.isfinite(snr) else "—")
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(channel, column, item)
        self.plot.set_data(raw, filtered, self.app_window.orgFs, frequencies)

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()
        self.refresh_data()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


class SSVEPMonitorApp(SSVEPApp):
    """扩展 SSVEP 窗口，使用枕区 CH6–CH8 显示频谱响应趋势。"""

    def setup_response_monitor(self):
        self.setWindowTitle("YuEEG · SSVEP 检测与响应监视")
        self.resize(1600, 1000)
        center_layout = QVBoxLayout(self._monitor_container)
        center_layout.setContentsMargins(4, 4, 4, 4)
        center_layout.setSpacing(6)
        self.response_monitor = ResponseMonitorWidget(self)
        center_layout.addWidget(self.response_monitor)
        self._response_timer = QTimer(self)
        self._response_timer.setInterval(250)
        self._response_timer.timeout.connect(self._update_response_monitor)
        self._response_timer.start()

    def _update_response_monitor(self):
        thread = self.serial_thread
        if thread is None or not thread.isRunning():
            self.response_monitor.set_waiting("等待 EEG 数据流…")
            return

        end_index = thread.get_write_index()
        sample_count = min(int(SAMPLE_RATE * 4.0), end_index)
        if sample_count < int(SAMPLE_RATE * 2.0):
            self.response_monitor.set_waiting(
                "积累响应分析窗口：{:.1f}/2.0 秒".format(
                    sample_count / float(SAMPLE_RATE)
                )
            )
            return
        try:
            data = thread.get_data_range(end_index - sample_count, sample_count)
        except (RuntimeError, ValueError):
            return

        # SerialThread 已做 50 Hz 陷波；监视器使用 O1/Oz/O2 三路。
        eeg = data[5:8, :]
        eeg = eeg - np.mean(eeg, axis=1, keepdims=True)
        window = np.hanning(sample_count)
        spectrum = np.abs(np.fft.rfft(eeg * window, axis=1)) ** 2
        power = np.mean(spectrum, axis=0)
        frequencies = np.fft.rfftfreq(sample_count, d=1.0 / SAMPLE_RATE)
        scores = [self._spectral_snr(power, frequencies, target)
                  for target in self._frequencies]
        self.response_monitor.set_scores(scores)

    @staticmethod
    def _spectral_snr(power, bins, target_frequency):
        """基频与前三次谐波相对邻近频点噪声的平均 SNR（dB）。"""
        bin_width = bins[1] - bins[0]
        scores = []
        tiny = np.finfo(np.float64).tiny
        for harmonic in range(1, 5):
            target = target_frequency * harmonic
            if target >= bins[-1]:
                continue
            center = int(round(target / bin_width))
            signal_power = float(np.interp(target, bins, power))
            noise_indices = [center + offset for offset in (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6)
                             if 0 <= center + offset < len(power)]
            if not noise_indices:
                continue
            noise_power = float(np.mean(power[noise_indices]))
            scores.append(10.0 * np.log10(max(signal_power, tiny) / max(noise_power, tiny)))
        return float(np.mean(scores)) if scores else float("nan")

    def _begin_blink_timer(self):
        self.response_monitor.begin_trial()
        super()._begin_blink_timer()

    def end_blink(self):
        super().end_blink()
        self.response_monitor.finish_trial()

    def _stop_blink(self):
        super()._stop_blink()
        self.response_monitor.finish_trial()

    def closeEvent(self, event):
        self._response_timer.stop()
        super().closeEvent(event)


class ResponseMonitorWidget(QWidget):
    """显示目标频率 SNR 及相对刺激前静息基线的变化。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(178)
        self.setMaximumHeight(205)
        self.idle_history = [[] for _ in SSVEP_TARGET_FREQUENCIES_HZ]
        self.current_scores = [float("nan")] * len(SSVEP_TARGET_FREQUENCIES_HZ)
        self.display_scores = list(self.current_scores)
        self.baseline = None
        self.delta = None
        self.trial_active = False
        self.trial_complete = False
        self.wait_message = "等待 EEG 数据流…"

    def set_waiting(self, message):
        self.wait_message = message
        self.update()

    def set_scores(self, scores):
        self.current_scores = list(scores)
        if self.trial_active:
            self.display_scores = list(scores)
            if self.baseline is not None and all(value is not None for value in self.baseline):
                self.delta = [current - baseline
                              for current, baseline in zip(scores, self.baseline)]
        else:
            for history, score in zip(self.idle_history, scores):
                if np.isfinite(score):
                    history.append(float(score))
                    del history[:-20]
            if not self.trial_complete:
                self.display_scores = list(scores)
                self.delta = None
        self.wait_message = ""
        self.update()

    def begin_trial(self):
        self.baseline = [float(np.median(values[-8:])) if values else None
                         for values in self.idle_history]
        self.trial_active = True
        self.trial_complete = False
        self.display_scores = list(self.current_scores)
        if all(value is not None for value in self.baseline):
            self.delta = [score - base for score, base
                          in zip(self.current_scores, self.baseline)]
        else:
            self.delta = None
        self.update()

    def finish_trial(self):
        if self.trial_active:
            self.trial_active = False
            self.trial_complete = True
            self.display_scores = list(self.current_scores)
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151A20"))
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(QColor("#E6EAF0"))
        painter.drawText(QRectF(12, 8, self.width() - 24, 22),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         "SSVEP 响应监视 | O1 / Oz / O2 | 目标频率及前三次谐波")
        if self.wait_message:
            painter.setPen(QColor("#93A1B3"))
            painter.drawText(QRectF(12, 32, self.width() - 24, 24),
                             Qt.AlignLeft | Qt.AlignVCenter, self.wait_message)

        state = ("刺激中：Δ 相对刺激前基线" if self.trial_active else
                 "本轮结果" if self.trial_complete else
                 "静息基线采集中")
        painter.setPen(QColor("#AAB2BD"))
        painter.drawText(QRectF(12, 31, self.width() - 24, 20),
                         Qt.AlignRight | Qt.AlignVCenter, state)

        top = 57
        row_height = max(25.0, (self.height() - top - 10) / len(SSVEP_TARGET_FREQUENCIES_HZ))
        label_width = 126
        value_width = 180
        bar_left = 12 + label_width
        bar_right = max(bar_left + 20, self.width() - value_width - 12)
        bar_width = bar_right - bar_left
        for index, target in enumerate(SSVEP_TARGET_FREQUENCIES_HZ):
            y = top + index * row_height
            painter.setPen(QColor("#C9D3E0"))
            painter.drawText(QRectF(12, y, label_width - 8, row_height),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             "F{}  {:.2f} Hz".format(index + 1, target))
            painter.fillRect(QRectF(bar_left, y + 7, bar_width, row_height - 14),
                             QColor("#29313A"))
            score = self.display_scores[index]
            delta = self.delta[index] if self.delta is not None else None
            if np.isfinite(score):
                # 条形宽度以 0–15 dB 显示；数值仍显示原始 SNR。
                fill_width = bar_width * min(max(score, 0.0), 15.0) / 15.0
                color = QColor("#E8B04B" if delta is not None and delta > 0.0
                               else "#4CC2C4")
                painter.fillRect(QRectF(bar_left, y + 7, fill_width, row_height - 14), color)
                detail = "SNR {:.1f} dB".format(score)
                if delta is not None:
                    detail += "  Δ {:+.1f} dB".format(delta)
                elif self.trial_active:
                    detail += "  基线不足"
            else:
                detail = "等待有效数据"
            painter.setPen(QColor("#C9D3E0"))
            painter.drawText(QRectF(bar_right + 8, y, value_width, row_height),
                             Qt.AlignLeft | Qt.AlignVCenter, detail)
        painter.end()


def _place_control_window(window):
    """把控制台窗口摆到主屏左上角。

    双屏 + 不同缩放时，窗口默认坐标可能被 Windows 虚拟化到主屏外
    （表现为任务栏里有、点它却不出现），所以显式放回来。
    """
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return
    area = screen.availableGeometry()
    width = max(640, min(1200, area.width() - 40))
    height = max(480, min(860, area.height() - 40))
    window.resize(width, height)
    window.move(area.x() + 20, area.y() + 20)
    window.raise_()


def main(argv=None, with_monitor=False):
    parser = argparse.ArgumentParser(description="YuEEG 钢琴块 SSVEP 闪烁与识别")
    parser.add_argument("--port", default=None, help="串口号；留空时在界面下拉框选择")
    parser.add_argument("--with-monitor", action="store_true",
                        help="在刺激界面中心显示 SSVEP 响应监视器")
    parser.add_argument("--piano", action="store_true",
                        help="启动根据曲谱根音动态设置目标的钢琴块模式")
    parser.add_argument("--piano-beta", action="store_true",
                        help="启动钢琴块 正常模式连续识别模式")
    parser.add_argument("--piano-single-target-random", action="store_true",
                        help="启动七频率随机单目标采集模式")
    parser.add_argument("--piano-calibrate", action="store_true",
                        help="启动频率校准模式（7 键同时呈现，逐槽位试选后整体验收）")
    parser.add_argument("--resume-acquisition", action="store_true",
                        help="（内部用）校准完成后重启进采集，套用最近一次校准结果")
    parser.add_argument("--skip-calibration", action="store_true",
                        help="（内部用）跳过校准直接采集，使用配置文件频率")
    parser.add_argument("--paradigm", choices=("block", "ring", "circles"),
                        default=STIMULUS_PARADIGM,
                        help="视觉刺激范式：block 方块，ring 牛顿环，circles 圆形加八点（默认：%(default)s）")
    args = parser.parse_args(argv)
    monitor_enabled = with_monitor or args.with_monitor
    selected_piano_modes = sum((args.piano, args.piano_beta,
                                args.piano_single_target_random,
                                args.piano_calibrate))
    if selected_piano_modes > 1:
        parser.error("钢琴模式参数只能选择一个")
    if selected_piano_modes and monitor_enabled:
        parser.error("钢琴块模式不能同时启用响应监视器")

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv[:1] + (argv or []))
    piano_enabled = (args.piano or args.piano_beta or
                     args.piano_single_target_random or
                     args.piano_calibrate or not monitor_enabled)
    piano_beta_enabled = args.piano_beta

    # --piano（以及不带模式参数的默认启动）走"先校准、再采集"的同一进程流程；
    # 正常模式/单目标/单独校准/监视器不变。
    no_explicit_mode = not any((args.piano, piano_beta_enabled,
                                args.piano_single_target_random,
                                args.piano_calibrate))
    restart_to_acquisition = bool(args.resume_acquisition or args.skip_calibration)
    piano_flow_enabled = (
        (args.piano or (no_explicit_mode and not monitor_enabled)) and
        not restart_to_acquisition and
        not piano_beta_enabled and
        not args.piano_single_target_random and
        not args.piano_calibrate)
    if piano_flow_enabled:
        window = PianoCalibrationSSVEPApp()
        window.flow_mode = True
    else:
        window = (PianoSSVEPApp() if restart_to_acquisition else
                  PianoCalibrationSSVEPApp() if args.piano_calibrate else
                  PianoSingleTargetRandomSSVEPApp() if args.piano_single_target_random else
                  PianoBetaSSVEPApp() if piano_beta_enabled else
                  PianoSSVEPApp() if piano_enabled else
                  SSVEPMonitorApp() if monitor_enabled else SSVEPApp())
    window.paradigm = args.paradigm
    window._launch_port = args.port
    window._mode_name = ("calibrate" if (args.piano_calibrate or piano_flow_enabled) else
                         "single" if args.piano_single_target_random else
                         "beta" if piano_beta_enabled else "acquire")
    window.initPara(serial_port=args.port, channel=[1, 2, 3, 5, 6, 7])
    initUI(window, with_monitor=monitor_enabled)
    if monitor_enabled:
        window.setup_response_monitor()
    window.initEvent()
    if args.resume_acquisition:
        window._apply_latest_calibration()
    window.show()
    _place_control_window(window)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
