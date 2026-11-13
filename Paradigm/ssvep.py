# -*- coding: utf-8 -*-
"""纯 SSVEP 检测：4 个刺激目标，识别后显示频率与相关系数。

界面：4 个闪烁方块（显示刷新率由配置指定）+ 串口选择 + 结果面板。
流程：点“开始” → 等待数据预热 → 闪烁 4 秒 → 取本轮 EEG 段做 FBCCA
      → 高亮命中的目标，显示频率和分数。
没有拼音输入、词库、语音朗读等逻辑。
"""

import argparse
import logging
import math
import sys
import threading
import time

import numpy as np
import serial
from PyQt5 import QtCore
from PyQt5.QtCore import Qt, QTimer, QRectF
from PyQt5.QtGui import QColor, QPainter, QKeySequence
from PyQt5.QtWidgets import QApplication, QMessageBox, QShortcut, QVBoxLayout, QWidget
from scipy.signal import iirnotch, lfilter, lfilter_zi

from src.FBCCA2 import fbcca_realtime
from core import FrameDecoder
from config import (
    BAUD_RATE, CHANNEL_COUNT, DEFAULT_PORT, SAMPLE_RATE,
    SSVEP_DATA_LENGTH, SSVEP_DEFAULT_CHANNEL_MAPPING,
    SSVEP_DISPLAY_REFRESH_RATE_HZ, SSVEP_LATENCY_SECONDS,
    SSVEP_NOTCH_FREQ_HZ, SSVEP_NOTCH_QUALITY_FACTOR,
    SSVEP_TARGET_FREQUENCIES_HZ, SSVEP_TAIL_SECONDS,
    SSVEP_TRIAL_DURATION_SECONDS, SSVEP_UPDATE_INTERVAL_MS,
    SSVEP_USE_SQUARE_WAVE, SSVEP_WARMUP_TIMEOUT_SECONDS,
    LEADOFF_CURRENT_PEAK_A, IMPEDANCE_ACTIVE_CHANNEL_INDICES,
)
from ui.ui import initUI, refresh_serial_ports

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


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
        self._write_lock = threading.Lock()

        # 固定大小的环形缓存避免 500Hz 下列表持续扩容和 pop(0) 搬移数据。
        # 写线程只更新一个采样槽，读取线程在锁内复制快照后即可独立处理。
        self._buffer_lock = threading.Lock()
        self._data_ring = np.zeros(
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

        for i in range(CHANNEL_COUNT):
            self.zi_notch[i] = lfilter_zi(self.b_notch, self.a_notch)
        self._last_signal_time = 0.0
        self.invalid_frame_count = 0

        # 独立统计锁：串口线程累加计数，UI 线程通过 stats_snapshot() 安全读取。
        self._stats_lock = threading.Lock()
        self.rx_bytes_total = 0
        self.valid_frames = 0
        self.tail_error_frames = 0
        self.nan_inf_frames = 0

    def _add_stat(self, name, amount=1):
        with self._stats_lock:
            setattr(self, name, getattr(self, name) + amount)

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
            logging.error("串口 %s 打开或通信失败：%s", self.com_port, error)
            if self.running:
                self.error_occurred.emit("串口 {} 打开或通信失败：{}".format(self.com_port, error))
        except Exception as error:
            logging.exception("串口接收线程异常")
            if self.running:
                self.error_occurred.emit("串口 {} 连接或接收失败：{}".format(self.com_port, error))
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
            filtered_values.append(filtered_value[0])

        # O(1) 环形写入；每次覆盖最旧采样，不移动其余缓存内容。
        with self._buffer_lock:
            slot = self.write_index % self.max_data_length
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
            snapshot[:first_count] = self._data_ring[start_slot:start_slot + first_count]
            remaining = num - first_count
            if remaining:
                snapshot[first_count:] = self._data_ring[:remaining]

        return snapshot.T

    def stop(self):
        self.running = False
        if self.isRunning():
            self.wait(5000)
        return not self.isRunning()


class BlinkProcessingWorker(QtCore.QThread):
    """后台执行一轮 FBCCA，结果通过信号回到 UI 线程。"""

    result_ready = QtCore.pyqtSignal(object)

    def __init__(self, eeg_data, channels, frequencies, sample_rate, use_svm=False):
        super().__init__()
        # 输入是接收线程环形缓存的快照，复制后与后续采样完全隔离。
        self.eeg_data = np.array(eeg_data, copy=True)
        self.channels = list(channels)
        self.frequencies = list(frequencies)
        self.sample_rate = sample_rate
        self.use_svm = bool(use_svm)

    def run(self):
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
            else:
                index, score = fbcca_realtime(
                    selected_data,
                    self.frequencies,
                    self.sample_rate,
                    num_harms=4,
                    num_fbs=4,
                )
                method = "FBCCA"
            self.result_ready.emit({
                "index": index,
                "score": score,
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

        self._blink_worker = None
        self._processing_blink = False
        self._waiting_for_data = False
        self._warmup_required_samples = 0
        self._warmup_deadline = 0.0
        self._impedance_mode = False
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
        self._channel = list(SSVEP_DEFAULT_CHANNEL_MAPPING)
        self.orgFs = SAMPLE_RATE
        self.tlen = SSVEP_TRIAL_DURATION_SECONDS

    # ---------------- 参数 ----------------

    def target_frequencies(self):
        """界面上 4 个方块对应的频率。"""
        return list(self._frequencies)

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

        self._frequencies = list(SSVEP_TARGET_FREQUENCIES_HZ)
        target_count = len(self._frequencies)
        if target_count != 4:
            raise ValueError("当前版本固定为 4 个刺激目标")

        # key_fre / key_phr 按旧布局保留二维结构，便于逐目标取相位。
        self.key_fre = [self._frequencies]
        self.key_phr = [[(index * 0.5) % 1.0 for index in range(target_count)]]

        self._serial_port_name = serial_port or DEFAULT_PORT
        logging.info("刺激频率：%s，单轮时长 %.1fs，Fs=%d",
                     self._frequencies, self.tlen, self.orgFs)

    def initEvent(self):
        """绑定定时器与按钮事件。"""
        interval = max(1, int(round(1000.0 / SSVEP_DISPLAY_REFRESH_RATE_HZ)))
        self.timer.setInterval(interval)
        self.timer.timeout.connect(self.onTimerOut)
        self.buttonAbove.clicked.connect(self._on_start_clicked)
        self._space_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._space_shortcut.setContext(Qt.WindowShortcut)
        self._space_shortcut.activated.connect(self._on_start_clicked)
        self.buttonMode.clicked.connect(self._toggle_classifier_mode)
        self.buttonTraining.clicked.connect(self._toggle_training_capture)
        self.buttonImpedance.clicked.connect(self._toggle_impedance_observation)

        if self._serial_port_name:
            self._connect_serial(self._serial_port_name)

    def _toggle_classifier_mode(self, enabled):
        self._svm_mode = bool(enabled)
        self.buttonMode.setText(
            "识别模式：FBCCA-SVM" if self._svm_mode else "识别模式：FBCCA MAX"
        )
        if self._svm_mode:
            self.labelScore.setText("SVM 模式：需预先训练并保存模型")
        elif not self.timer.isActive() and not self._processing_blink:
            self.labelScore.setText("等待采集")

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

    def _toggle_impedance_observation(self):
        """切换 ADS1299 阻抗激励模式，并每秒更新全部通道的阻抗估算。"""
        if self.timer.isActive() or self._waiting_for_data or self._processing_blink:
            QMessageBox.information(self, "当前正在进行实验", "请在闪烁试次结束后再切换阻抗观察。")
            return
        thread = self.serial_thread
        if thread is None or not thread.isRunning():
            QMessageBox.warning(self, "串口未连接", "请先连接 EEG 设备，再开启阻抗观察。")
            return
        try:
            if not self._impedance_mode:
                thread.send_mode(b"2")
                self._impedance_mode = True
                self.buttonImpedance.setText("停止阻抗")
                self.labelImpedance.setText("阻抗测量启动中…")
                self._impedance_timer.start()
            else:
                self._stop_impedance_observation()
        except Exception as error:
            QMessageBox.warning(self, "阻抗模式切换失败", str(error))

    def _stop_impedance_observation(self):
        self._impedance_timer.stop()
        thread = self.serial_thread
        if thread is not None and thread.isRunning():
            thread.send_mode(b"1")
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

    def _start_warmup(self):
        """等待环形缓存积累足够一轮刺激的数据。"""
        self._waiting_for_data = True
        self._warmup_required_samples = int(self.orgFs * (self.tlen + 0.5))
        self._warmup_deadline = time.monotonic() + SSVEP_WARMUP_TIMEOUT_SECONDS
        self.buttonAbove.setEnabled(False)
        self.buttonAbove.setText("准备中…")
        QTimer.singleShot(50, self._poll_serial_warmup)

    def _poll_serial_warmup(self):
        if not self._waiting_for_data:
            return
        if (self.serial_thread is None or not self.serial_thread.isRunning()
                or not self._serial_connected):
            self._cancel_warmup("设备未就绪或数据流已断开，请检查下位机和串口连接。")
            return

        available = self.serial_thread.available_samples
        if available >= self._warmup_required_samples:
            self._waiting_for_data = False
            self.buttonAbove.setEnabled(True)
            self._begin_blink_timer()
            return

        if time.monotonic() >= self._warmup_deadline:
            self._cancel_warmup(
                "等待 {:.0f} 秒后仍只有 {}/{} 个有效点。".format(
                    SSVEP_WARMUP_TIMEOUT_SECONDS, available, self._warmup_required_samples
                )
            )
            return

        self.labelStatus.setText(
            "数据预热 {}/{}".format(available, self._warmup_required_samples)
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
        self.timer.start()
        logging.info("开始闪烁：%s", self.key_fre)

    def _stop_blink(self):
        """中途停止：只停定时器，不触发识别。"""
        self.timer.stop()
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
        if self.count == 1:
            self._blink_started_ns = time.perf_counter_ns()
            if self.serial_thread is not None:
                self._trial_start_index = self.serial_thread.get_write_index()

        # 用单调时钟计算相位，避免定时器延迟累积成刺激频率漂移。
        x = (time.perf_counter_ns() - self._blink_started_ns) / 1e9
        for index in range(len(self.key_fre[0])):
            self.buttons[index].changeColor(self.calculate_color(x, index))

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
        if self._processing_blink:
            return

        elapsed_ms = (time.perf_counter_ns() - self._blink_started_ns) / 1e6
        logging.info(
            "闪烁结束：目标 %.3fs，实测 %.1fms（含调度开销）", self.tlen, elapsed_ms
        )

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
        self.labelFreq.setText("{:.2f} Hz".format(frequency))
        self.labelScore.setText(
            "目标 F{} · {} {} {:.3f}".format(
                index + 1, method,
                "置信度" if method == "RBF-SVM" else "分数", score,
            )
        )

        self.history.insert(
            0, "F{} {:.2f}Hz [{} {:.2f}]".format(index + 1, frequency, method, score)
        )
        self.history = self.history[:8]
        self.labelHistory.setText("历史：" + "  →  ".join(self.history))

        for position, button in enumerate(self.buttons):
            button.changeColor("#E8B04B" if position == index else "white")

        logging.info("识别结果：%s F%d %.2fHz 分数 %.4f", method, index + 1, frequency, score)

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


def main(argv=None, with_monitor=False):
    parser = argparse.ArgumentParser(description="YuEEG SSVEP 闪烁与识别")
    parser.add_argument("--port", default=None, help="串口号；留空时在界面下拉框选择")
    parser.add_argument("--with-monitor", action="store_true",
                        help="在刺激界面中心显示 SSVEP 响应监视器")
    args = parser.parse_args(argv)
    monitor_enabled = with_monitor or args.with_monitor

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv[:1] + (argv or []))
    window = SSVEPMonitorApp() if monitor_enabled else SSVEPApp()
    window.initPara(serial_port=args.port, channel=[1, 2, 3, 5, 6, 7])
    initUI(window, with_monitor=monitor_enabled)
    if monitor_enabled:
        window.setup_response_monitor()
    window.initEvent()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())




