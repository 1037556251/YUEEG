# -*- coding: utf-8 -*-
"""纯 SSVEP 检测：4 个刺激目标，识别后显示频率与相关系数。

界面：4 个闪烁方块（适配 165 Hz 显示器）+ 串口选择 + 结果面板。
流程：点“开始” → 等待数据预热 → 闪烁 4 秒 → 取本轮 EEG 段做 FBCCA
      → 高亮命中的目标，显示频率和分数。
没有拼音输入、词库、语音朗读等逻辑。
"""

import logging
import math
import sys
import threading
import time

import numpy as np
import serial
from PyQt5 import QtCore
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget
from scipy.signal import iirnotch, lfilter, lfilter_zi

from src.FBCCA2 import fbcca_realtime
from src.eeg_protocol import FrameDecoder
from ui.ui import initUI, refresh_serial_ports

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


class Config:
    """纯 SSVEP 检测的运行参数，按设备情况在此调整。"""

    # 串口与下位机二进制协议（帧格式见 src/eeg_protocol.py）
    SERIAL_PORT = "COM7"        # 默认串口；可在界面中切换
    SERIAL_BAUDRATE = 921600
    CHANNEL_COUNT = 8
    # EEG 协议的 CH6–CH8 对应 O1/Oz/O2；识别默认聚焦枕区导联。
    DEFAULT_CHANNEL_MAPPING = (5, 6, 7)

    # 采样与环形缓存
    SAMPLE_RATE = 500
    DATA_LENGTH = 20000
    UPDATE_INTERVAL = 30

    # 信号处理
    NOTCH_FREQ = 50.0
    NOTCH_QUALITY_FACTOR = 30

    # 60 Hz 显示器下使用的四个 FBCCA 刺激候选频率。
    DISPLAY_REFRESH_RATE = 60.0
    TARGET_FREQUENCIES = (6, 6.67, 7.50, 8.57)
    FLASH_RATE = DISPLAY_REFRESH_RATE  # 定时器目标频率；相位按实际经过时间计算
    TRIAL_DURATION = 4.0        # 单轮刺激时长（秒）
    TAIL_SECONDS = 0.14         # 刺激结束后多取的尾部数据，避免截断稳态响应
    SSVEP_LATENCY_SECONDS = 0.14  # 识别片段跳过刺激起始潜伏期
    WARMUP_TIMEOUT = 15.0       # 等待串口数据预热的最长时间（秒）
    USE_SQUARE_WAVE = False     # False=正弦调制，True=方波

class SerialThread(QtCore.QThread):
    data_received = QtCore.pyqtSignal(str)
    error_occurred = QtCore.pyqtSignal(str)
    connection_changed = QtCore.pyqtSignal(bool)

    def __init__(self, com_port, sample_rate=Config.SAMPLE_RATE):
        super().__init__()
        self.com_port = com_port
        self.sample_rate = sample_rate
        self.serial_port = None
        self.running = False

        # 固定大小的环形缓存避免 500Hz 下列表持续扩容和 pop(0) 搬移数据。
        # 写线程只更新一个采样槽，读取线程在锁内复制快照后即可独立处理。
        self._buffer_lock = threading.Lock()
        self._data_ring = np.zeros(
            (Config.DATA_LENGTH, Config.CHANNEL_COUNT), dtype=np.float64
        )
        self.write_index = 0
        self.max_data_length = Config.DATA_LENGTH
        self._buffer_count = 0

        self.zi_notch = [np.zeros(2) for _ in range(Config.CHANNEL_COUNT)]

        # 陷波归一化频率依赖实际采样率，因此使用本次运行的 Fs。
        nyquist = 0.5 * self.sample_rate
        freq = Config.NOTCH_FREQ / nyquist
        self.b_notch, self.a_notch = iirnotch(freq, Config.NOTCH_QUALITY_FACTOR)

        for i in range(Config.CHANNEL_COUNT):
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

    def run(self):
        decoder = FrameDecoder()
        last_tail_errors = 0
        last_nan_inf = 0
        try:
            # 短超时让 stop() 能及时结束阻塞读取。
            self.serial_port = serial.Serial(
                self.com_port, baudrate=Config.SERIAL_BAUDRATE, timeout=0.1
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

                # 帧同步解析统一由 src.eeg_protocol 处理，不依赖一次 read()
                # 恰好返回一整帧；此处只做滤波、入环和统计。
                for ch_data in decoder.feed(chunk):
                    self._update_buffer(ch_data)
                    self._add_stat("valid_frames")

                    # 状态信号仅作心跳提示，限制频率，避免 500Hz 事件挤占 UI 队列。
                    now = time.monotonic()
                    if now - self._last_signal_time >= Config.UPDATE_INTERVAL / 1000.0:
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
        for i in range(Config.CHANNEL_COUNT):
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
            snapshot = np.empty((num, Config.CHANNEL_COUNT), dtype=np.float64)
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

    def __init__(self, eeg_data, channels, frequencies, sample_rate):
        super().__init__()
        # 输入是接收线程环形缓存的快照，复制后与后续采样完全隔离。
        self.eeg_data = np.array(eeg_data, copy=True)
        self.channels = list(channels)
        self.frequencies = list(frequencies)
        self.sample_rate = sample_rate

    def run(self):
        try:
            safe_channels = [
                channel for channel in self.channels
                if 0 <= channel < self.eeg_data.shape[0]
            ]
            if not safe_channels:
                safe_channels = list(
                    range(min(Config.CHANNEL_COUNT, self.eeg_data.shape[0]))
                )
            selected_data = self.eeg_data[safe_channels, :]
            index, score = fbcca_realtime(
                selected_data,
                self.frequencies,
                self.sample_rate,
                num_harms=4,
                num_fbs=4,
            )
            self.result_ready.emit({
                "index": index,
                "score": score,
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

        self._blink_worker = None
        self._processing_blink = False
        self._waiting_for_data = False
        self._warmup_required_samples = 0
        self._warmup_deadline = 0.0

        self._trial_start_index = None
        self._blink_started_ns = 0

        self.timer = QTimer()
        self.timer.setTimerType(Qt.PreciseTimer)
        self.count = 0

        self.key_fre = []       # [[f0, f1, f2, f3]]
        self.key_phr = []       # [[phase0, phase1, phase2, phase3]]
        self.buttons = []
        self.history = []

        self._frequencies = list(Config.TARGET_FREQUENCIES)
        self._channel = list(Config.DEFAULT_CHANNEL_MAPPING)
        self.orgFs = Config.SAMPLE_RATE
        self.tlen = Config.TRIAL_DURATION

    # ---------------- 参数 ----------------

    def target_frequencies(self):
        """界面上 4 个方块对应的频率。"""
        return list(self._frequencies)

    def initPara(self, serial_port=None, Fs=Config.SAMPLE_RATE,
                 tlen=Config.TRIAL_DURATION, channel=None):
        """校验并写入本轮实验参数。"""
        if Fs < 250:
            raise ValueError("在线采集采样率必须不低于 250 Hz")
        if not 0.5 <= tlen <= 30:
            raise ValueError("刺激时长应在 0.5 到 30 秒之间")

        self.orgFs = int(Fs)
        self.tlen = float(tlen)
        self._channel = list(channel if channel else Config.DEFAULT_CHANNEL_MAPPING)
        if len(set(self._channel)) != len(self._channel) or any(
            not isinstance(item, int) or item < 0 or item >= Config.CHANNEL_COUNT
            for item in self._channel
        ):
            raise ValueError("通道必须是 0 到 7 之间不重复的整数")

        self._frequencies = list(Config.TARGET_FREQUENCIES)
        target_count = len(self._frequencies)
        if target_count != 4:
            raise ValueError("当前版本固定为 4 个刺激目标")

        # key_fre / key_phr 按旧布局保留二维结构，便于逐目标取相位。
        self.key_fre = [self._frequencies]
        self.key_phr = [[(index * 0.5) % 1.0 for index in range(target_count)]]

        self._serial_port_name = serial_port or Config.SERIAL_PORT
        logging.info("刺激频率：%s，单轮时长 %.1fs，Fs=%d",
                     self._frequencies, self.tlen, self.orgFs)

    def initEvent(self):
        """绑定定时器与按钮事件。"""
        interval = max(1, int(round(1000.0 / Config.FLASH_RATE)))
        self.timer.setInterval(interval)
        self.timer.timeout.connect(self.onTimerOut)
        self.buttonAbove.clicked.connect(self._on_start_clicked)

        if self._serial_port_name:
            self._connect_serial(self._serial_port_name)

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
        self._warmup_deadline = time.monotonic() + Config.WARMUP_TIMEOUT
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
                    Config.WARMUP_TIMEOUT, available, self._warmup_required_samples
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
        if Config.USE_SQUARE_WAVE:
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
            int(Config.TAIL_SECONDS * 1000),
            lambda: self._launch_blink_processing(frequencies),
        )

    def _launch_blink_processing(self, frequencies):
        try:
            if self.serial_thread is None or not self.serial_thread.isRunning():
                raise RuntimeError("串口线程未运行，无法读取本轮 EEG 数据")

            latency_samples = int(round(self.orgFs * Config.SSVEP_LATENCY_SECONDS))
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
            worker = BlinkProcessingWorker(
                eeg_data, self._channel, frequencies, self.orgFs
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
        frequencies = result["frequencies"]
        if not 0 <= index < len(frequencies):
            self._show_result_error("识别返回了无效目标索引：{}".format(index))
            return

        frequency = frequencies[index]
        self.labelFreq.setText("{:.2f} Hz".format(frequency))
        self.labelScore.setText(
            "目标 F{} · FBCCA 分数 {:.3f}".format(index + 1, score)
        )

        self.history.insert(
            0, "F{} {:.2f}Hz ({:.2f})".format(index + 1, frequency, score)
        )
        self.history = self.history[:8]
        self.labelHistory.setText("历史：" + "  →  ".join(self.history))

        for position, button in enumerate(self.buttons):
            button.changeColor("#E8B04B" if position == index else "white")

        logging.info("识别结果：F%d %.2fHz 分数 %.4f", index + 1, frequency, score)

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
        self.buttonAbove.setText("下一轮")

    # ---------------- 收尾 ----------------

    def closeEvent(self, event):
        self.timer.stop()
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
        elif event.key() == Qt.Key_Space:
            self._on_start_clicked()
        else:
            super().keyPressEvent(event)


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)

    app = QApplication(sys.argv)
    window = SSVEPApp()
    window.initPara()
    initUI(window)
    window.initEvent()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
