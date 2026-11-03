# -*- coding: utf-8 -*-

'''库文件'''
import math
import os
import random
import sys
import time
import datetime
import logging
import threading
from loguru import logger
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
import numpy as np
from pyqtgraph import PlotWidget, mkPen
from qfluentwidgets import *
from qfluentwidgets import FluentIcon as FIF
from collections import deque
from scipy.signal import iirnotch, lfilter, welch

logging.basicConfig(level=logging.INFO)  # logging.INFO
import re

'''辅助功能'''
from ui.ui import initUI
# from chat_ui import *
from src.FBCCA2 import fbcca_realtime
from src.tts import TTS
from src.paths import resource_path, user_data_dir

import numpy as np
from collections import deque
from PyQt5 import QtWidgets, QtCore
import serial
import serial.tools.list_ports
from scipy.signal import butter, lfilter, lfilter_zi

class Config:
    """运行参数的集中默认值；可按设备或实验需要在此处调整。"""

    # 串口与下位机二进制协议
    SERIAL_PORT = None  # 默认由配置界面选择，不绑定特定设备端口
    SERIAL_BAUDRATE = 921600
    PACKET_HEADER = b"\xAA\x55"
    PACKET_TAIL = 0x5A
    CHANNEL_COUNT = 8
    PACKET_SIZE = len(PACKET_HEADER) + CHANNEL_COUNT * 4 + 1
    DEFAULT_CHANNEL_MAPPING = tuple(range(CHANNEL_COUNT))

    # 采样和数据缓冲
    SAMPLE_RATE = 500
    DATA_LENGTH = 20000
    PLOT_LENGTH = 750
    FFT_LENGTH = 1000
    UPDATE_INTERVAL = 30

    # 信号处理
    FILTER_CUTOFF = 45
    NOTCH_FREQ = 50.0
    NOTCH_QUALITY_FACTOR = 30

    # 实验默认参数
    FLASH_RATE = 100
    ROWS = 8
    COLS = 5
    START_FREQUENCY = 15
    END_FREQUENCY = 8
    FREQUENCY_SPACING = 0.2
    TRIAL_DURATION = 4
    TEETH_THRESHOLD = 41
    BUTTON_NAMES = (
        "1", "2", "3", "4", "5", "6", "7", "展开",
        "Q", "W", "E", "R", "T", "Y", "U", "I",
        "O", "P", "A", "S", "D", "F", "G", "H",
        "J", "K", "L", "Z", "X", "C", "V", "B",
        "N", "M", "，", "。", "_", "确认", "语音", "退格",
    )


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
        import struct
        try:
            # 短超时让 stop() 能及时结束阻塞读取。
            self.serial_port = serial.Serial(
                self.com_port, baudrate=Config.SERIAL_BAUDRATE, timeout=0.1
            )
            self.serial_port.write(b'1')  # 发送模式1启动指令给下位机
            self.serial_port.reset_input_buffer()  # 清空启动时的冗余字符串
            self.connection_changed.emit(True)
            rx_buffer = bytearray()

            while self.running:
                available = self.serial_port.in_waiting
                chunk = self.serial_port.read(available if available > 0 else 1)
                if not chunk:
                    continue
                self._add_stat("rx_bytes_total", len(chunk))
                rx_buffer.extend(chunk)

                # 缓冲区按帧同步解析，不依赖一次 read() 恰好返回一整帧。
                while self.running:
                    header_index = rx_buffer.find(Config.PACKET_HEADER)
                    if header_index < 0:
                        # 保留末尾的 AA，它可能是被拆开的包头首字节。
                        if rx_buffer and rx_buffer[-1] == Config.PACKET_HEADER[0]:
                            rx_buffer[:] = rx_buffer[-1:]
                        else:
                            rx_buffer.clear()
                        break

                    if header_index:
                        del rx_buffer[:header_index]
                    if len(rx_buffer) < Config.PACKET_SIZE:
                        break

                    packet = rx_buffer[:Config.PACKET_SIZE]
                    if packet[-1] != Config.PACKET_TAIL:
                        # 错位或损坏时逐字节滑动，继续查找下一个包头。
                        self._add_stat("tail_error_frames")
                        del rx_buffer[0]
                        continue

                    payload = packet[len(Config.PACKET_HEADER):-1]
                    ch_data = struct.unpack(f"<{Config.CHANNEL_COUNT}f", payload)
                    del rx_buffer[:Config.PACKET_SIZE]
                    if not np.isfinite(ch_data).all():
                        self._add_stat("nan_inf_frames")
                        self.invalid_frame_count += 1
                        if self.invalid_frame_count % 100 == 1:
                            logging.warning("收到非有限 EEG 浮点值，累计坏帧：%d", self.invalid_frame_count)
                        continue
                    self._update_buffer(ch_data)
                    self._add_stat("valid_frames")

                    # 状态信号仅作心跳提示，限制频率，避免 500Hz 事件挤占 UI 队列。
                    now = time.monotonic()
                    if now - self._last_signal_time >= Config.UPDATE_INTERVAL / 1000.0:
                        self.data_received.emit("Data OK")
                        self._last_signal_time = now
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

    def _snapshot_recent(self, num, pad=True):
        """复制最近数据的时间顺序快照，结果形状为 (通道数, 实际点数)。"""
        num = max(0, int(num))
        if num == 0:
            return np.zeros((Config.CHANNEL_COUNT, 0), dtype=np.float64)

        with self._buffer_lock:
            available = min(num, self._buffer_count)
            end_index = self.write_index
            start_index = end_index - available
            start_slot = start_index % self.max_data_length
            first_count = min(available, self.max_data_length - start_slot)
            snapshot = np.empty((available, Config.CHANNEL_COUNT), dtype=np.float64)
            if first_count:
                snapshot[:first_count] = self._data_ring[start_slot:start_slot + first_count]
            remaining = available - first_count
            if remaining:
                snapshot[first_count:] = self._data_ring[:remaining]

        # 算法接口在数据不足 num 点时沿用旧行为，在前面补零；绘图不补零。
        if pad and available < num:
            padded = np.zeros((num, Config.CHANNEL_COUNT), dtype=np.float64)
            padded[num - available:] = snapshot
            snapshot = padded
        return snapshot.T

    def get_plot_data(self, length=Config.PLOT_LENGTH):
        length = max(0, int(length))
        data = self._snapshot_recent(length, pad=False)
        # x 轴沿用原接口的窗口相对采样序号。
        return np.arange(data.shape[1]), data

    def get_fft_data(self):
        return self.get_plot_data(Config.FFT_LENGTH)

    # 【修改点3】防止没有数据时算法崩溃
    def get_last_data(self, num, pad=True):
        """获取最新的num个点数据，返回形状为(8, num)的ndarray"""
        return self._snapshot_recent(num, pad=pad)

    # 【修改点4】原代码缺少这个函数，会导致咬牙检测崩溃，这里补充上
    def get_latest_data(self, num, pad=True):
        return self.get_last_data(num, pad=pad)

    def stop(self):
        self.running = False
        if self.isRunning():
            self.wait(5000)
        return not self.isRunning()



class BlinkProcessingWorker(QtCore.QThread):
    """在后台保存一轮 EEG 数据并执行 FBCCA，避免占用 Qt 主线程。"""

    result_ready = QtCore.pyqtSignal(object)

    def __init__(self, eeg_data, channels, frequencies, sample_rate,
                 run_fbcca, data_path, autocomplete):
        super().__init__()
        # 输入数据是接收线程环形缓存的快照，复制后与后续采样完全隔离。
        self.eeg_data = None if eeg_data is None else np.array(eeg_data, copy=True)
        self.channels = list(channels)
        self.frequencies = list(frequencies)
        self.sample_rate = sample_rate
        self.run_fbcca = run_fbcca
        self.data_path = data_path
        self.autocomplete = autocomplete

    def run(self):
        warnings = []

        # 持久化错误不能阻止本轮核心识别。
        if self.eeg_data is not None and self.data_path:
            try:
                parent_dir = os.path.dirname(self.data_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                np.save(self.data_path, self.eeg_data)
            except Exception as error:
                logging.exception("保存本轮 EEG 数据失败")
                warnings.append("EEG 数据保存失败：{}".format(error))

        if self.autocomplete is not None:
            try:
                # 词库当前只在初始化时加载，持久化移到后台以免阻塞 UI。
                self.autocomplete.save(str(user_data_dir() / "autocomplete_data.pkl"))
            except Exception as error:
                logging.exception("保存输入法词库失败")
                warnings.append("输入法词库保存失败：{}".format(error))

        if not self.run_fbcca:
            self.result_ready.emit({"result": None, "score": None, "warnings": warnings})
            return

        try:
            if self.eeg_data is None:
                raise RuntimeError("算法识别已启用，但在线 EEG 数据不可用")

            safe_channels = [
                channel for channel in self.channels
                if 0 <= channel < self.eeg_data.shape[0]
            ]
            if not safe_channels:
                safe_channels = list(range(min(Config.CHANNEL_COUNT, self.eeg_data.shape[0])))

            selected_data = self.eeg_data[safe_channels, :]
            result, score = fbcca_realtime(
                selected_data,
                self.frequencies,
                self.sample_rate,
                num_harms=4,
                num_fbs=4,
            )
        except Exception as error:
            logging.exception("闪烁结束后的数据处理失败")
            self.result_ready.emit({"error": str(error), "warnings": warnings})
            return

        self.result_ready.emit({"result": result, "score": score, "warnings": warnings})


class TTSWorker(QtCore.QThread):
    """将联网语音合成和音频播放移出 UI 线程。"""

    failed = QtCore.pyqtSignal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text

    def run(self):
        try:
            TTS(TEXT=self.text, cancel_check=self.isInterruptionRequested)
        except InterruptedError:
            # 关闭窗口时主动取消播放，不作为错误提示。
            pass
        except Exception as error:
            logging.exception("语音合成或播放失败")
            self.failed.emit(str(error))


class AutocompleteLoaderWorker(QtCore.QThread):
    """Load NLP resources and build the word-frequency cache off the UI thread."""

    loaded = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, cache_path):
        super().__init__()
        self.cache_path = str(cache_path)

    def run(self):
        try:
            # Import here as well: NLTK/Janome/KoNLPy imports should not delay UI startup.
            from Multi_Language import MultiLangAutoComplete
            cache_path = self.cache_path
            if not os.path.isfile(cache_path):
                bundled_cache = resource_path("autocomplete_data.pkl")
                if bundled_cache.is_file():
                    cache_path = str(bundled_cache)
            autocomplete = MultiLangAutoComplete(
                cache_path, cancel_check=self.isInterruptionRequested
            )
            if not self.isInterruptionRequested():
                try:
                    autocomplete.save(self.cache_path)
                except OSError:
                    logging.exception("写入多语言词库缓存失败")
                self.loaded.emit(autocomplete)
        except InterruptedError:
            logging.info("多语言词库加载已取消")
        except Exception as error:
            logging.exception("初始化多语言词库失败")
            self.failed.emit(str(error))


class SSVEPApp(QWidget):
    def __init__(self):
        super().__init__()
        self.serial_thread = None
        self._serial_port_name = None
        self._serial_connected = False
        self._blink_worker = None
        self._tts_worker = None
        self._autocomplete_worker = None
        self.auto_complete = None
        self._processing_blink = False
        self._waiting_for_data = False
        self._warmup_required_samples = 0
        self._warmup_deadline = 0.0
        self._warmup_button_text = ""
        self._trial_start_index = None
        self._trial_serial_stats_start = None
        self._trial_serial_stats_start_time = None
        self.timer = QTimer()  # 定时器
        self.timer2 = QTimer()
        self.sta = 0
        self.end = 0
        self.beg = 0
        self.previous_psd = 0
        self.sum = 0  # 计时总误差
        self.key_fre = []  # 按钮频率
        self.key_phr = []  # 按钮相位
        self.buttons = []
        self.count = 0  # 计数器
        self.result = 0
        self.res_list = []  # 输入序列
        self.py2hz_list = []  # 备选按钮文本显示
        self.teeth_cnt = 0
        self.tri_count = 0
        # 设置显示在哪块屏幕
        # desktop = QApplication.desktop()
        # self.setGeometry(desktop.screenGeometry(1))
        self.tp7_th = -99999
        self.pinyin_mod = 'english'
        self.inputText = ""
        self.inputCount = 0
        self.all_pinyin_list = ['min', 'suan', 'deng', 'chui', 'kun', 'me', 'nie', 'zhong', 'bai', 'zha', 'dian', 'pi',
                                'nuan', 'ne', 'hong', 'can', 'yang', 'chun', 'fiao', 'qian', 'lei', 'na', 'lao', 'yi',
                                'zhu', 'weng', 'zun', 'ai', 'zhi', 'san', 'jiang', 'shun', 'cai', 'cun', 'tie', 'yong',
                                'lv', 'zhou', 'chuan', 'mian', 'peng', 'zhuo', 'cou', 'suo', 'dai', 'er', 'mei', 'xin',
                                'xian', 'kua', 'pao', 'ge', 'ru', 'jie', 'gou', 'rang', 'null', 'dou', 'sang', 'su',
                                'mu', 'long', 'gong', 'zuo', 'hai', 'fa', 'lo', 'kuai', 'pian', 'heng', 'jiong', 'guai',
                                'diu', 'shao', 'qun', 'bi', 'chen', 'shuo', 'tun', 'chi', 'bian', 'chai', 'xiao',
                                'duan', 'fou', 'tu', 'gan', 'tiao', 'diao', 'pei', 'shuang', 'cen', 'chou', 'lai', 'an',
                                'te', 'ri', 'fang', 'zeng', 'ti', 'cha', 'bu', 'ying', 'nou', 'wei', 'zai', 'pen',
                                'zong', 'pa', 'liao', 'gao', 'reng', 'xiang', 're', 'ni', 'guo', 'dia', 'hu', 'yin',
                                'kai', 'ruan', 'ming', 'sou', 'lin', 'wai', 'bin', 'zi', 'nian', 'hua', 'nai', 'ang',
                                'qiao', 'geng', 'song', 'mie', 'jun', 'tuan', 'dun', 'fu', 'kang', 'pu', 'zhang',
                                'bang', 'zhuang', 'de', 'shuan', 'cui', 'en', 'qve', 'pai', 'dang', 'shi', 'men', 'liu',
                                'nuo', 'dei', 'zhao', 'ran', 'huang', 'ken', 'nen', 'she', 'ju', 'ren', 'ma', 'qiong',
                                'ruo', 'bao', 'zei', 'pou', 'nu', 'shang', 'fei', 'ke', 'cheng', 'o', 'dan', 'lou',
                                'zui', 'gui', 'cao', 'piao', 'ka', 'qia', 'cong', 'bing', 'zhai', 'bei', 'gun', 'tang',
                                'kui', 'che', 'miao', 'za', 'keng', 'lan', 'xie', 'le', 'pang', 'chuo', 'chan', 'niu',
                                'shan', 'zao', 'tuo', 'ji', 'ca', 'mao', 'shen', 'hen', 'ci', 'zuan', 'ei', 'nong',
                                'tong', 'zen', 'du', 'sa', 'mi', 'ye', 'tan', 'hao', 'tao', 'ya', 'shou', 'jing',
                                'guan', 'miu', 'ga', 'ping', 'a', 'dong', 'cuo', 'sheng', 'zhen', 'beng', 'mo', 'zhuan',
                                'wang', 'mai', 'chong', 'zhuai', 'lun', 'wo', 'run', 'tai', 'qing', 'rong', 'xve',
                                'rou', 'ku', 'kou', 'ha', 'fan', 'hou', 'teng', 'bie', 'sun', 'den', 'kuang', 'lve',
                                'ou', 'ding', 'gen', 'da', 'quan', 'luan', 'nei', 'po', 'duo', 'qie', 'qiang', 'yan',
                                'shu', 'zhan', 'jiao', 'bo', 'li', 'xi', 'he', 'zan', 'nun', 'shai', 'ting', 'chuang',
                                'chua', 'huo', 'hei', 'luo', 'ce', 'yve', 'xiu', 'zhua', 'jin', 'dui', 'cu', 'juan',
                                'xia', 'jve', 'fo', 'shua', 'wu', 'lie', 'ze', 'la', 'kan', 'shuai', 'chang', 'liang',
                                'seng', 'zang', 'kong', 'qin', 'nan', 'gai', 'gu', 'hui', 'zhui', 'sen', 'ta', 'pie',
                                'tou', 'ling', 'neng', 'se', 'hang', 'chu', 'chuai', 'ban', 'man', 'gua', 'mou',
                                'guang', 'chao', 'qiu', 'leng', 'xing', 'gei', 'nao', 'shui', 'dao', 'cuan', 'yu', 'xu',
                                'fen', 'zheng', 'biao', 'niao', 'xun', 'lang', 'nin', 'lia', 'ao', 'die', 'jia', 'rui',
                                'han', 'qi', 'zhun', 'mang', 'feng', 'kao', 'sui', 'si', 'hun', 'sai', 'nve', 'niang',
                                'lu', 'zu', 'tian', 'di', 'jian', 'lian', 'xiong', 'yo', 'shei', 'ning', 'yuan', 'e',
                                'ba', 'yun', 'jiu', 'rao', 'tui', 'zhei', 'sao', 'kuan', 'wa', 'nang', 'pan', 'zou',
                                'wen', 'yao', 'huai', 'gang', 'wan', 'meng', 'ben', 'xuan', 'huan', 'nv', 'pin', 'ceng',
                                'cang', 'kei', 'qu', 'zhe', 'sha', 'you', 'kuo']

        # 词库加载和语料构建在后台执行，避免阻塞启动界面。
        self._autocomplete_worker = AutocompleteLoaderWorker(
            user_data_dir() / "autocomplete_data.pkl"
        )
        self._autocomplete_worker.loaded.connect(self._on_autocomplete_loaded)
        self._autocomplete_worker.failed.connect(self._on_autocomplete_failed)
        self._autocomplete_worker.finished.connect(self._on_autocomplete_worker_finished)
        self._autocomplete_worker.start()

    def _on_autocomplete_loaded(self, autocomplete):
        self.auto_complete = autocomplete
        logging.info("多语言输入词库已加载")
        if autocomplete.cn is None and self.pinyin_mod == "chinese" and self.isVisible():
            QMessageBox.warning(
                self,
                "中文输入法不可用",
                "未能加载中文输入法动态库；其他语言和 EEG 识别仍可使用。",
            )

    def _on_autocomplete_failed(self, message):
        logging.error("多语言输入词库不可用：%s", message)
        if self.isVisible():
            QMessageBox.warning(self, "输入法不可用", message)

    def _on_autocomplete_worker_finished(self):
        worker = self._autocomplete_worker
        self._autocomplete_worker = None
        if worker is not None:
            worker.deleteLater()

    # 参数更新
    def initPara(self, Fs=Config.SAMPLE_RATE, fsc_flag=False, rec_flag=True, cal_flag=True, pinyin_mod='chinese',
                 my_wave=0,
                 fre=Config.FLASH_RATE, rows=Config.ROWS, cols=Config.COLS,
                 sta_fre=Config.START_FREQUENCY, end_fre=Config.END_FREQUENCY,
                 v_space=Config.FREQUENCY_SPACING, tlen=Config.TRIAL_DURATION,
                 teeth=Config.TEETH_THRESHOLD,
                 channel=Config.DEFAULT_CHANNEL_MAPPING,
                 buttonNames=Config.BUTTON_NAMES, serial_port=None):
        """
        #########################
            SSVEP配置
        #########################
        """
        if Fs <= 0 or fre <= 0 or rows <= 0 or cols <= 0 or tlen <= 0:
            raise ValueError("采样率、刷新率、行列数和闪烁时长必须大于 0")
        if cal_flag and not rec_flag:
            raise ValueError("启用算法分析时必须同时启用在线 EEG 数据")
        if rec_flag and Fs < 250:
            raise ValueError("在线采集采样率必须不低于 250 Hz")
        if len(set(channel)) != len(channel) or any(
            not isinstance(item, int) or item < 0 or item >= Config.CHANNEL_COUNT
            for item in channel
        ):
            raise ValueError("通道必须是 0 到 7 之间不重复的整数")

        self.orgFs = Fs  # 采样采样率
        self.fsc_flag = fsc_flag  # 是否全屏
        self.rec_flag = rec_flag  # 是否接受在线数据
        self.cal_flag = cal_flag  # 是否使用算法分析
        self.wave = my_wave  # 1为方波，0为sin波形
        self.fre = fre
        self.rows, self.cols = rows, cols
        self.sta_fre = sta_fre
        self.end_fre = end_fre
        self.v_space = v_space
        self.tlen = tlen
        self.teeth = teeth
        self.channel = list(channel)
        self.buttonNames = list(buttonNames)
        self.pinyin_mod = pinyin_mod
        '''
        #########################
            在线接收配置
        #########################
        '''
        print(f"【调试信息】当前接收数据状态 rec_flag = {self.rec_flag}")
        if self.rec_flag:
            com_port = self.detect_com_port(serial_port)
            print(f"【调试信息】找到串口: {com_port}")
            if not com_port:
                raise ValueError("检测到多个或没有可用串口，请在配置界面明确选择设备。")

            self._serial_port_name = com_port
            self._start_serial_thread(com_port)
            print(f"====== 串口线程已启动，连接端口: {com_port} ======")
        else:
            print("【警告】串口未启动，因为你没有勾选“在线数据”！")

    def initEvent(self):

        self.pre_data(self.sta_fre, self.end_fre, self.v_space, self.rows, self.cols)
        self.timer.setInterval(int(pow(10, 3) / self.fre))  # 设置计时器的间隔，单位是毫秒
        self.timer.timeout.connect(self.onTimerOut)

        self.timer2.setInterval(200)  # 设置计时器的间隔，单位是毫秒
        self.timer2.timeout.connect(self.teeth_judge)

        self.buttonAbove.clicked.connect(self.demo)

    def detect_com_port(self, selected_port=None):
        """接受明确选择；仅在系统里只有一个串口时允许自动选中。"""
        available = [port.device for port in serial.tools.list_ports.comports()]
        selected_port = selected_port or Config.SERIAL_PORT
        if selected_port:
            if selected_port not in available:
                raise ValueError("所选串口 {} 已不可用，请刷新串口列表。".format(selected_port))
            return selected_port
        if len(available) == 1:
            return available[0]
        return None

    def _on_serial_connection_changed(self, connected):
        if self.sender() is not self.serial_thread:
            return
        self._serial_connected = connected
        if connected:
            logging.info("串口已连接：%s", self.serial_thread.com_port)
            if hasattr(self, "buttonAbove"):
                self.buttonAbove.setEnabled(True)
        elif self._waiting_for_data:
            self._cancel_serial_warmup(show_message=False)

    def _on_serial_error(self, message):
        self._serial_connected = False
        self.timer.stop()
        self.timer2.stop()
        if self._waiting_for_data:
            self._cancel_serial_warmup(show_message=False)
        if hasattr(self, "buttonAbove"):
            self.buttonAbove.setEnabled(False)

        access_denied = any(
            marker in message.lower()
            for marker in ("permissionerror(13", "access is denied", "拒绝访问")
        )
        if access_denied:
            message = (
                "Windows 拒绝打开串口 {}。该端口通常已被其他程序占用。\n\n"
                "请关闭 Arduino IDE 的 Serial Monitor/Serial Plotter、其他串口终端或旧的上位机进程，"
                "确认配置界面选择的是脑电设备端口，然后点击“关闭占用后重试”。\n\n原始信息：{}"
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

    def _start_serial_thread(self, com_port):
        self.serial_thread = SerialThread(com_port, sample_rate=self.orgFs)
        self.serial_thread.error_occurred.connect(self._on_serial_error)
        self.serial_thread.connection_changed.connect(self._on_serial_connection_changed)
        # 在线程开始运行前设置标志，避免立刻关闭时 run() 覆盖 stop()。
        self.serial_thread.running = True
        self.serial_thread.start()

    def _retry_serial_connection(self):
        if self.serial_thread is not None and self.serial_thread.isRunning():
            if not self.serial_thread.wait(1000):
                QMessageBox.warning(self, "串口仍在关闭", "请稍候再重试。")
                return
        try:
            available_port = self.detect_com_port(self._serial_port_name)
            if available_port is None:
                raise ValueError("所选串口当前不可用，请确认设备连接并刷新配置。")
            self._serial_connected = False
            self._start_serial_thread(available_port)
        except (ValueError, serial.SerialException) as error:
            QMessageBox.warning(self, "无法重新连接", str(error))

    # 根据开头找到所有拼音
    def find_starting_with(self, input_list, prefix):
        return [s for s in input_list if s.startswith(prefix)]

    def demo(self):
        # 后台处理上一轮数据时不启动新一轮，避免结果与刺激周期交错。
        if self._processing_blink or self._waiting_for_data:
            return
        if self.rec_flag and not self._serial_connected:
            QMessageBox.warning(self, "串口尚未就绪", "请等待脑电设备连接成功后再开始实验。")
            return
        if self.rec_flag:
            self._warmup_required_samples = int(self.orgFs * self.tlen)
            self._warmup_deadline = time.monotonic() + 10.0
            self._waiting_for_data = True
            if hasattr(self, "buttonAbove"):
                self._warmup_button_text = self.buttonAbove.text()
                self.buttonAbove.setEnabled(False)
            self._poll_serial_warmup()
            return
        self._begin_blink_timer()

    def _poll_serial_warmup(self):
        """非阻塞等待环形缓存积累足够的有效帧，最多等待 10 秒。"""
        if not self._waiting_for_data:
            return
        if self.serial_thread is None or not self.serial_thread.isRunning() or not self._serial_connected:
            self._cancel_serial_warmup(
                "设备未就绪或数据流已断开，请检查下位机和串口连接。"
            )
            return

        available = self.serial_thread.available_samples
        if available >= self._warmup_required_samples:
            self._waiting_for_data = False
            if hasattr(self, "buttonAbove"):
                self.buttonAbove.setText(self._warmup_button_text or "开始")
                self.buttonAbove.setEnabled(True)
            self._begin_blink_timer()
            return

        if time.monotonic() >= self._warmup_deadline:
            self._cancel_serial_warmup(
                "设备未就绪/数据断流：等待 10 秒后仍只有 {}/{} 个有效点。".format(
                    available, self._warmup_required_samples
                )
            )
            return

        if hasattr(self, "buttonAbove"):
            self.buttonAbove.setText(
                "数据预热 {}/{}".format(available, self._warmup_required_samples)
            )
        QtCore.QTimer.singleShot(50, self._poll_serial_warmup)

    def _cancel_serial_warmup(self, message=None, show_message=True):
        self._waiting_for_data = False
        if hasattr(self, "buttonAbove"):
            self.buttonAbove.setText(self._warmup_button_text or "开始")
            serial_ready = (
                self.serial_thread is not None
                and self.serial_thread.isRunning()
                and self._serial_connected
            )
            self.buttonAbove.setEnabled(not self.rec_flag or serial_ready)
        if message and show_message:
            QMessageBox.warning(self, "设备未就绪", message)

    def _begin_blink_timer(self):
        if self.timer.isActive():
            return
        self._trial_start_index = None
        if hasattr(self, "buttonAbove"):
            self.buttonAbove.setEnabled(False)
        self.timer.start()
        logging.info("开始闪烁")

    def pre_data(self, sta_fre, end_fre, v_space, row, cul):
        # 生成频率与间隔序列
        for i in range(cul):
            tmp = np.linspace(sta_fre + i * v_space, end_fre + i * v_space, row).tolist()
            self.key_fre.append(tmp)
            logging.debug(str(tmp) + ',')
            tmp = np.linspace(0 + i * 0.5, (self.rows - 1) * 0.5 + i * 0.5, row).tolist()
            self.key_phr.append(tmp)
        logging.debug("ph:" + str(self.key_phr))

    def set_button_background_colors(self):
        for row in range(self.rows):
            for col in range(self.cols):
                button = self.buttons[row * self.cols + col]
                button.changeColor("white")

    def buttonClickHandler(self):
        sender = self.sender()
        if isinstance(sender, QPushButton):
            button_text = sender.text()
            button_index = next((i for i, button in enumerate(self.buttons) if button.text() == button_text), None)
            if button_index is not None:
                self.set_button_background_colors()
                self.buttons[button_index].changeColor("red")
                QApplication.processEvents()  # 刷新界面
                button_handlers = {
                    "退格": self.handle_backspace_button,
                    "语音": self.handle_voice_button,
                    "确认": self.handle_confirm_button,
                    "展开": self.handle_expand_button,
                    "收缩": self.handle_shrink_button,
                    "发送": self.handle_send_button,
                    "↓": self.handle_down_button,
                    "↑": self.handle_up_button,
                }

                # 如果按钮名称在字典中，就调用对应的处理函数
                if button_text in button_handlers:
                    button_handlers[button_text](button_index)

                # 处理其他情况
                elif button_text.isalpha() and button_text.isupper() and len(button_text) == 1:
                    self.handle_alpha_button(button_text.lower())
                else:
                    self.handle_other_buttons(button_text, button_index)

                logging.info(f"Button '{button_text}' was clicked.")
                QApplication.processEvents()

    # 下面是各个处理函数的定义，需要根据实际情况来实现这些函数
    def handle_backspace_button(self, index):
        # 在这里实现退格按钮的处理逻辑
        if index == self.buttonNames.index("退格"):
            if self.res_list:
                if len(self.res_list[-1]) != 1:
                    self.res_list[-1] = self.res_list[-1][:-1]
                else:
                    self.res_list = self.res_list[:-1]
                self.py2hz_list = [] if not self.res_list else self.py2hz_list
            else:
                self.inputText = self.inputText[:-1]
                self.res_list = []
                self.py2hz_list = []
            self.update_ui_after_backspace()
            QApplication.processEvents()

    def update_ui_after_backspace(self):
        self.inputField.setText((self.inputText + str(self.res_list)) if self.res_list else self.inputText)
        self.choseField.setText("")
        if self.res_list:
            self.update_pinyin_and_ui()

    def handle_voice_button(self, index):
        if index != self.buttonNames.index("语音"):
            return
        if not self.inputText.strip():
            return
        if self._tts_worker is not None and self._tts_worker.isRunning():
            logging.info("语音任务仍在执行，忽略重复请求")
            return

        worker = TTSWorker(self.inputText)
        self._tts_worker = worker
        worker.failed.connect(self._on_tts_failed)
        worker.finished.connect(self._on_tts_finished)
        worker.start()

    def _on_tts_failed(self, message):
        QMessageBox.warning(self, "语音播报失败", message)

    def _on_tts_finished(self):
        worker = self._tts_worker
        self._tts_worker = None
        if worker is not None:
            worker.deleteLater()

    def handle_send_button(self, index):
        if index == self.buttonNames.index("发送"):
            txt = self.inputText
            # # 使用串口
            # import serial
            # # 创建一个Serial对象，指定串口名称和波特率
            # ser = serial.Serial('COM1', 9600)
            # ser.write(txt)

            # 保存文本
            # 打开文件，如果文件不存在，将会创建一个新文件
            with open("output.txt", "w") as f:
                # 将字符串写入文件
                f.write(txt)
            self.inputText = ""
            self.inputField.setText(self.inputText)

    def handle_confirm_button(self, index):
        confirm_index = self.buttonNames.index("确认")
        if index == confirm_index:
            try:
                pass

            except Exception as e:
                self.py2hz_list = []
                self.res_list = []
                logging.error(f"处理出错，请重新输入。错误详情: {str(e)}")

            logging.debug(f"py2hz_list: {self.py2hz_list}")
            QApplication.processEvents()

    def handle_expand_button(self, index):
        # 在这里实现展开按钮的处理逻辑
        if index == self.buttonNames.index("展开"):
            self.tablecount = 0
            self.buttons[index].changeColor("white")
            for col in range(self.cols):
                for row in range(self.rows):
                    if self.tablecount < len(self.py2hz_list):
                        self.buttons[col * self.rows + row].setText(self.py2hz_list[self.tablecount])
                    else:
                        self.buttons[col * self.rows + row].setText("")
                    self.tablecount = self.tablecount + 1
            self.tablecount = self.tablecount - 3
            self.buttons[self.buttonNames.index("退格")].setText("收缩")
            self.buttons[self.buttonNames.index("确认")].setText("↑")
            self.buttons[self.buttonNames.index("语音")].setText("↓")

    def handle_shrink_button(self, index):
        # 在这里实现收缩按钮的处理逻辑
        if index == self.buttonNames.index("退格"):
            self.update_ui()

    def handle_down_button(self, index):
        # 在这里实现向下按钮的处理逻辑
        for col in range(self.cols):
            for row in range(self.rows):
                if self.tablecount < len(self.py2hz_list):
                    self.buttons[col * self.rows + row].setText(self.py2hz_list[self.tablecount])
                else:
                    self.buttons[col * self.rows + row].setText("")
                self.tablecount = self.tablecount + 1
        self.tablecount = self.tablecount - 3
        self.buttons[self.buttonNames.index("退格")].setText("收缩")
        self.buttons[self.buttonNames.index("确认")].setText("↑")
        self.buttons[self.buttonNames.index("语音")].setText("↓")
        logging.info("tablecount:" + str(self.tablecount))

    def handle_up_button(self, index):
        # 在这里实现向上按钮的处理逻辑
        if self.tablecount >= (5 * 8 - 3):
            self.tablecount = self.tablecount - (5 * 8 - 3) * 2  # 一页只有37个备选
            for col in range(self.cols):
                for row in range(self.rows):
                    if self.tablecount < len(self.py2hz_list) and self.tablecount >= 0:
                        self.buttons[col * self.rows + row].setText(self.py2hz_list[self.tablecount])
                    else:
                        self.buttons[col * self.rows + row].setText("")
                    self.tablecount = self.tablecount + 1
            self.tablecount = self.tablecount - 3
            self.buttons[self.buttonNames.index("退格")].setText("收缩")
            self.buttons[self.buttonNames.index("确认")].setText("↑")
            self.buttons[self.buttonNames.index("语音")].setText("↓")
            logging.info("tablecount:" + str(self.tablecount))
        else:
            pass

    def handle_other_buttons(self, button_text, button_index):
        # 在这里实现其他按钮的处理逻辑
        try:
            if button_index < 8:
                text_to_add = self.py2hz_list[button_index]
            else:
                text_to_add = button_text

            if self.pinyin_mod != 'chinese':
                self.inputText = self.inputText + " " + text_to_add
            else:
                self.inputText = self.inputText + text_to_add
            self.inputField.setText(self.inputText)
            chs_len = len(self.res_list) - len(text_to_add)
            if chs_len > 0:
                self.res_list = self.res_list[-chs_len:]
                self.update_pinyin_and_ui()
                self.inputField.setText(self.inputText + str(self.res_list))
            else:
                self.choseField.setText("")
                self.res_list = []
                self.py2hz_list = []  # 备选按钮文本显示
                self.update_ui()
        except:
            logging.error("备选失败：Error")

    def handle_alpha_button(self, button_text):
        if self.pinyin_mod == 'chinese':
            try:
                judge_last = False
                judge_new = False
                for item in self.all_pinyin_list:
                    if item.startswith(self.res_list[-1]):
                        judge_last = True
                    if item.startswith(self.res_list[-1] + button_text):
                        judge_new = True
                if judge_last and judge_new:
                    self.res_list[-1] = self.res_list[-1] + button_text
                elif judge_last and self.res_list[-1] + button_text not in self.all_pinyin_list:
                    self.res_list.append(button_text)
            except:
                self.res_list.append(button_text)
        else:
            try:
                self.res_list[-1] = self.res_list[-1] + button_text
            except:
                self.res_list.append(button_text)
        # if len(self.res_list) >= 4:
        #     self.res_list = self.res_list[:-1]

        self.update_pinyin_and_ui()
        self.inputField.setText(self.inputText + str(self.res_list))

    def update_pinyin_and_ui(self):
        try:
            self.py2hz_list = self.pinyin_2_hanzi(self.res_list)
            show_list = self.py2hz_list[:7]
            logging.debug(show_list)
            tmp_str = "备选：" + " ".join(f"{i + 1}.{chs}" for i, chs in enumerate(show_list))
            self.choseField.setText(tmp_str)
        except:
            self.py2hz_list = []
            self.res_list = []
            logging.error("请重新输入")
        logging.debug("py2hz_list:" + str(self.py2hz_list))
        QApplication.processEvents()

        self.update_ui()

    def pinyin_2_hanzi(self, pinyin_list):
        if self.auto_complete is None:
            logging.info("多语言词库仍在加载，暂不提供候选词")
            return []
        all_char = ''.join(pinyin_list)
        # # 添加一些新的文本到英语字词库
        # text = "Hello world, hello Zhangyutao. Zhangyutao is a great programmer."
        # words = word_tokenize(text.lower())
        # self.auto_complete.train_corpus('english', [words])
        res_comb = []
        # 使用联想输入功能
        if self.pinyin_mod != 'chinese':
            res_comb = self.auto_complete.suggest(self.pinyin_mod, all_char)
            print(self.pinyin_mod + ' : ' + str(res_comb))  # English suggestions
        # print('japan:' + str(self.auto_complete.suggest('japanese', 'こ')))  # Japanese suggestions
        # print('korean:' + str(self.auto_complete.suggest('korean', '안'))）  # Korean suggestions
        else:
            # 加载中文
            try:
                if self.auto_complete.cn is None:
                    logging.warning("中文输入法动态库未加载，无法生成中文候选词")
                    return []
                res_comb = self.auto_complete.cn.search(all_char)
                print("中文:", res_comb)
            except Exception as e:
                print(f"错误异常反馈: {e}")

        # 欧洲语言
        # for index in self.auto_complete.languages:
        #     print(str(index) + ":" + str(self.auto_complete.suggest(index, 'a')))  # Japanese suggestions

        return res_comb

    def update_ui(self):
        for col in range(self.cols):
            for row in range(self.rows):
                self.buttons[col * self.rows + row].setText(self.buttonNames[col * self.rows + row])

    def check_psd(self, data, fs):
        threshold = 50
        if data is not None:
            psd_values = self.compute_psd(data, fs)
            current_psd_sum = np.sum(psd_values)
            if self.previous_psd is not None:
                # 比较当前PSD总和与上次总和的变化是否超过阈值
                if threshold < current_psd_sum - self.previous_psd < 500:
                    print(f"发现向上突变,目前差值为：{(current_psd_sum - self.previous_psd)}")
                    return True
                else:
                    print(f"差值为：{current_psd_sum - self.previous_psd}")
            self.previous_psd = current_psd_sum
    def compute_psd(self, data, fs):
        # 定义感兴趣的频率范围
        low_freq = 3
        high_freq = 40

        # 存储每个通道在3-40Hz的PSD值
        psd_values = []

        for i in range(data.shape[0]):
            # 计算功率谱密度
            f, psd = welch(data[i, :], fs, nperseg=1000)

            # 只保留3到40Hz的频段
            freq_mask = (f >= low_freq) & (f <= high_freq)
            psd_in_band = psd[freq_mask]

            # 计算3到40Hz频段内的PSD值（通过对频段内的PSD进行积分）
            psd_band_value = np.trapz(psd_in_band, f[freq_mask])

            # 将结果存储起来
            psd_values.append(psd_band_value)
        return psd_values
    # 咬牙检测
    def teeth_judge(self):
        if self.serial_thread is None or not self._serial_connected:
            return
        requested = int(self.orgFs * self.tlen)
        eeg_data = self.serial_thread.get_latest_data(requested, pad=False)
        if eeg_data.shape[1] < requested:
            return
        eeg_data = eeg_data[self.channel, :]
        if not np.isfinite(eeg_data).all():
            logging.warning("咬牙检测跳过非有限 EEG 数据")
            return
        if self.check_psd(eeg_data, self.orgFs) and time.time() - self.beg > 2:
            logging.info("咬牙")
            logging.info("开启闪烁")
            self.timer2.stop()
            self._begin_blink_timer()

    def onTimerOut(self):
        '''
        每次闪烁：更新全部键盘颜色
        '''
        self.count += 1
        if self.count == 1:
            self.sta = time.perf_counter_ns()
            if self.rec_flag:
                self._trial_start_index = self.serial_thread.get_write_index()
                self._trial_serial_stats_start = self.serial_thread.stats_snapshot()
                self._trial_serial_stats_start_time = time.monotonic()

        x = float(pow(10, 3) / self.fre) * self.count / pow(10, 3)
        for col in range(self.cols):
            for row in range(self.rows):
                y = self.calculate_color(x, col, row)
                self.buttons[col * self.rows + row].changeColor(y)
                # self.buttons[col * self.rows + row].setStyleSheet(f"background-color: rgb({y}, {0}, {z});")

        '''
        闪烁结束：计算误差
        '''
        if self.count > self.tlen * self.fre:
            self.end_blink()
            # self.timer2.start()

    def calculate_color(self, x, col, row):
        if self.wave == 0:
            return int(255 * (1 + math.sin(
                2 * math.pi * self.key_fre[col][row] * x + self.key_phr[col][row] * math.pi)) * 0.5)
        elif self.wave == 1:
            T_count = int(pow(10, 3) * x / (0.5 * pow(10, 3) / self.key_fre[col][row]))
            return 255 if (T_count & 1) == 0 else 0

    def end_blink(self):
        # 先停表并复位计数，防止定时器在后续处理期间重复进入本函数。
        self.timer.stop()
        if self._processing_blink:
            return

        self._log_trial_serial_stats()

        # 计算误差
        self.end = time.perf_counter_ns()
        self.sum = (self.end - self.sta - self.tlen * pow(10, 9)) / pow(10, 9 - 3)
        logging.warning(f"{self.tlen}s以{self.fre}Hz频率共{self.tlen * self.fre}次闪烁累计误差：{self.sum}毫秒")

        for button in self.buttons:
            button.changeColor(255)
        self.count = 0
        self.beg = time.time()
        self._processing_blink = True
        if hasattr(self, "buttonAbove"):
            self.buttonAbove.setEnabled(False)

        # 让界面先完成最后一帧绘制，并继续接收 140ms 的尾部 EEG 数据。
        frequencies = [item for sublist in self.key_fre for item in sublist]
        QtCore.QTimer.singleShot(
            140 if self.rec_flag else 0,
            lambda frequencies=frequencies: self._launch_blink_processing(frequencies),
        )

    def _log_trial_serial_stats(self):
        """打印本轮刺激窗口内的串口吞吐和帧校验统计。"""
        if not self.rec_flag or self.serial_thread is None:
            return
        start = self._trial_serial_stats_start
        started_at = self._trial_serial_stats_start_time
        if start is None or started_at is None:
            logging.warning("本轮串口诊断不可用：未记录刺激窗口起点快照")
            return

        end = self.serial_thread.stats_snapshot()
        elapsed = time.monotonic() - started_at
        if elapsed <= 0:
            logging.warning("本轮串口诊断不可用：刺激窗口时长无效")
            return

        delta = {key: end[key] - start[key] for key in start}
        duration = float(self.tlen)
        byte_rate = delta["rx_bytes_total"] / duration if duration > 0 else 0.0
        frame_rate = delta["valid_frames"] / duration if duration > 0 else 0.0
        logging.info(
            "本轮串口诊断（刺激计时 %.3fs，实测 %.3fs）：新增 %d 字节，"
            "实际字节率 %.1f B/s（目标约 17500 B/s）；新增有效帧 %d，"
            "有效帧率 %.1f 帧/s；包尾错误 %d，NaN/Inf 帧 %d",
            duration,
            elapsed,
            delta["rx_bytes_total"],
            byte_rate,
            delta["valid_frames"],
            frame_rate,
            delta["tail_error_frames"],
            delta["nan_inf_frames"],
        )

    def _launch_blink_processing(self, frequencies):
        """延时结束后抓取稳定的数据快照并启动后台计算。"""
        try:
            eeg_data = None
            data_path = None
            if self.rec_flag:
                if self.serial_thread is None or not self.serial_thread.isRunning():
                    raise RuntimeError("串口数据线程未运行，无法读取本轮 EEG 数据")

                # 只检查并读取本轮刺激起点之后的新帧，不混入预热期缓存。
                requested_samples = int(self.orgFs * self.tlen)
                if self._trial_start_index is None:
                    raise RuntimeError("本轮刺激起点帧索引未记录，无法安全提取 EEG 数据")

                current_index = self.serial_thread.get_write_index()
                new_samples = current_index - self._trial_start_index
                if new_samples < requested_samples:
                    raise RuntimeError(
                        "本轮刺激开始后 EEG 有效新帧不足：需要 {} 点，实际收到 {} 点。"
                        "请检查设备是否稳定输出 500 SPS。".format(
                            requested_samples, max(0, new_samples)
                        )
                    )
                eeg_data = self.serial_thread.get_data_range(
                    self._trial_start_index, requested_samples
                )
                if 0 <= self.tri_count < len(frequencies):
                    filename = "20241013_{}Hz.npy".format(frequencies[self.tri_count])
                    data_path = str(user_data_dir() / "data_save" / filename)
                else:
                    logging.warning("tri_count 超出刺激频率列表，跳过本轮 EEG 文件保存")

            worker = BlinkProcessingWorker(
                eeg_data=eeg_data,
                channels=self.channel,
                frequencies=frequencies,
                sample_rate=self.orgFs,
                run_fbcca=self.cal_flag,
                data_path=data_path,
                autocomplete=self.auto_complete,
            )
            self._blink_worker = worker
            worker.result_ready.connect(self._on_blink_processing_result)
            worker.finished.connect(self._on_blink_worker_finished)
            worker.start()
        except Exception as error:
            logging.exception("无法启动闪烁结束后的后台处理")
            self._on_blink_processing_result({"error": str(error)})
            self._finish_blink_processing()

    def _on_blink_processing_result(self, result):
        """处理后台结果；该槽在 UI 线程中更新控件。"""
        for warning in result.get("warnings", []):
            logging.warning("本轮处理提示：%s", warning)
        if "error" in result:
            logging.error("本轮处理失败：%s", result["error"])
            QMessageBox.warning(self, "本轮识别失败", result["error"])
            return

        decision = result.get("result")
        score = result.get("score")
        if decision is None:
            return
        if not 0 <= decision < len(self.buttons):
            logging.error("FBCCA 返回了无效按钮索引：%s", decision)
            return

        self.result = decision
        logging.info(
            "识别结果是：%s %s，分数：%s",
            decision,
            self.buttonNames[decision],
            score,
        )
        self.buttons[decision].click()

    def _on_blink_worker_finished(self):
        worker = self._blink_worker
        self._blink_worker = None
        self._finish_blink_processing()
        if worker is not None:
            worker.deleteLater()

    def _finish_blink_processing(self):
        self._processing_blink = False
        self._trial_start_index = None
        if hasattr(self, "buttonAbove"):
            self.buttonAbove.setEnabled(True)

    def closeEvent(self, event):
        """关闭窗口时停止计时器和工作线程，避免遗留后台线程。"""
        self._waiting_for_data = False
        self.timer.stop()
        self.timer2.stop()

        if self.serial_thread is not None:
            if not self.serial_thread.stop():
                QMessageBox.warning(
                    self,
                    "串口线程未退出",
                    "串口接收线程未能在 5 秒内结束。请确认设备连接正常后再关闭。",
                )
                event.ignore()
                return
        if self._autocomplete_worker is not None and self._autocomplete_worker.isRunning():
            self._autocomplete_worker.requestInterruption()
            if not self._autocomplete_worker.wait(5000):
                QMessageBox.warning(
                    self,
                    "词库线程未退出",
                    "多语言词库仍在初始化，请稍候再关闭程序。",
                )
                event.ignore()
                return
        if self._blink_worker is not None and self._blink_worker.isRunning():
            self._blink_worker.wait()
        if self._tts_worker is not None and self._tts_worker.isRunning():
            self._tts_worker.requestInterruption()
            self._tts_worker.wait()

        event.accept()

    def keyPressEvent(self, QKeyEvent):
        """快捷键"""
        if QKeyEvent.key() == Qt.Key_Escape:  # esc
            self.close()


if __name__ == '__main__':
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)

    app = QApplication(sys.argv)
    ssvep_win = SSVEPApp()
    ssvep_win.initPara()
    # chat_app = ChatWindow()
    initUI(ssvep_win)
    ssvep_win.initEvent()

    ssvep_win.show()
    sys.exit(app.exec_())
