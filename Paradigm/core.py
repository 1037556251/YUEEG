# -*- coding: utf-8 -*-
"""共享 EEG 协议、串口采集、实时滤波与分析实现。"""

import logging
import struct
import threading
import time
from collections import deque

import numpy as np
import serial
from scipy import signal

from config import (
    ALPHA_HIGH_HZ, ALPHA_LOW_HZ, ALPHA_WINDOW_SECONDS, BAUD_RATE,
    BROADBAND_HIGH_HZ, BROADBAND_LOW_HZ, CHANNEL_COUNT, CHANNEL_SPREAD_MAX_MV,
    CLIP_LEVEL, CLIP_RATIO_LIMIT, DEFAULT_PORT, DISPLAY_SCALE, FILTER_HIGH_HZ,
    FILTER_LOW_HZ, FREQ_MAX, FREQ_MIN, FRAME_SIZE, HEADER, CMD_CONTINUOUS,
    CMD_IMPEDANCE, CMD_SELFTEST, CONTINUOUS_SECONDS, FIRST_FRAME_TIMEOUT,
    IMPEDANCE_FILTER_HIGH_HZ, IMPEDANCE_FILTER_LOW_HZ,
    IMPEDANCE_WINDOW_SECONDS, LEADOFF_CURRENT_PEAK_A, LEADOFF_FREQUENCY_HZ,
    LINE_NOISE_WARN_RATIO, MAX_PEAK_TO_PEAK, MIN_PEAK_TO_PEAK,
    NOISE_STD_MAX_UV, NOISE_STD_MIN_UV, PAYLOAD_FORMAT, P2P_TOLERANCE,
    POST_CMD_DELAY, RAIL_RATIO, RAIL_V, SAMPLE_RATE, SELFTEST_SECONDS,
    SELF_TEST_P2P_MV, STD_MIN_MV, TAIL,
    WINDOW_SECONDS,
)

class FrameDecoder:
    """增量帧解码器，可安全地处理被 ``read()`` 拆开的帧。

    ``feed()`` 返回本次新解出的帧（8 元组，单位 V）。累计计数通过属性读取：
    ``tail_errors`` / ``nan_inf_frames`` / ``sync_lost_bytes``。
    """

    def __init__(self):
        self.buffer = bytearray()
        self.tail_errors = 0
        self.nan_inf_frames = 0
        self.sync_lost_bytes = 0

    def reset(self):
        self.buffer.clear()
        self.tail_errors = 0
        self.nan_inf_frames = 0
        self.sync_lost_bytes = 0

    def feed(self, chunk):
        frames = []
        if chunk:
            self.buffer.extend(chunk)

        while True:
            header_index = self.buffer.find(HEADER)

            if header_index < 0:
                # 保留末尾可能是被拆开的包头首字节 AA。
                if self.buffer.endswith(HEADER[:1]):
                    discard = len(self.buffer) - 1
                    if discard:
                        self.sync_lost_bytes += discard
                        del self.buffer[:discard]
                else:
                    self.sync_lost_bytes += len(self.buffer)
                    self.buffer.clear()
                return frames

            if header_index:
                self.sync_lost_bytes += header_index
                del self.buffer[:header_index]

            if len(self.buffer) < FRAME_SIZE:
                return frames

            # 没有校验和，只能检查包尾；错位时逐字节滑动重同步。
            if self.buffer[FRAME_SIZE - 1] != TAIL:
                self.tail_errors += 1
                del self.buffer[0]
                continue

            values = struct.unpack_from(PAYLOAD_FORMAT, self.buffer, len(HEADER))
            del self.buffer[:FRAME_SIZE]

            if not np.isfinite(values).all():
                self.nan_inf_frames += 1
                continue

            frames.append(values)


def decode_frame(decoder, chunk):
    """用共享增量解码器处理一块字节，返回其中完整有效帧。"""
    return decoder.feed(chunk)


def parse_frames(rx_buffer):
    """解析 ``bytearray`` 中的完整帧，未消费的残字节回填到 ``rx_buffer``。

    保留这个批量接口是为了让"喂一段字节→拿一批帧"的写法保持简单，
    返回 ``(frames, tail_errors, nan_inf)``。
    """
    decoder = FrameDecoder()
    frames = decoder.feed(bytes(rx_buffer))
    del rx_buffer[:]
    rx_buffer.extend(decoder.buffer)
    return frames, decoder.tail_errors, decoder.nan_inf_frames


def open_stream(port=DEFAULT_PORT, baudrate=BAUD_RATE, timeout=0.1,
                command=None, settle=1.5, post_cmd_delay=0.4,
                drain_after_command=True):
    """打开串口；可先等待设备启动、再发送一条模式命令并清理启动文本。"""
    import serial

    ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)
    if settle:
        # 打开串口可能触发 ESP32 复位，等固件启动文本输出完毕。
        time.sleep(settle)
        ser.reset_input_buffer()

    if command is not None:
        send_command(ser, command)
        if post_cmd_delay:
            time.sleep(post_cmd_delay)
        if drain_after_command:
            # 清掉切换瞬间可能残留的启动文本。
            ser.reset_input_buffer()
    return ser


def send_command(ser, command):
    """向下位机发送单字节模式命令。"""
    ser.write(command)
    ser.flush()


def wait_for_first_frame(ser, timeout):
    """在 ``timeout`` 秒内等待首个有效帧，返回是否收到。"""
    decoder = FrameDecoder()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        waiting = ser.in_waiting
        chunk = ser.read(waiting if waiting > 0 else 1)
        if not chunk:
            continue
        if decoder.feed(chunk):
            return True
    return False


def capture(ser, duration, scale=1.0, on_frame=None):
    """采集指定时长，返回 ``(samples, stats, timestamps)``。

    ``samples`` 形状为 ``(n, CHANNEL_COUNT)``，单位由 ``scale`` 决定
    （1.0 -> V，1000.0 -> mV）。
    """
    samples = []
    timestamps = []
    decoder = FrameDecoder()
    deadline = time.monotonic() + duration

    while time.monotonic() < deadline:
        waiting = ser.in_waiting
        chunk = ser.read(waiting if waiting > 0 else 1)
        if not chunk:
            continue

        frames = decoder.feed(chunk)
        now = time.monotonic()
        for values in frames:
            samples.append(values)
            timestamps.append(now)
            if on_frame is not None:
                on_frame(values)

    if samples:
        samples = np.asarray(samples, dtype=np.float64) * scale
    else:
        samples = np.zeros((0, CHANNEL_COUNT), dtype=np.float64)

    stats = {
        "tail_errors": decoder.tail_errors,
        "nan_inf": decoder.nan_inf_frames,
        "sync_lost_bytes": decoder.sync_lost_bytes,
        "duration": duration,
    }
    return samples, stats, timestamps


class SerialEEGReader(threading.Thread):
    """后台接收并解析串口数据，绘图线程只读取线程安全快照。"""

    def __init__(self, port):
        super().__init__(name="SerialEEGReader", daemon=True)
        self.port = port
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.window_size = max(2, int(SAMPLE_RATE * WINDOW_SECONDS))
        self.channels = [deque(maxlen=self.window_size) for _ in range(CHANNEL_COUNT)]
        self.filtered_channels = [deque(maxlen=self.window_size) for _ in range(CHANNEL_COUNT)]
        self.filters = {
            "normal": signal.butter(
                4, [FILTER_LOW_HZ, FILTER_HIGH_HZ], btype="bandpass",
                fs=SAMPLE_RATE, output="sos",
            ),
            "impedance": signal.butter(
                4, [IMPEDANCE_FILTER_LOW_HZ, IMPEDANCE_FILTER_HIGH_HZ], btype="bandpass",
                fs=SAMPLE_RATE, output="sos",
            ),
            "selftest": signal.butter(
                4, [BROADBAND_LOW_HZ, BROADBAND_HIGH_HZ], btype="bandpass",
                fs=SAMPLE_RATE, output="sos",
            ),
        }
        self.filter_mode = "normal"
        self.filter_state = [None] * CHANNEL_COUNT
        self.status = "正在打开串口 {}…".format(port)
        self.valid_frames = 0
        self.tail_errors = 0
        self.invalid_float_frames = 0
        self.serial_port = None
        self.started_at = None
        self.decoder = FrameDecoder()

    def stop(self):
        self.stop_event.set()

    def send_command(self, command):
        """向下位机发送单字节模式命令。"""
        with self.write_lock:
            port = self.serial_port
            if port is None or not port.is_open:
                return False
            try:
                port.write(command)
                port.flush()
                return True
            except (serial.SerialException, OSError):
                logging.exception("发送下位机命令失败")
                return False

    def set_filter_mode(self, mode):
        """切换连续滤波器并重置各通道的滤波状态。"""
        if mode not in self.filters:
            raise ValueError("未知滤波模式：{}".format(mode))
        with self.lock:
            self.filter_mode = mode
            self.filter_state = [None] * CHANNEL_COUNT
            self.filtered_channels = [deque(maxlen=self.window_size) for _ in range(CHANNEL_COUNT)]

    def sample_time(self):
        """返回与采样缓冲时间轴一致的时间（秒）。"""
        with self.lock:
            return self.valid_frames / SAMPLE_RATE

    def snapshot(self):
        with self.lock:
            data = [np.asarray(ch, dtype=np.float64) for ch in self.channels]
            filtered = [np.asarray(ch, dtype=np.float64) for ch in self.filtered_channels]
            counts = (self.valid_frames, self.tail_errors, self.invalid_float_frames)
            status = self.status
            started_at = self.started_at
        return data, filtered, status, counts, started_at

    def run(self):
        try:
            self.serial_port = serial.Serial(self.port, baudrate=BAUD_RATE, timeout=0.05)
            with self.lock:
                self.status = "已连接 {}，等待数据".format(self.port)

            while not self.stop_event.is_set():
                waiting = self.serial_port.in_waiting
                chunk = self.serial_port.read(min(waiting, 4096) if waiting else 1)
                if chunk:
                    self._consume(chunk)
        except (serial.SerialException, OSError) as error:
            with self.lock:
                self.status = "串口连接/读取失败：{}".format(error)
            logging.exception("串口连接或读取失败")
        except Exception as error:
            with self.lock:
                self.status = "接收线程异常：{}".format(error)
            logging.exception("EEG 数据接收线程异常")
        finally:
            if self.serial_port is not None:
                try:
                    if self.serial_port.is_open:
                        self.serial_port.close()
                except (serial.SerialException, OSError):
                    logging.exception("关闭串口失败")

    def _consume(self, chunk):
        """把新到的字节交给协议解码器，并更新滤波缓存与统计。"""
        frames = self.decoder.feed(chunk)
        with self.lock:
            sos = self.filters[self.filter_mode]
            for values in frames:
                for index, (channel, filtered_channel, value) in enumerate(
                        zip(self.channels, self.filtered_channels, values)):
                    channel.append(value)
                    value_uv = value * DISPLAY_SCALE
                    zi = self.filter_state[index]
                    if zi is None:
                        zi = signal.sosfilt_zi(sos) * value_uv
                    filtered_value, self.filter_state[index] = signal.sosfilt(
                        sos, [value_uv], zi=zi
                    )
                    filtered_channel.append(filtered_value[0])
                self.valid_frames += 1
            # 包尾错误 / 非有限值计数由解码器累计，这里滚动同步。
            self.tail_errors = self.decoder.tail_errors
            self.invalid_float_frames = self.decoder.nan_inf_frames
            if frames:
                self.status = "已连接 {}，正在接收".format(self.port)
                if self.started_at is None:
                    self.started_at = time.monotonic()


def channel_quality(values):
    """返回可解释的通道提示与基本指标；绝对量程规则由配置决定。"""
    if values.size < max(10, SAMPLE_RATE // 2):
        return "等待数据", None

    peak_to_peak = float(np.ptp(values))
    rms = float(np.sqrt(np.mean(np.square(values - np.mean(values)))))
    # 检测完全不变或仅有浮点舍入级变化的平线，不依赖信号的物理单位。
    numerical_floor = max(float(np.max(np.abs(values))) * 1e-12, 1e-15)
    reasons = []
    if peak_to_peak <= numerical_floor:
        reasons.append("平线")
    if MIN_PEAK_TO_PEAK is not None and peak_to_peak < MIN_PEAK_TO_PEAK:
        reasons.append("幅值偏低")
    if MAX_PEAK_TO_PEAK is not None and peak_to_peak > MAX_PEAK_TO_PEAK:
        reasons.append("幅值偏高")
    if CLIP_LEVEL is not None:
        clip_ratio = float(np.mean(np.abs(values) >= CLIP_LEVEL))
        if clip_ratio >= CLIP_RATIO_LIMIT:
            reasons.append("疑似削顶")

    thresholds_configured = any(value is not None for value in (
        MIN_PEAK_TO_PEAK, MAX_PEAK_TO_PEAK, CLIP_LEVEL
    ))
    label = "异常" if "平线" in reasons or "疑似削顶" in reasons else (
        "可疑" if reasons else "待判定" if not thresholds_configured else "正常"
    )
    return label + ("：" + "、".join(reasons) if reasons else ""), {
        "p2p": peak_to_peak,
        "rms": rms,
    }


def alpha_band_power(values_uv):
    """Welch PSD 积分得到 8–13 Hz 绝对功率，单位 µV²。"""
    minimum_samples = int(ALPHA_WINDOW_SECONDS * SAMPLE_RATE)
    if values_uv.size < minimum_samples:
        return None
    nperseg = min(minimum_samples, values_uv.size)
    frequencies, psd = signal.welch(
        values_uv[-nperseg:], fs=SAMPLE_RATE, window="hann",
        nperseg=nperseg, noverlap=nperseg // 2, detrend="constant",
        scaling="density",
    )
    band = (frequencies >= ALPHA_LOW_HZ) & (frequencies <= ALPHA_HIGH_HZ)
    if np.count_nonzero(band) < 2:
        return None
    band_frequencies = frequencies[band]
    band_psd = psd[band]
    # 手工梯形积分，兼容 NumPy 1.x 和 2.x。
    return float(np.sum((band_psd[:-1] + band_psd[1:]) * np.diff(band_frequencies) * 0.5))


def estimate_lead_impedance_kohm(values_uv):
    """锁相拟合 31.2 Hz 响应并按 LOFF 交流激励估算通道回路阻抗。"""
    n_samples = int(IMPEDANCE_WINDOW_SECONDS * SAMPLE_RATE)
    if values_uv.size < n_samples:
        return None
    segment = values_uv[-n_samples:]
    time_axis = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    phase = 2.0 * np.pi * LEADOFF_FREQUENCY_HZ * time_axis
    design = np.column_stack((
        np.sin(phase), np.cos(phase), np.ones(n_samples), time_axis - time_axis.mean()
    ))
    coefficients, _, _, _ = np.linalg.lstsq(design, segment, rcond=None)
    voltage_rms_v = np.hypot(coefficients[0], coefficients[1]) / np.sqrt(2.0) * 1e-6
    # LOFF 交流激励在 source/sink 间切换，方波基频的 RMS 为 2√2/π × 峰值电流。
    fundamental_current_rms_a = (2.0 * np.sqrt(2.0) / np.pi) * LEADOFF_CURRENT_PEAK_A
    return float(voltage_rms_v / fundamental_current_rms_a / 1e3)


def estimate_square_freq(sig, fs):
    """用均值穿越估算方波频率。"""
    if len(sig) < 4:
        return 0.0
    center = 0.5 * (np.max(sig) + np.min(sig))
    above = sig > center
    edges = int(np.sum(above[1:] != above[:-1]))
    total_time = len(sig) / fs
    return edges / 2.0 / total_time if total_time > 0 else 0.0


def analyze_selftest(samples, timestamps):
    """对采样矩阵做逐通道统计与总体判定（单位 mV）。"""
    n = samples.shape[0]
    if n < 8:
        return None

    fs = (n - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else SAMPLE_RATE

    rows = []
    for ch in range(CHANNEL_COUNT):
        sig = samples[:, ch]
        p2p = float(np.max(sig) - np.min(sig))
        rows.append({
            "ch": ch + 1,
            "min": float(np.min(sig)),
            "max": float(np.max(sig)),
            "mean": float(np.mean(sig)),
            "std": float(np.std(sig)),
            "p2p": p2p,
            "freq": estimate_square_freq(sig, fs),
        })

    p2p_list = [r["p2p"] for r in rows]
    std_list = [r["std"] for r in rows]
    mean_p2p = float(np.mean(p2p_list))
    spread = max(p2p_list) - min(p2p_list)

    verdicts = []
    if mean_p2p < SELF_TEST_P2P_MV * (1 - P2P_TOLERANCE):
        verdicts.append("峰峰值 {:.3f}mV 明显低于理论 {:.3f}mV（可能仍在连续采集/输入饱和）".format(
            mean_p2p, SELF_TEST_P2P_MV))
    elif mean_p2p > SELF_TEST_P2P_MV * (1 + P2P_TOLERANCE):
        verdicts.append("峰峰值 {:.3f}mV 明显高于理论 {:.3f}mV".format(mean_p2p, SELF_TEST_P2P_MV))

    if min(std_list) < STD_MIN_MV:
        verdicts.append("有通道 std < {:.2f}mV，疑似无信号".format(STD_MIN_MV))

    if spread > CHANNEL_SPREAD_MAX_MV:
        verdicts.append("8 通道峰峰值差异 {:.3f}mV 过大".format(spread))

    for r in rows:
        if not (FREQ_MIN <= r["freq"] <= FREQ_MAX):
            verdicts.append("CH{} 频率 {:.2f}Hz 超出 {:.1f}~{:.1f}Hz".format(
                r["ch"], r["freq"], FREQ_MIN, FREQ_MAX))
            break

    return {
        "fs": fs,
        "rows": rows,
        "mean_p2p": mean_p2p,
        "spread": spread,
        "verdicts": verdicts,
        "passed": len(verdicts) == 0,
    }


def band_energy(psd, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def analyze_continuous(samples, timestamps):
    n = samples.shape[0]
    if n < 64:
        return None

    fs = (n - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else SAMPLE_RATE
    samples_uv = samples * 1e6  # V -> μV

    rows = []
    rail_channels = []
    for ch in range(CHANNEL_COUNT):
        sig = samples_uv[:, ch]
        max_abs = float(np.max(np.abs(sig)) / 1e6)  # 回到 V 判断贴轨
        if max_abs >= RAIL_V * RAIL_RATIO:
            rail_channels.append(ch + 1)

        # 原始 PSD（含工频）
        freqs, psd_raw = signal.welch(sig, fs=fs, nperseg=min(len(sig), 1024))
        total_raw = band_energy(psd_raw, freqs, 0.5, 100.0)
        line50 = band_energy(psd_raw, freqs, 49.0, 51.0)

        # 50Hz 陷波后再算 PSD，用于"透过工频看底层信号"
        # Q=30 对应约 1.7Hz 带宽，只挖掉工频，不影响 delta/theta/alpha
        if len(sig) > 32:
            b_notch, a_notch = signal.iirnotch(50.0, 30.0, fs=fs)
            sig_notched = signal.filtfilt(b_notch, a_notch, sig)
        else:
            sig_notched = sig
        freqs2, psd_notch = signal.welch(
            sig_notched, fs=fs, nperseg=min(len(sig_notched), 1024)
        )

        delta = band_energy(psd_notch, freqs2, 0.5, 4.0)
        theta = band_energy(psd_notch, freqs2, 4.0, 8.0)
        alpha = band_energy(psd_notch, freqs2, 8.0, 13.0)
        beta = band_energy(psd_notch, freqs2, 13.0, 30.0)
        gamma = band_energy(psd_notch, freqs2, 30.0, 45.0)
        total_notch = delta + theta + alpha + beta + gamma

        rows.append({
            "ch": ch + 1,
            "min": float(np.min(sig)),
            "max": float(np.max(sig)),
            "mean": float(np.mean(sig)),
            "std": float(np.std(sig)),
            "std_notch": float(np.std(sig_notched)),
            "p2p": float(np.max(sig) - np.min(sig)),
            "line_ratio": (line50 / total_raw) if total_raw > 0 else 0.0,
            "delta": delta, "theta": theta, "alpha": alpha,
            "beta": beta, "gamma": gamma,
            "total_notch": total_notch,
        })

    # 通道间相关性（跳过 std 为 0 的通道，避免除零警告）
    active = [i for i in range(CHANNEL_COUNT) if np.std(samples_uv[:, i]) > 1e-9]
    if len(active) >= 2:
        corr = np.corrcoef(samples_uv[:, active], rowvar=False)
        if corr.ndim == 2:
            mask = ~np.eye(corr.shape[0], dtype=bool)
            off_diag = corr[mask]
            mean_corr = float(np.nanmean(off_diag)) if off_diag.size else 0.0
        else:
            mean_corr = 0.0
    else:
        mean_corr = float("nan")

    # 总体判定
    verdicts = []
    std_list = [r["std"] for r in rows]
    line_list = [r["line_ratio"] for r in rows]

    if rail_channels:
        verdicts.append("通道 {} 贴轨（|V| 接近 {:.4f}V 满量程），输入饱和".format(
            rail_channels, RAIL_V))
    if min(std_list) < NOISE_STD_MIN_UV:
        verdicts.append("最小通道 std 仅 {:.2f}μV，几乎无信号（可能短路/未接入）".format(
            min(std_list)))
    if max(std_list) > NOISE_STD_MAX_UV:
        verdicts.append("最大通道 std 达 {:.1f}μV，噪声/干扰很大".format(max(std_list)))
    if max(line_list) > LINE_NOISE_WARN_RATIO:
        verdicts.append(
            "50Hz 工频能量占比最高 {:.0%}（人体/天线效应常见），"
            "请看'陷波后'频段能量判断底层信号".format(max(line_list))
        )
    if mean_corr > 0.9:
        verdicts.append("通道间平均相关 {:.2f}，疑似共模干扰主导（如工频、参考不良）".format(
            mean_corr))

    return {
        "fs": fs,
        "rows": rows,
        "mean_corr": mean_corr,
        "verdicts": verdicts,
    }




