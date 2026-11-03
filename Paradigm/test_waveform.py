# -*- coding: utf-8 -*-
"""实时 EEG 波形与基础信号质量检查器（串口版）。

默认串口帧格式：AA 55 + 8 个 little-endian float32 + 5A。
按实际设备修改下方配置。绝对幅值/削顶阈值需结合设备量程校准后再启用。
"""

import logging
import csv
import struct
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import font_manager
from matplotlib.widgets import Button
import numpy as np
import serial
from scipy import signal


# -------------------- 设备配置 --------------------
SERIAL_PORT = "COM7"
BAUD_RATE = 921600
SAMPLE_RATE = 500
CHANNEL_COUNT = 8
# 按下位机 CH1→CH8 的实际接线顺序。
CHANNEL_NAMES = ["T5", "P3", "Pz", "P4", "T6", "O1", "Oz", "O2"]
# 通道索引从 0 开始；对应 CH6、CH7、CH8。
OCCIPITAL_CHANNELS = {"O1": 5, "Oz": 6, "O2": 7}
HEADER = b"\xAA\x55"
TAIL = 0x5A
FRAME_SIZE = 2 + CHANNEL_COUNT * 4 + 1

# -------------------- 显示与质量判断配置 --------------------
WINDOW_SECONDS = 10
ANIMATION_INTERVAL_MS = 5  # 目标约 200 FPS；实际帧率取决于绘图性能
FILTER_LOW_HZ = 5.0
FILTER_HIGH_HZ = 20.0
BROADBAND_LOW_HZ = 1.0
BROADBAND_HIGH_HZ = 40.0

# 当前 ADS1299 固件以伏特输出，界面换算为微伏显示。
DISPLAY_SCALE = 1e6
DISPLAY_UNIT = "µV"
FIXED_Y_LIMIT_UV = 50  # 固定量程模式的纵轴半幅，单位 µV
# 确认设备量程/电极条件后填写；单位为 µV。默认不误判未知情况。
MIN_PEAK_TO_PEAK = None  # 低于此峰峰值时提示“幅值偏低”
MAX_PEAK_TO_PEAK = None  # 高于此峰峰值时提示“幅值偏高/可能饱和”
CLIP_LEVEL = None         # 已知 ADC 削顶值时填写绝对阈值
CLIP_RATIO_LIMIT = 0.01   # 超过此比例的样本触及 CLIP_LEVEL 时提示削顶
ALPHA_LOW_HZ = 8.0
ALPHA_HIGH_HZ = 13.0
ALPHA_WINDOW_SECONDS = 2.0
ALPHA_UPDATE_SECONDS = 0.5
ALPHA_RECORD_SECONDS = 1.0
# 对应 v2.ino 的 startImpedanceMeasurementMode(): LOFF=0x06,
# LOFF_SENSP=0xFF, LOFF_SENSN=0x00。实际为 24 nA、31.2 Hz。
LEADOFF_FREQUENCY_HZ = 31.2
LEADOFF_CURRENT_PEAK_A = 24e-9
IMPEDANCE_WINDOW_SECONDS = 4.0
IMPEDANCE_FILTER_LOW_HZ = 1.0
IMPEDANCE_FILTER_HIGH_HZ = 40.0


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
        rx_buffer = bytearray()
        try:
            self.serial_port = serial.Serial(self.port, baudrate=BAUD_RATE, timeout=0.05)
            with self.lock:
                self.status = "已连接 {}，等待数据".format(self.port)

            while not self.stop_event.is_set():
                waiting = self.serial_port.in_waiting
                chunk = self.serial_port.read(min(waiting, 4096) if waiting else 1)
                if chunk:
                    rx_buffer.extend(chunk)
                    self._parse_available_frames(rx_buffer)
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

    def _parse_available_frames(self, rx_buffer):
        while True:
            header_index = rx_buffer.find(HEADER)
            if header_index < 0:
                # 保留末尾 AA，兼容包头跨越两次 read() 的情况。
                rx_buffer[:] = rx_buffer[-1:] if rx_buffer.endswith(HEADER[:1]) else b""
                return
            if header_index:
                del rx_buffer[:header_index]
            if len(rx_buffer) < FRAME_SIZE:
                return

            if rx_buffer[FRAME_SIZE - 1] != TAIL:
                with self.lock:
                    self.tail_errors += 1
                del rx_buffer[0]
                continue

            values = struct.unpack_from("<{}f".format(CHANNEL_COUNT), rx_buffer, len(HEADER))
            del rx_buffer[:FRAME_SIZE]
            if not np.isfinite(values).all():
                with self.lock:
                    self.invalid_float_frames += 1
                continue

            with self.lock:
                sos = self.filters[self.filter_mode]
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


def main():
    window_size = max(2, int(SAMPLE_RATE * WINDOW_SECONDS))
    channel_names = [
        CHANNEL_NAMES[index] if index < len(CHANNEL_NAMES) else "CH{}".format(index + 1)
        for index in range(CHANNEL_COUNT)
    ]
    
    auto_scale = True
    eye_state = None
    device_mode = "正常采集"
    device_mode_key = "normal"
    mode_error = ""
    app_started_at = time.monotonic()
    state_started_at = None
    mode_started_at = app_started_at
    last_power_update = 0.0
    last_record_time = 0.0
    alpha_powers = [None] * CHANNEL_COUNT
    impedance_kohm = [None] * CHANNEL_COUNT
    state_samples = {
        "睁眼": [[] for _ in range(CHANNEL_COUNT)],
        "闭眼": [[] for _ in range(CHANNEL_COUNT)],
    }
    closed_spans = []
    active_closed_span = None
    records = []
    saved_message = ""
    output_dir = Path(__file__).resolve().parent / "data_save"
    output_path = output_dir / "alpha_comparison_{}.csv".format(
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    eye_buttons = {}
    reader = SerialEEGReader(SERIAL_PORT)

    plt.style.use("dark_background")
    # Windows 常见中文字体优先；不存在的字体会自动跳过，避免标题和状态栏显示方框。
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese_fonts = [
        name for name in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC")
        if name in installed_fonts
    ]
    if chinese_fonts:
        plt.rcParams["font.sans-serif"] = chinese_fonts + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(CHANNEL_COUNT, 1, sharex=True, figsize=(14, 10))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.16, hspace=0.32)
    title_text = fig.suptitle("YuEEG 实时信号检查 | {} Hz | 缓冲窗口 {:.1f} 秒".format(
        SAMPLE_RATE, WINDOW_SECONDS
    ))
    status_text = fig.text(0.01, 0.105, "初始化中…", fontsize=9)
    comparison_text = fig.text(0.01, 0.075, "α 功率比较：等待睁眼/闭眼记录", fontsize=7)
    record_text = fig.text(0.01, 0.045, "记录文件：关闭窗口时自动保存", fontsize=8)
    lines = []
    info_texts = []
    occipital_indices = {
        int(index) for index in OCCIPITAL_CHANNELS.values()
        if index is not None and 0 <= int(index) < CHANNEL_COUNT
    }

    for index, ax in enumerate(axes):
        is_occipital = index in occipital_indices
        color = "#FFD166" if is_occipital else "#45D6C5"
        # α 带通显示时，枕区是观察重点；加粗 O1/Oz/O2，避免被其它通道抢视觉焦点。
        line, = ax.plot([], [], linewidth=1.9 if is_occipital else 0.65, color=color,
                        alpha=1.0 if is_occipital else 0.78)
        lines.append(line)
        info = ax.text(
            0.995, 0.82, "等待数据", transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
        )
        info_texts.append(info)
        name = channel_names[index]
        ax.set_ylabel(name, rotation=0, labelpad=27,
                      color=color, fontweight="bold" if is_occipital else "normal")
        if is_occipital:
            ax.set_facecolor("#20252B")
        ax.grid(True, alpha=0.22)
        ax.set_xlim(0, min(1.0, WINDOW_SECONDS))
    axes[-1].set_xlabel("时间（秒）；幅值单位：{}".format(DISPLAY_UNIT))

    def save_records():
        output_dir.mkdir(parents=True, exist_ok=True)
        export_rows = list(records)
        for state, channels in state_samples.items():
            for channel_index, values in enumerate(channels):
                if values:
                    export_rows.append({
                        "record_type": "summary",
                        "elapsed_seconds": "",
                        "eye_state": state,
                        "channel": channel_names[channel_index],
                        "alpha_power_uV2": float(np.mean(values)),
                        "epochs": len(values),
                    })
        with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            fields = ["record_type", "elapsed_seconds", "eye_state", "channel",
                      "alpha_power_uV2", "epochs"]
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(export_rows)
        return output_path

    def resize_closed_patch(patch, start, end):
        """更新闭眼阴影；Matplotlib 不同版本的 axvspan 返回类型不同。"""
        width = max(0.0, end - start)
        if hasattr(patch, "set_width"):
            # 新版 Matplotlib 返回 Rectangle。
            patch.set_x(start)
            patch.set_width(width)
        else:
            # Matplotlib 3.8 返回 Polygon，使用其顶点更新接口。
            patch.set_xy([[start, 0], [start, 1], [end, 1],
                          [end, 0], [start, 0]])

    def set_eye_state(new_state):
        nonlocal eye_state, state_started_at, last_record_time, active_closed_span
        now = time.monotonic()
        sample_time = reader.sample_time()
        if active_closed_span is not None:
            active_closed_span["end"] = sample_time
            for patch in active_closed_span["patches"]:
                resize_closed_patch(patch, active_closed_span["start"], sample_time)
            active_closed_span = None
        eye_state = new_state
        state_started_at = now if new_state is not None else None
        last_record_time = now
        if new_state == "闭眼":
            patches = [ax.axvspan(sample_time, sample_time, color="#D99A00",
                                  alpha=0.24, zorder=0.2) for ax in axes]
            active_closed_span = {
                "start": sample_time,
                "end": sample_time,
                "patches": patches,
            }
            closed_spans.append(active_closed_span)
        records.append({
            "record_type": "marker",
            "elapsed_seconds": round(sample_time, 3),
            "eye_state": eye_state or "停止记录",
            "channel": "",
            "alpha_power_uV2": "",
            "epochs": "",
        })
        for state, button in eye_buttons.items():
            is_active = state == new_state
            button.label.set_text("{} ({}){}".format(
                state, "O" if state == "睁眼" else "C", " ✓" if is_active else ""
            ))
            button.ax.set_facecolor("#286B45" if is_active else "#333333")
        if eye_buttons:
            fig.canvas.draw_idle()

    def change_device_mode(command, label):
        nonlocal device_mode, device_mode_key, mode_error, impedance_kohm
        nonlocal alpha_powers, mode_started_at
        if not reader.send_command(command):
            mode_error = "串口未就绪，模式命令未发送"
            return
        device_mode = label
        device_mode_key = {b"1": "normal", b"2": "impedance", b"3": "selftest"}[command]
        reader.set_filter_mode(device_mode_key)
        mode_started_at = time.monotonic()
        impedance_kohm = [None] * CHANNEL_COUNT
        alpha_powers = [None] * CHANNEL_COUNT
        mode_error = ""
        # 下位机自检输出不是电极 EEG，停止当前睁闭眼记录并写入模式标记。
        set_eye_state(None)
        records.append({
            "record_type": "mode",
            "elapsed_seconds": round(reader.sample_time(), 3),
            "eye_state": "",
            "channel": label,
            "alpha_power_uV2": "",
            "epochs": "",
        })

    def update(_frame_number):
        nonlocal last_power_update, last_record_time, alpha_powers, impedance_kohm
        data, filtered_data, status, counts, started_at = reader.snapshot()
        valid_frames, tail_errors, invalid_float_frames = counts
        now = time.monotonic()
        data_time = valid_frames / SAMPLE_RATE
        elapsed = max(now - started_at, 1e-9) if started_at is not None else 0
        measured_rate = valid_frames / elapsed if elapsed else 0.0

        values_uv = [values * DISPLAY_SCALE for values in data]
        available_samples = max((values.size for values in data), default=0)
        visible_seconds = min(WINDOW_SECONDS, max(1.0, available_samples / SAMPLE_RATE))
        visible_start = max(0.0, data_time - WINDOW_SECONDS)
        visible_end = max(visible_seconds, data_time)
        for ax in axes:
            ax.set_xlim(visible_start, visible_end)
        for span in list(closed_spans):
            if span is active_closed_span:
                span["end"] = data_time
                for patch in span["patches"]:
                    resize_closed_patch(patch, span["start"], data_time)
            if span["end"] < visible_start:
                for patch in span["patches"]:
                    patch.remove()
                closed_spans.remove(span)
        title_text.set_text(
            "YuEEG 实时信号检查 | {} Hz | 当前显示 {:.1f}/{:.1f} 秒".format(
                SAMPLE_RATE, visible_seconds, WINDOW_SECONDS
            )
        )
        if now - last_power_update >= ALPHA_UPDATE_SECONDS:
            if device_mode_key == "impedance":
                if now - mode_started_at >= IMPEDANCE_WINDOW_SECONDS + ALPHA_UPDATE_SECONDS:
                    impedance_kohm = [estimate_lead_impedance_kohm(values) for values in values_uv]
            else:
                alpha_powers = [alpha_band_power(values) for values in values_uv]
            last_power_update = now

        state_warmup_seconds = ALPHA_WINDOW_SECONDS + ALPHA_UPDATE_SECONDS
        if (eye_state is not None and state_started_at is not None
                and now - state_started_at >= state_warmup_seconds
                and now - last_record_time >= ALPHA_RECORD_SECONDS
                and all(power is not None for power in alpha_powers)):
            elapsed_app = round(data_time, 3)
            for channel_index, power in enumerate(alpha_powers):
                state_samples[eye_state][channel_index].append(power)
                records.append({
                    "record_type": "alpha",
                    "elapsed_seconds": elapsed_app,
                    "eye_state": eye_state,
                    "channel": channel_names[channel_index],
                    "alpha_power_uV2": power,
                    "epochs": 1,
                })
            last_record_time = now

        for index, (ax, line, info, values, display_values) in enumerate(
                zip(axes, lines, info_texts, values_uv, filtered_data)):
            display_start = data_time - display_values.size / SAMPLE_RATE
            display_x = display_start + np.arange(display_values.size) / SAMPLE_RATE
            line.set_data(display_x, display_values)
            label, metrics = channel_quality(values)
            if metrics is None:
                alpha_label = "等待 α 功率"
                info.set_text(label + " | " + alpha_label)
                info.set_color("#BBBBBB")
            else:
                if device_mode_key == "impedance":
                    alpha_label = "Z31.2 {:.3g} kΩ".format(impedance_kohm[index]) if impedance_kohm[index] is not None else "Z 计算中"
                else:
                    alpha_label = "α {:.4g} µV²".format(alpha_powers[index]) if alpha_powers[index] is not None else "α 计算中"
                info.set_text("{} | 原始P-P {:.3g} | 原始RMS {:.3g} | {}".format(
                    label, metrics["p2p"], metrics["rms"], alpha_label
                ))
                info.set_color("#FF6B6B" if label.startswith("异常") else
                               "#FFD166" if label.startswith("可疑") else
                               "#AAB2BD" if label == "待判定" else "#79E495")

            if auto_scale and display_values.size:
                low = float(np.min(display_values))
                high = float(np.max(display_values))
                margin = max((high - low) * 0.12, max(abs(low), abs(high), 1e-12) * 1e-3)
                ax.set_ylim(low - margin, high + margin)
            elif not auto_scale:
                ax.set_ylim(-FIXED_Y_LIMIT_UV, FIXED_Y_LIMIT_UV)

        if device_mode_key == "normal":
            display_low_hz, display_high_hz = FILTER_LOW_HZ, FILTER_HIGH_HZ
        else:
            display_low_hz, display_high_hz = BROADBAND_LOW_HZ, BROADBAND_HIGH_HZ
        view = "固定带通 {:.0f}–{:.0f} Hz".format(display_low_hz, display_high_hz)
        if eye_state is None:
            eye_state_label = "未标记"
        elif state_started_at is not None and now - state_started_at < state_warmup_seconds:
            eye_state_label = "{}（预热 {:.1f}s）".format(
                eye_state, state_warmup_seconds - (now - state_started_at)
            )
        else:
            eye_state_label = eye_state + "记录中"
        status_text.set_text(
            "{} | {} | 有效帧 {} | 接收速率 {:.1f}/{:.0f} Hz | 包尾错误 {} | NaN/Inf {} | "
            "模式：{}{} | 眼状态：{} | N 正常 / T 自检 / I 阻抗 / O 睁眼 / C 闭眼 / Space 停止 / A 自动 / M 固定 ±{} {}".format(
                status, view, valid_frames, measured_rate, SAMPLE_RATE,
                tail_errors, invalid_float_frames, device_mode,
                "（" + mode_error + "）" if mode_error else "", eye_state_label,
                FIXED_Y_LIMIT_UV, DISPLAY_UNIT,
            )
        )
        comparison_parts = []
        for name, channel_index in OCCIPITAL_CHANNELS.items():
            if channel_index is None or not (0 <= int(channel_index) < CHANNEL_COUNT):
                continue
            channel_index = int(channel_index)
            open_values = state_samples["睁眼"][channel_index]
            closed_values = state_samples["闭眼"][channel_index]
            open_mean = "{:.3g}".format(float(np.mean(open_values))) if open_values else "—"
            closed_mean = "{:.3g}".format(float(np.mean(closed_values))) if closed_values else "—"
            comparison_parts.append("{} 睁 {}/闭 {}".format(name, open_mean, closed_mean))
        comparison_text.set_text("α 平均功率 µV²（睁眼/闭眼）：" +
                                 (" | ".join(comparison_parts) if comparison_parts else "先配置 O1/Oz/O2 对应通道"))
        record_text.set_text("记录文件：{}{}".format(
            output_path.name, " | 已保存" if saved_message else " | 关闭窗口自动保存"
        ))
        return lines + info_texts + [status_text]

    def mark_open(_event=None):
        if device_mode_key != "normal":
            return
        set_eye_state("睁眼")

    def mark_closed(_event=None):
        if device_mode_key != "normal":
            return
        set_eye_state("闭眼")

    def set_normal_mode(_event=None):
        change_device_mode(b"1", "正常采集命令已发送")

    def set_self_test_mode(_event=None):
        change_device_mode(b"3", "自检命令已发送（下位机无确认帧）")

    def set_impedance_mode(_event=None):
        change_device_mode(b"2", "阻抗估算（LOFF 24 nA / 31.2 Hz）")

    def stop_recording(_event=None):
        set_eye_state(None)

    def save_now(_event=None):
        nonlocal saved_message
        saved_message = str(save_records())

    def on_key(event):
        nonlocal auto_scale, saved_message
        if event.key and event.key.lower() == "a":
            auto_scale = not auto_scale
        elif event.key and event.key.lower() == "m":
            auto_scale = False
        elif event.key and event.key.lower() == "o":
            mark_open()
        elif event.key and event.key.lower() == "c":
            mark_closed()
        elif event.key in ("space", " "):
            stop_recording()
        elif event.key and event.key.lower() == "s":
            save_now()
        elif event.key and event.key.lower() == "n":
            set_normal_mode()
        elif event.key and event.key.lower() == "t":
            set_self_test_mode()
        elif event.key and event.key.lower() == "i":
            set_impedance_mode()

    button_specs = [
        ("正常采集 (N)", set_normal_mode, 0.04),
        ("内部自检 (T)", set_self_test_mode, 0.16),
        ("阻抗测量 (I)", set_impedance_mode, 0.28),
        ("睁眼 (O)", mark_open, 0.40),
        ("闭眼 (C)", mark_closed, 0.52),
        ("停止 (Space)", stop_recording, 0.64),
        ("保存 (S)", save_now, 0.76),
    ]
    buttons = []
    for label, callback, x_pos in button_specs:
        button_ax = fig.add_axes([x_pos, 0.025, 0.12, 0.035])
        button = Button(button_ax, label)
        button.on_clicked(callback)
        # 保持 Button 引用，避免被垃圾回收。
        buttons.append(button)
        if label.startswith("睁眼"):
            eye_buttons["睁眼"] = button
        elif label.startswith("闭眼"):
            eye_buttons["闭眼"] = button

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda _event: reader.stop())
    animation = FuncAnimation(
        fig, update, interval=ANIMATION_INTERVAL_MS, blit=False,
        cache_frame_data=False,
    )
    reader.start()
    try:
        plt.show()
    finally:
        reader.stop()
        if reader.is_alive():
            reader.join(timeout=1.0)
        try:
            saved_path = save_records()
            logging.info("α 功率记录已保存：%s", saved_path)
        except OSError:
            logging.exception("保存 α 功率记录失败")
        _ = animation
        _ = buttons


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
