# -*- coding: utf-8 -*-
"""实时 EEG 波形与基础信号质量检查器（串口版）。

帧格式、串口参数与共享分析由仓库根目录 ``config.py`` / ``core.py`` 统一定义。
按实际设备修改下方配置。绝对幅值/削顶阈值需结合设备量程校准后再启用。

用法：
    python tools/eeg_waveform.py                 # 8 通道实时检查器
    python tools/eeg_waveform.py --port COM5
"""

import argparse
import logging
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import font_manager
from matplotlib.widgets import Button
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    ALPHA_RECORD_DIRECTORY, ALPHA_RECORD_FILE_PREFIX, ALPHA_RECORD_SECONDS,
    ALPHA_UPDATE_SECONDS, ALPHA_WINDOW_SECONDS,
    ANIMATION_INTERVAL_MS, BROADBAND_HIGH_HZ, BROADBAND_LOW_HZ,
    CHANNEL_COUNT, CHANNEL_NAMES, DEFAULT_PORT, OCCIPITAL_CHANNELS,
    CMD_CONTINUOUS, CMD_IMPEDANCE, CMD_SELFTEST,
    DISPLAY_SCALE, DISPLAY_UNIT, FILTER_HIGH_HZ, FILTER_LOW_HZ,
    FIXED_Y_LIMIT_UV, IMPEDANCE_WINDOW_SECONDS, SAMPLE_RATE, WINDOW_SECONDS,
    WAVEFORM_HOTKEY_AUTO_SCALE, WAVEFORM_HOTKEY_EYES_CLOSED,
    WAVEFORM_HOTKEY_EYES_OPEN, WAVEFORM_HOTKEY_FIXED_SCALE,
    WAVEFORM_HOTKEY_IMPEDANCE, WAVEFORM_HOTKEY_NORMAL,
    WAVEFORM_HOTKEY_SELFTEST, WAVEFORM_BUTTON_X_POSITIONS,
)
from core import (
    SerialEEGReader, alpha_band_power, channel_quality,
    estimate_lead_impedance_kohm,
)

class AlphaRecorder:
    """保存睁闭眼 α 功率样本、标记和汇总 CSV。"""

    FIELDS = ["record_type", "elapsed_seconds", "eye_state", "channel",
              "alpha_power_uV2", "epochs"]

    def __init__(self, output_dir, channel_names):
        self.output_dir = Path(output_dir)
        self.channel_names = channel_names
        self.output_path = self.output_dir / "{}_{}.csv".format(
            ALPHA_RECORD_FILE_PREFIX,
            datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        self.records = []
        self.state_samples = {
            "睁眼": [[] for _ in channel_names],
            "闭眼": [[] for _ in channel_names],
        }

    def mark_state(self, elapsed, state):
        self.records.append({
            "record_type": "marker", "elapsed_seconds": round(elapsed, 3),
            "eye_state": state, "channel": "",
            "alpha_power_uV2": "", "epochs": "",
        })

    def mark_mode(self, elapsed, label):
        self.records.append({
            "record_type": "mode", "elapsed_seconds": round(elapsed, 3),
            "eye_state": "", "channel": label,
            "alpha_power_uV2": "", "epochs": "",
        })

    def record_alpha(self, elapsed, state, powers):
        for index, power in enumerate(powers):
            self.state_samples[state][index].append(power)
            self.records.append({
                "record_type": "alpha", "elapsed_seconds": elapsed,
                "eye_state": state, "channel": self.channel_names[index],
                "alpha_power_uV2": power, "epochs": 1,
            })

    def save(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        export_rows = list(self.records)
        for state, channels in self.state_samples.items():
            for index, values in enumerate(channels):
                if values:
                    export_rows.append({
                        "record_type": "summary", "elapsed_seconds": "",
                        "eye_state": state, "channel": self.channel_names[index],
                        "alpha_power_uV2": float(np.mean(values)),
                        "epochs": len(values),
                    })
        with self.output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(export_rows)
        return self.output_path

def main(port=None):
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
    closed_spans = []
    active_closed_span = None
    output_dir = PROJECT_ROOT / ALPHA_RECORD_DIRECTORY
    recorder = AlphaRecorder(output_dir, channel_names)
    eye_buttons = {}
    reader = SerialEEGReader(port or DEFAULT_PORT)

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
    record_text = fig.text(0.01, 0.045, "关闭窗口时自动保存 α 记录", fontsize=8)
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
        if eye_state is not None:
            recorder.mark_state(sample_time, eye_state)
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
        device_mode_key = {
            CMD_CONTINUOUS: "normal", CMD_IMPEDANCE: "impedance",
            CMD_SELFTEST: "selftest",
        }[command]
        reader.set_filter_mode(device_mode_key)
        mode_started_at = time.monotonic()
        impedance_kohm = [None] * CHANNEL_COUNT
        alpha_powers = [None] * CHANNEL_COUNT
        mode_error = ""
        # 下位机自检输出不是电极 EEG，停止当前睁闭眼记录并写入模式标记。
        set_eye_state(None)
        recorder.mark_mode(reader.sample_time(), label)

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
            recorder.record_alpha(elapsed_app, eye_state, alpha_powers)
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
            "模式：{}{} | 眼状态：{} | {} 正常 / {} 自检 / {} 阻抗 / {} 睁眼 / {} 闭眼 / {} 自动 / {} 固定 ±{} {}".format(
                status, view, valid_frames, measured_rate, SAMPLE_RATE,
                tail_errors, invalid_float_frames, device_mode,
                "（" + mode_error + "）" if mode_error else "", eye_state_label,
                WAVEFORM_HOTKEY_NORMAL.upper(), WAVEFORM_HOTKEY_SELFTEST.upper(),
                WAVEFORM_HOTKEY_IMPEDANCE.upper(), WAVEFORM_HOTKEY_EYES_OPEN.upper(),
                WAVEFORM_HOTKEY_EYES_CLOSED.upper(), WAVEFORM_HOTKEY_AUTO_SCALE.upper(),
                WAVEFORM_HOTKEY_FIXED_SCALE.upper(),
                FIXED_Y_LIMIT_UV, DISPLAY_UNIT,
            )
        )
        comparison_parts = []
        for name, channel_index in OCCIPITAL_CHANNELS.items():
            if channel_index is None or not (0 <= int(channel_index) < CHANNEL_COUNT):
                continue
            channel_index = int(channel_index)
            open_values = recorder.state_samples["睁眼"][channel_index]
            closed_values = recorder.state_samples["闭眼"][channel_index]
            open_mean = "{:.3g}".format(float(np.mean(open_values))) if open_values else "—"
            closed_mean = "{:.3g}".format(float(np.mean(closed_values))) if closed_values else "—"
            comparison_parts.append("{} 睁 {}/闭 {}".format(name, open_mean, closed_mean))
        comparison_text.set_text("α 平均功率 µV²（睁眼/闭眼）：" +
                                 (" | ".join(comparison_parts) if comparison_parts else "先配置 O1/Oz/O2 对应通道"))
        record_text.set_text("α 记录：{}（关闭窗口自动保存）".format(
            recorder.output_path.name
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
        change_device_mode(CMD_CONTINUOUS, "正常采集命令已发送")

    def set_self_test_mode(_event=None):
        change_device_mode(CMD_SELFTEST, "自检命令已发送（下位机无确认帧）")

    def set_impedance_mode(_event=None):
        change_device_mode(CMD_IMPEDANCE, "阻抗估算（LOFF 24 nA / 31.2 Hz）")

    def on_key(event):
        nonlocal auto_scale
        if not event.key:
            return
        key = event.key.lower()
        if key == WAVEFORM_HOTKEY_AUTO_SCALE:
            auto_scale = True
        elif key == WAVEFORM_HOTKEY_FIXED_SCALE:
            auto_scale = False
        elif key == WAVEFORM_HOTKEY_EYES_OPEN:
            mark_open()
        elif key == WAVEFORM_HOTKEY_EYES_CLOSED:
            mark_closed()
        elif key == WAVEFORM_HOTKEY_NORMAL:
            set_normal_mode()
        elif key == WAVEFORM_HOTKEY_SELFTEST:
            set_self_test_mode()
        elif key == WAVEFORM_HOTKEY_IMPEDANCE:
            set_impedance_mode()

    button_specs = [
        ("正常采集 ({})".format(WAVEFORM_HOTKEY_NORMAL.upper()), set_normal_mode),
        ("内部自检 ({})".format(WAVEFORM_HOTKEY_SELFTEST.upper()), set_self_test_mode),
        ("阻抗测量 ({})".format(WAVEFORM_HOTKEY_IMPEDANCE.upper()), set_impedance_mode),
        ("睁眼 ({})".format(WAVEFORM_HOTKEY_EYES_OPEN.upper()), mark_open),
        ("闭眼 ({})".format(WAVEFORM_HOTKEY_EYES_CLOSED.upper()), mark_closed),
    ]
    buttons = []
    for (label, callback), x_pos in zip(button_specs, WAVEFORM_BUTTON_X_POSITIONS):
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
            output_path = recorder.save()
            logging.info("α 功率记录已保存：%s", output_path)
        except OSError:
            logging.exception("保存 α 功率记录失败")
        _ = animation
        _ = buttons


def build_parser():
    parser = argparse.ArgumentParser(description="YuEEG 实时波形查看")
    parser.add_argument(
        "--port", default=None, help="串口号，默认 {}".format(DEFAULT_PORT)
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    arguments = build_parser().parse_args()
    main(arguments.port)
