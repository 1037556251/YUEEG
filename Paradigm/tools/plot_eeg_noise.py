# -*- coding: utf-8 -*-
"""绘制单试次 EEG 波形与频谱，辅助检查采集噪声。

运行示例：
    py -3 tools/plot_eeg_noise.py
    py -3 tools/plot_eeg_noise.py data_save/piano_compare/wwx/piano_circles_1.npz
"""

import argparse
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


def _font(size, bold=False):
    candidates = (
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _batch_output_directory(data_path):
    """按采集文件名末尾编号返回批次图像目录。"""
    match = re.search(r"_(\d+)$", Path(data_path).stem)
    batch_name = "batch_{}".format(match.group(1)) if match else "batch_unlabeled"
    return Path(data_path).parent / "analysis" / batch_name


def choose_dataset(data_directory):
    """交互选择一份钢琴采集 NPZ 数据。"""
    paths = sorted(
        (path for path in data_directory.rglob("piano_*.npz")
         if "analysis" not in path.parts),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if data_directory.is_dir() else []
    if not paths:
        raise FileNotFoundError("没有找到钢琴采集数据：{}".format(data_directory))
    print("可绘制噪声检查图的数据集：")
    for index, path in enumerate(paths, 1):
        try:
            label = path.relative_to(ROOT)
        except ValueError:
            label = path
        print("  {}) {}".format(index, label))
    while True:
        try:
            selected = input("选择数据集序号（q 退出）：").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if selected.casefold() == "q":
            return None
        if selected.isdigit() and 1 <= int(selected) <= len(paths):
            return paths[int(selected) - 1]
        print("请输入 1 到 {} 之间的序号，或输入 q 退出。".format(len(paths)))


def _trial_list(events, eeg_length, sample_start, fs, latency, target_count):
    ends = {event.get("trial_id"): int(event["sample_index"])
            for event in events if event.get("event") == "trial_end"
            and event.get("trial_id") is not None}
    grouped = {index: [] for index in range(target_count)}
    for event in events:
        if event.get("event") != "trial_start":
            continue
        trial_id = event.get("trial_id")
        target = event.get("true_index", event.get("target_index"))
        if trial_id not in ends or target is None or not 0 <= int(target) < target_count:
            continue
        begin = int(event["sample_index"]) - sample_start
        finish = ends[trial_id] - sample_start
        start = begin + int(round(latency * fs))
        if begin < 0 or finish > eeg_length or finish - start < int(fs):
            continue
        grouped[int(target)].append((trial_id, start, finish, begin))
    return grouped


def _welch(signal, fs):
    """用 NumPy 实现 Hann 窗周期图，返回 V²/Hz。"""
    signal = np.asarray(signal, dtype=np.float64)
    nperseg = min(signal.size, int(round(3 * fs)))
    if nperseg < 16:
        raise ValueError("单次 EEG 数据过短，无法绘制频谱")
    step = max(1, nperseg // 2)
    window = np.hanning(nperseg)
    scale = fs * np.sum(window * window)
    segments = []
    for start in range(0, signal.size - nperseg + 1, step):
        segment = signal[start:start + nperseg]
        segment = segment - np.mean(segment)
        spectrum = np.abs(np.fft.rfft(segment * window, n=4096)) ** 2 / scale
        if spectrum.size > 2:
            spectrum[1:-1] *= 2
        segments.append(spectrum)
    if not segments:
        segment = signal[:nperseg] - np.mean(signal[:nperseg])
        spectrum = np.abs(np.fft.rfft(segment * window, n=4096)) ** 2 / scale
        if spectrum.size > 2:
            spectrum[1:-1] *= 2
        segments = [spectrum]
    return np.fft.rfftfreq(4096, 1.0 / fs), np.mean(segments, axis=0)


def _draw_line(draw, points, color, width=2):
    if len(points) > 1:
        draw.line(points, fill=color, width=width, joint="curve")


def _plot_panel(draw, bounds, x_values, series, x_min, x_max, y_min, y_max,
                x_ticks, y_ticks, colors, x_label, y_label, font):
    left, top, right, bottom = bounds
    plot_left, plot_top = left + 62, top + 12
    plot_right, plot_bottom = right - 12, bottom - 37
    draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline="#777777")
    for value in x_ticks:
        x = plot_left + (value - x_min) / (x_max - x_min) * (plot_right - plot_left)
        draw.line((x, plot_top, x, plot_bottom), fill="#e6e6e6", width=1)
        label = "{:g}".format(float(value))
        draw.text((x - 8, plot_bottom + 5), label, fill="#333333", font=font)
    for value in y_ticks:
        y = plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
        draw.line((plot_left, y, plot_right, y), fill="#ededed", width=1)
        draw.text((left + 3, y - 7), "{:.0f}".format(value), fill="#333333", font=font)
    for values, color in zip(series, colors):
        points = []
        for xval, yval in zip(x_values, values):
            if x_min <= xval <= x_max and y_min <= yval <= y_max:
                px = plot_left + (xval - x_min) / (x_max - x_min) * (plot_right - plot_left)
                py = plot_bottom - (yval - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
                points.append((int(px), int(py)))
            else:
                if len(points) > 1:
                    _draw_line(draw, points, color)
                points = []
        _draw_line(draw, points, color)
    draw.text(((plot_left + plot_right) // 2 - 35, bottom - 19), x_label,
              fill="#222222", font=font)
    draw.text((left + 4, top - 4), y_label, fill="#222222", font=font)


def _write_target_snr_chart(roots, frequencies, snr_by_target, trial_count,
                           output_path):
    """绘制目标频率相对邻频背景的多试次平均 SNR。"""
    width, height = 1400, 620
    left, right, top, bottom = 100, 1180, 100, 490
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, font, small_font = _font(24, True), _font(17), _font(14)
    draw.text((28, 20), "目标频率相对邻频背景 SNR（{} 个试次平均功率谱）".format(
        trial_count), fill="#111111", font=title_font)
    all_values = [value for group in snr_by_target for value in group]
    y_min = min(-10.0, float(np.floor(min(all_values, default=0) / 5) * 5))
    y_max = max(10.0, float(np.ceil(max(all_values, default=0) / 5) * 5))
    if y_max <= y_min:
        y_max = y_min + 10

    def y_pos(value):
        return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

    step = 5.0
    tick = np.ceil(y_min / step) * step
    while tick <= y_max:
        y = y_pos(tick)
        draw.line((left, y, right, y), fill="#e2e5e8", width=1)
        draw.text((left - 12, y - 9), "{:.0f}".format(tick),
                  anchor="rm", fill="#333333", font=small_font)
        tick += step
    if y_min <= 0 <= y_max:
        y0 = y_pos(0)
        draw.line((left, y0, right, y0), fill="#555555", width=2)

    colors = ("#2878b5", "#e87522", "#37954a")
    group_width = (right - left) / max(1, len(roots))
    bar_width = min(42, group_width / 5)
    for index, root in enumerate(roots):
        center = left + (index + 0.5) * group_width
        for channel_index, value in enumerate(snr_by_target[index]):
            x = center + (channel_index - 1) * bar_width
            y = y_pos(value)
            y0 = y_pos(0) if y_min <= 0 <= y_max else bottom
            draw.rectangle((x - bar_width * 0.38, min(y, y0),
                            x + bar_width * 0.38, max(y, y0)),
                           fill=colors[channel_index])
            draw.text((x, min(y, y0) - 17), "{:.1f}".format(value),
                      anchor="ms", fill="#333333", font=small_font)
        draw.text((center, bottom + 10), str(root), anchor="mt",
                  fill="#222222", font=font)
        draw.text((center, bottom + 34), "{:.3f} Hz".format(
            frequencies[index]), anchor="mt", fill="#222222", font=small_font)

    draw.line((left, top, left, bottom), fill="#333333", width=2)
    draw.line((left, bottom, right, bottom), fill="#333333", width=2)
    draw.text((25, top - 25), "SNR (dB)", fill="#222222", font=font)
    draw.text((width - 190, 105), "通道", fill="#222222", font=font)
    for channel_index, name in enumerate(("O1", "Oz", "O2")):
        y = 145 + channel_index * 34
        draw.rectangle((width - 185, y, width - 165, y + 16), fill=colors[channel_index])
        draw.text((width - 155, y - 2), name, fill="#222222", font=small_font)
    draw.text((28, 575), "SNR = 目标频率 ±0.5 Hz 内功率 / 目标两侧 1.5–4 Hz 邻频背景中位功率；正值表示目标频带高于邻频背景。",
              fill="#444444", font=small_font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def plot_noise_overview(path, output_path, seed=None, selection_index=0,
                       trial_count=10, print_summary=True,
                       write_target_snr=True):
    with np.load(path, allow_pickle=False) as archive:
        raw = np.asarray(archive["eeg_raw"], dtype=np.float64)
        filtered = np.asarray(archive["eeg"], dtype=np.float64)
        fs = float(archive["sample_rate"].item())
        metadata = json.loads(str(archive["metadata_json"].item()))
        events = json.loads(str(archive["events_json"].item()))
        channel_indices = np.asarray(archive["channel_indices"], dtype=int).tolist()

    # 新采集文件已完成陷波和带通；旧文件从原始 EEG 补做相同滤波。
    filter_description = str(metadata.get("eeg", "")).lower()
    has_bandpass = "bandpass" in filter_description or "带通" in filter_description
    if not has_bandpass:
        low_hz = config.PIANO_COMPARE_BANDPASS_LOW_HZ
        high_hz = config.PIANO_COMPARE_BANDPASS_HIGH_HZ
        if not 0 < low_hz < high_hz < fs / 2:
            raise ValueError("带通频率必须位于 0 至奈奎斯特频率之间")
        if not 0 < config.SSVEP_NOTCH_FREQ_HZ < fs / 2:
            raise ValueError("50 Hz 陷波频率必须低于奈奎斯特频率")
        notch_b, notch_a = iirnotch(
            config.SSVEP_NOTCH_FREQ_HZ, config.SSVEP_NOTCH_QUALITY_FACTOR, fs=fs
        )
        notch_sos = tf2sos(notch_b, notch_a)
        bandpass_sos = butter(
            4, (low_hz, high_hz), btype="bandpass", fs=fs, output="sos"
        )
        try:
            filtered = sosfiltfilt(notch_sos, raw, axis=1)
            filtered = sosfiltfilt(bandpass_sos, filtered, axis=1)
        except ValueError as error:
            raise ValueError("NPZ EEG 数据过短，无法执行零相位带通滤波：{}".format(error))

    roots = metadata.get("target_roots")
    if roots is None:
        roots = np.asarray(np.load(path, allow_pickle=False)["target_roots"]).tolist()
    frequencies = metadata.get("target_frequencies_hz")
    if frequencies is None:
        frequencies = np.asarray(
            np.load(path, allow_pickle=False)["target_frequencies_hz"]
        ).tolist()
    frequencies = np.asarray(frequencies, dtype=float)
    trial_duration = float(metadata.get(
        "trial_duration_seconds", config.SSVEP_TRIAL_DURATION_SECONDS
    ))
    display_start_seconds = float(config.EEG_NOISE_PLOT_START_SECONDS)
    display_end_seconds = float(config.EEG_NOISE_PLOT_END_SECONDS)
    if display_start_seconds < 0 or display_end_seconds <= display_start_seconds:
        raise ValueError("噪声图时间段必须满足 0 ≤ 起点 < 终点")
    if len(roots) != len(frequencies):
        raise ValueError("数据集中的目标名称与频率数量不一致")
    positions = {int(channel): row for row, channel in enumerate(channel_indices)}
    occipital = [(name, config.OCCIPITAL_CHANNELS[name])
                 for name in ("O1", "Oz", "O2")
                 if config.OCCIPITAL_CHANNELS[name] in positions]
    if len(occipital) != 3:
        raise ValueError("数据集需同时包含 O1、Oz、O2 才能生成枕区噪声检查图")
    sample_start = int(metadata.get("sample_start_index", 0))
    latency = float(metadata.get("visual_latency_seconds", 0.0))
    grouped = _trial_list(events, raw.shape[1], sample_start, fs, latency, len(roots))
    missing = ["{}（{} 次）".format(roots[i], len(trials))
               for i, trials in grouped.items() if len(trials) < trial_count]
    if missing:
        raise ValueError("每个目标至少需要 {} 个完整试次；当前不足：{}".format(
            trial_count, "、".join(missing)))
    rng = random.Random(seed)
    selected_trials = [rng.sample(grouped[i], trial_count)
                       for i in range(len(roots))]
    selected = [trials[selection_index] for trials in selected_trials]

    width, header, row_height = 1800, 94, 205
    height = header + row_height * len(roots) + 60
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = _font(25, True), _font(17), _font(14)
    colors = ("#2878b5", "#e87522", "#37954a")
    bandpass_label = "{:.1f}–{:.1f} Hz 带通".format(
        config.PIANO_COMPARE_BANDPASS_LOW_HZ,
        config.PIANO_COMPARE_BANDPASS_HIGH_HZ,
    )
    notch_label = "{:.1f} Hz 陷波".format(config.SSVEP_NOTCH_FREQ_HZ)
    draw.text((28, 16), "EEG 单次噪声检查：刺激后 {:.1f}–{:.1f} 秒波形与滤波前后频谱".format(
        display_start_seconds, display_end_seconds),
              fill="#111111", font=title_font)
    draw.text((28, 55), "数据：{}  |  Fs={:.0f} Hz  |  仅使用刺激后 {:.1f}–{:.1f} 秒；波形为滤波后信号（蓝=O1、橙=Oz、绿=O2）。".format(
        Path(path).name, fs, display_start_seconds, display_end_seconds), fill="#333333", font=small_font)
    draw.text((55, 78), "滤波后时域波形（µV；O1/Oz/O2）", fill="#222222", font=label_font)
    draw.text((930, 78), "枕区平均功率谱（当前单次；蓝=原始，橙={} + {}后）".format(
        notch_label, bandpass_label), fill="#222222", font=label_font)
    summary = []
    target_snr_by_target = []
    for index, (trial_id, start, finish, trial_begin) in enumerate(selected):
        y0 = header + index * row_height
        draw.rectangle((18, y0, width - 18, y0 + row_height - 7), outline="#d6d6d6")
        label = "{}  {:.3f} Hz  |  试次 {}".format(roots[index], frequencies[index], trial_id)
        draw.text((27, y0 + 5), label, fill="#111111", font=label_font)
        display_start = trial_begin + int(round(display_start_seconds * fs))
        display_finish = min(
            finish, trial_begin + int(round(display_end_seconds * fs))
        )
        if display_finish - display_start < int(round((display_end_seconds-display_start_seconds) * fs)):
            raise ValueError("试次 {} 未覆盖配置的完整分析时间段".format(trial_id))
        elapsed = (np.arange(display_start, display_finish) - trial_begin) / fs
        raw_series, raw_psd, filtered_psd = [], [], []
        channel_metrics = []
        channel_snr = []
        freq_bins = None
        for name, channel_index in occipital:
            row = positions[channel_index]
            signal = filtered[row, display_start:display_finish] * 1e6
            centered = signal - np.median(signal)
            raw_series.append(centered)
            channel_metrics.append((name, float(np.sqrt(np.mean(centered ** 2))),
                                    float(np.percentile(signal, 99) - np.percentile(signal, 1))))
            raw_frequency, raw_power = _welch(
                raw[row, display_start:display_finish], fs
            )
            _, filtered_power = _welch(
                filtered[row, display_start:display_finish], fs
            )
            raw_psd.append(raw_power * 1e12)
            filtered_psd.append(filtered_power * 1e12)

            # SNR 汇总图单独使用抽取的多试次平均功率谱。
            filtered_trial_psd = []
            for _, _, trial_finish, trial_begin in selected_trials[index]:
                trial_display_start = trial_begin + int(round(display_start_seconds * fs))
                trial_display_finish = min(
                    trial_finish,
                    trial_begin + int(round(display_end_seconds * fs)),
                )
                expected = int(round((display_end_seconds-display_start_seconds) * fs))
                if trial_display_finish - trial_display_start < expected:
                    continue
                _, filtered_power = _welch(
                    filtered[row, trial_display_start:trial_display_finish], fs
                )
                filtered_trial_psd.append(filtered_power)
            if len(filtered_trial_psd) != trial_count:
                raise ValueError("目标 {} 的所选试次未全部覆盖配置的分析时间段".format(roots[index]))
            freq_bins = raw_frequency
            mean_filtered_power = np.mean(filtered_trial_psd, axis=0)
            target_frequency = float(frequencies[index])
            target_mask = np.abs(freq_bins - target_frequency) <= 0.5
            background_mask = (
                ((freq_bins >= target_frequency - 4.0) &
                 (freq_bins <= target_frequency - 1.5)) |
                ((freq_bins >= target_frequency + 1.5) &
                 (freq_bins <= target_frequency + 4.0))
            )
            if np.any(target_mask) and np.any(background_mask):
                target_power = float(np.mean(mean_filtered_power[target_mask]))
                background_power = float(np.median(mean_filtered_power[background_mask]))
                channel_snr.append(10 * np.log10(
                    (target_power + 1e-30) / (background_power + 1e-30)
                ))
            else:
                channel_snr.append(float("nan"))
        target_snr_by_target.append(channel_snr)
        all_values = np.concatenate(raw_series)
        limit = max(20.0, float(np.percentile(np.abs(all_values), 99.5)))
        time_x = np.arange(len(elapsed))
        time_seconds = elapsed[0] + time_x / fs
        time_ticks = (display_start_seconds, display_end_seconds)
        _plot_panel(draw, (25, y0 + 52, 890, y0 + row_height - 12), time_seconds,
                    raw_series, display_start_seconds, display_end_seconds,
                    -limit, limit, time_ticks, np.linspace(-limit, limit, 5),
                    colors, "刺激后时间（s）", "振幅（µV）", small_font)
        # 在时间图上方标出通道统计，帮助发现离群的大幅波动。
        stat_text = "   ".join("{} RMS {:.1f} / P99-P1 {:.1f} µV".format(n, rms, p98)
                                for n, rms, p98 in channel_metrics)
        draw.text((87, y0 + 31), stat_text, fill="#555555", font=small_font)
        # 对三个枕区通道的线性功率先取平均，再转 dB，滤波前后只保留两条线。
        spec_lines = [
            10 * np.log10(np.maximum(np.mean(np.asarray(raw_psd), axis=0), 1e-20)),
            10 * np.log10(np.maximum(np.mean(np.asarray(filtered_psd), axis=0), 1e-20)),
        ]
        low = 0.0
        high = min(45.0, fs / 2.0)
        mask = (freq_bins >= low) & (freq_bins <= high)
        spec_values = np.concatenate([line[mask] for line in spec_lines])
        y_min = float(np.floor(np.percentile(spec_values, 1) / 10) * 10)
        y_max = float(np.ceil(np.percentile(spec_values, 99) / 10) * 10)
        if y_max - y_min < 20:
            y_min -= 10
            y_max += 10
        _plot_panel(draw, (925, y0 + 30, 1775, y0 + row_height - 12), freq_bins,
                    spec_lines, low, high, y_min, y_max,
                    (0, 10, 20, 30, 40, 45),
                    np.linspace(y_min, y_max, 5),
                    ("#2878b5", "#e87522"),
                    "频率（Hz）", "dB µV²/Hz", small_font)
        target_x = 925 + 62 + (frequencies[index] - low) / (high - low) * (1775 - 925 - 74)
        draw.line((target_x, y0 + 43, target_x, y0 + row_height - 50), fill="#dd2222", width=2)
        if low <= config.SSVEP_NOTCH_FREQ_HZ <= high:
            notch_x = 925 + 62 + (config.SSVEP_NOTCH_FREQ_HZ-low)/(high-low)*(1775-925-74)
            draw.line((notch_x, y0 + 43, notch_x, y0 + row_height - 50),
                      fill="#222222", width=1)
        summary.append((index, trial_id, channel_metrics))

    notch_note = (
        "黑线={:.1f} Hz 陷波频率。".format(config.SSVEP_NOTCH_FREQ_HZ)
        if config.SSVEP_NOTCH_FREQ_HZ <= 45.0 else
        "{:.1f} Hz 陷波频率在当前频谱显示范围外。".format(
            config.SSVEP_NOTCH_FREQ_HZ
        )
    )
    draw.text((28, height - 42), "频谱显示 0–45 Hz；红线=目标频率；{}左侧为滤波后波形，右侧显示当前单次的枕区平均原始与滤波后频谱。".format(
        notch_note),
              fill="#333333", font=small_font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    snr_path = output_path.with_name(output_path.stem + "_target_snr.png")
    if write_target_snr:
        _write_target_snr_chart(
            roots, frequencies, target_snr_by_target, trial_count, snr_path
        )
    if print_summary:
        print("已保存噪声检查图：{}".format(output_path))
        if write_target_snr:
            print("已保存目标频率 SNR 图：{}".format(snr_path))
        print("随机抽样 {} 组中的第 {} 组；枕区去中位数 RMS 与 P99-P1 振幅范围：".format(
            trial_count, selection_index + 1))
        for index, trial_id, metrics in summary:
            detail = "；".join("{} RMS {:.2f} µV，P99-P1 {:.2f} µV".format(name, rms, p98)
                               for name, rms, p98 in metrics)
            print("  {} {:.3f} Hz，试次 {}：{}".format(roots[index], frequencies[index], trial_id, detail))
    return output_path


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", help="采集数据 NPZ 文件；省略时交互选择")
    parser.add_argument("--output", help="输出 PNG 路径；默认按批次保存到数据旁的 analysis 子文件夹")
    parser.add_argument("--seed", type=int, help="随机抽样种子，便于复现同一组试次")
    parser.add_argument("--count", type=int, default=10,
                        help="每个目标随机抽取的试次数，默认 10（生成同数目的图）")
    args = parser.parse_args(argv)
    path = (Path(args.data).expanduser().resolve() if args.data else
            choose_dataset(ROOT / config.PIANO_COMPARE_DATA_DIRECTORY))
    if path is None:
        print("已取消。")
        return 0
    if not path.is_file():
        parser.error("找不到数据文件：{}".format(path))
    if args.output:
        output = Path(args.output).expanduser().resolve()
        base_name = output.stem
    else:
        base_name = path.stem
        if base_name.startswith("piano_"):
            base_name = base_name[len("piano_"):]
        output = _batch_output_directory(path) / (base_name + ".png")
    if args.count < 1:
        parser.error("--count 必须大于 0")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 32)
    for figure_index in range(args.count):
        figure_path = output
        if args.count > 1:
            figure_path = output.with_name("{}_{:02d}.png".format(
                base_name, figure_index + 1))
        plot_noise_overview(path, figure_path, seed=seed,
                            selection_index=figure_index, trial_count=args.count,
                            print_summary=(figure_index == 0),
                            write_target_snr=(figure_index == 0))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("噪声检查图绘制失败：{}".format(error), file=sys.stderr)
        raise SystemExit(2)
