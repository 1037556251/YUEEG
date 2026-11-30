# -*- coding: utf-8 -*-
"""绘制钢琴 SSVEP EEG 数据集的诱发频率功率谱图。

直接运行会交互选择 data_save/piano_compare 下的 NPZ 数据集：
    py -3 tools/plot_eeg_dataset.py
"""

import argparse
import json
import math
from pathlib import Path
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


def choose_dataset(data_directory):
    """交互选择一份采集数据。"""
    paths = sorted(
        (path for path in data_directory.rglob("piano_*.npz")
         if "analysis" not in path.parts),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if data_directory.is_dir() else []
    if not paths:
        raise FileNotFoundError("没有找到钢琴采集数据：{}".format(data_directory))
    print("可分析的数据集：")
    for index, path in enumerate(paths, 1):
        print("  {}) {}".format(index, path.relative_to(ROOT)))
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


def load_dataset(path):
    """读取 NPZ 内的 EEG、采样率、通道和试次事件。"""
    with np.load(path, allow_pickle=False) as archive:
        signal_key = "eeg"
        if signal_key not in archive:
            raise ValueError("{} 中没有 {} 数据".format(path, signal_key))
        eeg = np.asarray(archive[signal_key], dtype=np.float64)
        sample_rate = float(archive["sample_rate"].item())
        metadata = json.loads(str(archive["metadata_json"].item())) \
            if "metadata_json" in archive else {}
        events = json.loads(str(archive["events_json"].item())) \
            if "events_json" in archive else []
        channel_indices = np.asarray(
            archive["channel_indices"], dtype=int
        ).tolist() if "channel_indices" in archive else metadata.get(
            "channel_indices", list(range(eeg.shape[0]))
        )
    if eeg.ndim != 2:
        raise ValueError("EEG 数据应为 (通道数, 时间点数)，实际形状：{}".format(eeg.shape))
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("数据集采样率无效：{}".format(sample_rate))
    if len(channel_indices) != eeg.shape[0]:
        channel_indices = list(range(eeg.shape[0]))
    return eeg, sample_rate, channel_indices, metadata, events


def channel_label(index):
    if 0 <= index < len(config.CHANNEL_NAMES):
        return "CH{} · {}".format(index + 1, config.CHANNEL_NAMES[index])
    return "CH{}".format(index + 1)


def plot_target_power_spectra(eeg, sample_rate, channel_indices, metadata,
                             events, dataset_path, output_directory,
                             trial_count=10):
    """随机抽取若干个不重复的完整试次，分别绘制单次功率谱。"""
    target_frequencies = np.asarray(
        metadata.get("target_frequencies_hz", ()), dtype=float
    )
    target_labels = metadata.get("target_roots", ())
    if target_frequencies.size == 0 or len(target_labels) != len(target_frequencies):
        raise ValueError("数据集缺少目标频率映射，无法计算 SSVEP 功率谱")

    channel_positions = {int(index): position
                         for position, index in enumerate(channel_indices)}
    occipital_indices = [config.OCCIPITAL_CHANNELS[name]
                         for name in ("O1", "Oz", "O2")
                         if config.OCCIPITAL_CHANNELS[name] in channel_positions]
    if not occipital_indices:
        raise ValueError("数据集不含 O1、Oz、O2 通道")

    trial_ends = {
        event.get("trial_id"): int(event["sample_index"])
        for event in events if event.get("event") == "trial_end"
        and event.get("trial_id") is not None
    }
    sample_start_index = int(metadata.get("sample_start_index", 0))
    latency = float(metadata.get(
        "online_window_start_offset_seconds",
        metadata.get("visual_latency_seconds", config.PIANO_COMPARE_LATENCY_SECONDS),
    ))
    trials = []
    for event in events:
        if event.get("event") != "trial_start":
            continue
        trial_id = event.get("trial_id")
        target_index = event.get("true_index", event.get("target_index"))
        if (trial_id not in trial_ends or target_index is None or
                not 0 <= int(target_index) < len(target_frequencies)):
            continue
        start_index = int(event["sample_index"]) + int(round(
            latency * sample_rate
        ))
        end_index = trial_ends[trial_id]
        offset_start = start_index - sample_start_index
        offset_end = end_index - sample_start_index
        if (offset_start < 0 or offset_end > eeg.shape[1] or
                offset_end - offset_start < int(sample_rate)):
            continue
        trials.append((
            trial_id, int(target_index), eeg[:, offset_start:offset_end]
        ))

    trials_by_target = {index: [] for index in range(len(target_frequencies))}
    for trial in trials:
        trials_by_target[trial[1]].append(trial)
    insufficient = [
        "{}: {} 次".format(target_labels[index], len(targets))
        for index, targets in trials_by_target.items()
        if len(targets) < trial_count
    ]
    if insufficient:
        raise ValueError(
            "每个目标至少需要 {} 个完整试次；当前数量：{}".format(
                trial_count, "、".join(insufficient)
            )
        )
    rng = random.SystemRandom()
    selected_by_target = {
        index: rng.sample(targets, trial_count)
        for index, targets in trials_by_target.items()
    }
    print("每个目标随机抽取 {} 次，共 {} 个不重复试次：".format(
        trial_count, trial_count * len(target_frequencies)
    ))
    for index, targets in selected_by_target.items():
        print("  {} ({:.3f} Hz): {}".format(
            target_labels[index], target_frequencies[index],
            "、".join(item[0] for item in targets),
        ))

    frequency_min = 7.0
    frequency_max = min(30.0, sample_rate / 2.0)
    nfft = max(4096, 2 ** int(math.ceil(math.log2(3.0 * sample_rate))))
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    output_paths = []
    for figure_number in range(trial_count):
        figure, axes = plt.subplots(
            len(target_frequencies), 1,
            figsize=(14, max(8, 2.0 * len(target_frequencies))),
            sharex=True, squeeze=False,
        )
        axes = axes[:, 0]
        for target_index, axis in enumerate(axes):
            trial_id, _, trial = selected_by_target[target_index][figure_number]
            nperseg = min(trial.shape[1], int(round(3.0 * sample_rate)))
            channel_spectra = []
            frequency_bins = None
            for original_index in occipital_indices:
                signal = trial[channel_positions[original_index]]
                frequency_bins, power = welch(
                    signal, fs=sample_rate, window="hann", nperseg=nperseg,
                    nfft=nfft, detrend="constant", scaling="density",
                )
                channel_spectra.append(power)
            power = np.asarray(channel_spectra)
            frequency_mask = (
                (frequency_bins >= frequency_min) &
                (frequency_bins <= frequency_max)
            )
            background_mask = frequency_mask.copy()
            for target_frequency in target_frequencies:
                background_mask &= np.abs(frequency_bins - target_frequency) > 0.5
            if np.count_nonzero(background_mask) < 5:
                background_mask = frequency_mask
            background_power = np.median(
                power[:, background_mask], axis=1, keepdims=True
            )
            relative_power_db = 10.0 * np.log10(np.maximum(
                power[:, frequency_mask] /
                np.maximum(background_power, np.finfo(np.float64).tiny),
                np.finfo(np.float64).tiny,
            ))
            shown_frequencies = frequency_bins[frequency_mask]
            for channel_position, original_index in enumerate(occipital_indices):
                axis.plot(
                    shown_frequencies, relative_power_db[channel_position],
                    label=channel_label(original_index),
                    color=colors[channel_position % len(colors)], linewidth=1.0,
                )
            target_frequency = target_frequencies[target_index]
            axis.axvspan(
                max(frequency_min, target_frequency - 0.5),
                min(frequency_max, target_frequency + 0.5),
                color="red", alpha=0.08, linewidth=0,
            )
            axis.axvline(target_frequency, color="red", linestyle="--",
                         linewidth=0.9, alpha=0.85)
            axis.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            axis.set_xlim(frequency_min, frequency_max)
            axis.set_ylabel("相对背景功率（dB）")
            axis.set_title(
                "目标 {} · {:.3f} Hz · 试次 {}".format(
                    target_labels[target_index], target_frequency, trial_id
                ), loc="left", fontsize=9,
            )
            axis.grid(True, alpha=0.25)
            axis.legend(loc="upper right", frameon=True, ncol=3)
        axes[-1].set_xlabel("频率（Hz）")
        figure.suptitle(
            "SSVEP 单次试次功率谱 · 第 {}/{} 张\n"
            "每张图各含 7 个目标的一个独立试次；红线为目标频率".format(
                figure_number + 1, trial_count
            ), fontsize=13,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        output_path = output_directory / "{}_ssvep_random_{:02d}.png".format(
            Path(dataset_path).stem, figure_number + 1
        )
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(output_path)
        print("已保存：{}".format(output_path))
    return output_paths

def analyze_dataset(path, output_directory=None, trial_count=10):
    eeg, sample_rate, channel_indices, metadata, events = load_dataset(path)
    if output_directory is None:
        output_directory = Path(path).resolve().parent / "analysis"
    else:
        output_directory = Path(output_directory).expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    print("数据集：{}".format(Path(path).resolve()))
    print("EEG 形状：{}；采样率：{} Hz".format(eeg.shape, sample_rate))
    return plot_target_power_spectra(
        eeg, sample_rate, channel_indices, metadata, events,
        path, output_directory, trial_count=trial_count,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", help="采集数据 NPZ 文件路径")
    parser.add_argument(
        "--count", type=int, default=10,
        help="随机抽取的不重复试次数量（默认：10）",
    )
    parser.add_argument(
        "--output-dir", "--output", dest="output_directory",
        help="图像输出目录；默认写入数据旁的 analysis 目录",
    )
    args = parser.parse_args(argv)

    path = Path(args.data).expanduser() if args.data else choose_dataset(
        ROOT / config.PIANO_COMPARE_DATA_DIRECTORY
    )
    if path is None:
        print("已取消。")
        return 0
    if not path.is_file():
        parser.error("找不到数据文件：{}".format(path))
    if args.count < 1:
        parser.error("--count 必须大于 0")
    analyze_dataset(
        path, output_directory=args.output_directory,
        trial_count=args.count,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("波形绘图失败：{}".format(error), file=sys.stderr)
        raise SystemExit(2)
