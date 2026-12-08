# -*- coding: utf-8 -*-
"""跨被试、跨范式汇总钢琴 SSVEP 数据表现。

输入：data_save/piano_compare 下各被试和范式的 NPZ 采集数据。
功能：统一重算离线 FBCCA 表现，并汇总 EEG 振幅等信号指标。
输出：图表和 CSV 汇总，写入 data_save/piano_compare/analysis。

运行：py -3.13 comparisons/compare_subject_data.py
"""

import csv
import glob
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import iirnotch, sosfiltfilt, tf2sos, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src.FBCCA2 import fbcca_realtime
from ssvep_analysis import load_run

WINDOWS = (1.5, 2.0, 3.0)
OCCIPITAL = ((5, "O1"), (6, "Oz"), (7, "O2"))


def _font(size, bold=False):
    path = Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def _analyze_run(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
    paradigm = metadata.get("paradigm")
    if paradigm not in ("block", "ring", "circles"):
        return None
    run = load_run(path, paradigm)
    fs = float(run["sample_rate"])
    metadata = run["metadata"]
    frequencies = np.asarray(metadata["target_frequencies_hz"], dtype=float)
    roots = list(metadata.get("target_roots", []))
    if len(roots) != len(frequencies):
        raise ValueError("{} 的目标名称和频率表长度不一致".format(path))
    latency = int(round(float(metadata.get(
        "visual_latency_seconds", config.PIANO_COMPARE_LATENCY_SECONDS
    )) * fs))
    sample_start = int(metadata.get("sample_start_index", 0))
    notch_b, notch_a = iirnotch(
        config.PIANO_COMPARE_NOTCH_FREQ_HZ,
        config.PIANO_COMPARE_NOTCH_Q,
        fs=fs,
    )
    loff_cleaned_eeg = sosfiltfilt(
        tf2sos(notch_b, notch_a), run["eeg"], axis=1
    )
    max_samples = int(round(WINDOWS[-1] * fs))
    usable = []
    for epoch in run["epochs"]:
        if (epoch["true_index"] is None or
                epoch["end_index"] - epoch["start_index"] < latency + max_samples):
            continue
        start = int(epoch["start_index"]) + latency - sample_start
        if start < 0 or start + max_samples > run["eeg"].shape[1]:
            continue
        usable.append((epoch, start))

    frequency_counts = np.zeros(len(frequencies), dtype=int)
    frequency_correct = np.zeros(len(frequencies), dtype=int)
    accuracy = {}
    loff_cleaned_accuracy = {}
    for seconds in WINDOWS:
        n_samples = int(round(seconds * fs))
        correct = 0
        loff_cleaned_correct = 0
        for epoch, start in usable:
            true_index = int(epoch["true_index"])
            prediction, _ = fbcca_realtime(
                run["eeg"][:, start:start + n_samples], frequencies, fs,
                num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
            )
            is_correct = int(prediction) == true_index
            correct += int(is_correct)
            cleaned_prediction, _ = fbcca_realtime(
                loff_cleaned_eeg[:, start:start + n_samples], frequencies, fs,
                num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
            )
            loff_cleaned_correct += int(int(cleaned_prediction) == true_index)
            if seconds == WINDOWS[-1]:
                frequency_counts[true_index] += 1
                frequency_correct[true_index] += int(is_correct)
        accuracy[seconds] = correct / len(usable) if usable else float("nan")
        loff_cleaned_accuracy[seconds] = (
            loff_cleaned_correct / len(usable) if usable else float("nan")
        )

    channel_positions = {
        int(channel): row for row, channel in enumerate(metadata.get("channel_indices", []))
    }
    rms_values, span_values, attenuation_values = [], [], []
    loff_peak_prominences = []
    for channel, _ in OCCIPITAL:
        row = channel_positions.get(channel)
        if row is None or not usable:
            continue
        per_trial_rms, per_trial_span, per_trial_attenuation = [], [], []
        for _, start in usable:
            stop = start + max_samples
            raw = run["eeg_raw"][row, start:stop]
            filtered = run["eeg"][row, start:stop]
            centered = raw - np.median(raw)
            per_trial_rms.append(float(np.sqrt(np.mean(centered ** 2)) * 1e6))
            raw_uv = raw * 1e6
            per_trial_span.append(float(np.percentile(raw_uv, 99) - np.percentile(raw_uv, 1)))
            nperseg = min(len(raw), int(round(3 * fs)))
            f, raw_psd = welch(raw, fs=fs, nperseg=nperseg)
            _, filtered_psd = welch(filtered, fs=fs, nperseg=nperseg)
            mains = (f >= 49.5) & (f <= 50.5)
            if mains.any():
                attenuation = 10 * np.log10(
                    (np.mean(filtered_psd[mains]) + 1e-30) /
                    (np.mean(raw_psd[mains]) + 1e-30)
                )
                per_trial_attenuation.append(float(attenuation))
        rms_values.append(float(np.median(per_trial_rms)))
        span_values.append(float(np.median(per_trial_span)))
        if per_trial_attenuation:
            attenuation_values.append(float(np.median(per_trial_attenuation)))

    for _, start in usable:
        stop = start + max_samples
        for channel, _ in OCCIPITAL:
            channel_row = channel_positions.get(channel)
            if channel_row is None:
                continue
            raw = run["eeg_raw"][channel_row, start:stop]
            f, power = welch(raw, fs=fs, nperseg=min(len(raw), int(round(3 * fs))))
            tone = ((f >= config.LEADOFF_FREQUENCY_HZ - 0.5) &
                    (f <= config.LEADOFF_FREQUENCY_HZ + 0.5))
            background = ((f >= config.LEADOFF_FREQUENCY_HZ - 2.7) &
                          (f <= config.LEADOFF_FREQUENCY_HZ - 0.7)) | (
                          (f >= config.LEADOFF_FREQUENCY_HZ + 0.7) &
                          (f <= config.LEADOFF_FREQUENCY_HZ + 2.7))
            if np.any(tone) and np.any(background):
                prominence = 10 * np.log10(
                    (float(np.max(power[tone])) + 1e-30) /
                    (float(np.median(power[background])) + 1e-30)
                )
                loff_peak_prominences.append(float(prominence))

    return {
        "subject": Path(path).parent.name,
        "file": Path(path).name,
        "path": str(Path(path).relative_to(ROOT)),
        "paradigm": paradigm,
        "session": metadata.get("dataset_index", ""),
        "stop_reason": metadata.get("stop_reason", ""),
        "n_trials": len(usable),
        "accuracy": accuracy,
        "loff_cleaned_accuracy": loff_cleaned_accuracy,
        "roots": roots,
        "frequencies": frequencies,
        "frequency_counts": frequency_counts,
        "frequency_correct": frequency_correct,
        "median_occipital_rms_uv": float(np.median(rms_values)) if rms_values else float("nan"),
        "median_occipital_p99p1_uv": float(np.median(span_values)) if span_values else float("nan"),
        "median_50hz_attenuation_db": float(np.median(attenuation_values)) if attenuation_values else float("nan"),
        "median_loff_peak_prominence_db": (
            float(np.median(loff_peak_prominences))
            if loff_peak_prominences else float("nan")
        ),
    }


def _write_chart(rows, output_path):
    ordered = sorted(rows, key=lambda row: (row["subject"], row["paradigm"], str(row["session"])))
    width, row_height = 1250, 32
    top, left, right = 100, 265, 1110
    height = top + row_height * len(ordered) + 65
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title = _font(25, True)
    label = _font(15)
    small = _font(13)
    draw.text((26, 24), "各数据集 FBCCA 离线准确率（视觉延迟后累计 3 秒）", fill="#111111", font=title)
    draw.text((left, 70), "0%", fill="#444444", font=small)
    draw.text((right - 20, 70), "100%", fill="#444444", font=small)
    for pct in range(0, 101, 10):
        x = left + pct / 100 * (right - left)
        draw.line((x, top - 8, x, top + len(ordered) * row_height), fill="#e6e9ed", width=1)
    palette = {"block": "#5179b8", "circles": "#3a9d68", "ring": "#d68432"}
    for index, row in enumerate(ordered):
        y = top + index * row_height
        label_text = "{}  {} #{}  ({}/70)".format(
            row["subject"], row["paradigm"], row["session"], row["n_trials"]
        )
        draw.text((18, y + 6), label_text, fill="#222222", font=label)
        value = row["accuracy"][3.0]
        if np.isfinite(value):
            bar_right = left + value * (right - left)
            draw.rectangle((left, y + 3, bar_right, y + row_height - 4),
                           fill=palette.get(row["paradigm"], "#777777"))
            draw.text((bar_right + 7, y + 5), "{:.1f}%".format(value * 100),
                      fill="#222222", font=small)
        if row["n_trials"] < 70:
            draw.text((right + 60, y + 5), "未完成", fill="#aa3333", font=small)
    draw.text((25, height - 34), "颜色：蓝=方块；绿=圆圈；橙=圆环。每条数据按其 NPZ 元数据频率表独立评估。",
              fill="#444444", font=small)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _write_csv(rows, report_directory):
    summary_path = report_directory / "summary.csv"
    fields = ["subject", "file", "paradigm", "session", "n_trials", "stop_reason",
              "acc_1_5s", "acc_2s", "acc_3s", "median_occipital_rms_uv",
              "acc_3s_after_loff_notch", "median_loff_peak_prominence_db",
              "median_occipital_p99p1_uv", "median_50hz_attenuation_db"]
    with summary_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "subject": row["subject"], "file": row["file"],
                "paradigm": row["paradigm"], "session": row["session"],
                "n_trials": row["n_trials"], "stop_reason": row["stop_reason"],
                "acc_1_5s": row["accuracy"][1.5], "acc_2s": row["accuracy"][2.0],
                "acc_3s": row["accuracy"][3.0],
                "acc_3s_after_loff_notch": row["loff_cleaned_accuracy"][3.0],
                "median_loff_peak_prominence_db": row["median_loff_peak_prominence_db"],
                "median_occipital_rms_uv": row["median_occipital_rms_uv"],
                "median_occipital_p99p1_uv": row["median_occipital_p99p1_uv"],
                "median_50hz_attenuation_db": row["median_50hz_attenuation_db"],
            })
    per_frequency_path = report_directory / "by_frequency.csv"
    with per_frequency_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "file", "paradigm", "root", "frequency_hz", "correct", "trials", "accuracy_3s"])
        for row in rows:
            for index, root in enumerate(row["roots"]):
                count = int(row["frequency_counts"][index])
                correct = int(row["frequency_correct"][index])
                writer.writerow([row["subject"], row["file"], row["paradigm"], root,
                                 row["frequencies"][index], correct, count,
                                 correct / count if count else ""])
    return summary_path, per_frequency_path


def main():
    warnings.filterwarnings("ignore")
    paths = sorted(Path(path) for path in glob.glob(
        str(ROOT / config.PIANO_COMPARE_DATA_DIRECTORY / "**" / "piano_*.npz"),
        recursive=True,
    ) if "analysis" not in Path(path).parts)
    rows = []
    for path in paths:
        row = _analyze_run(path)
        if row is not None:
            rows.append(row)
            print("{} / {}：{} 个完整试次；3 秒基线 {:.1f}%，31.2 Hz 陷波对照 {:.1f}%".format(
                row["subject"], row["file"], row["n_trials"],
                row["accuracy"][3.0] * 100,
                row["loff_cleaned_accuracy"][3.0] * 100,
            ))
    report_directory = ROOT / config.PIANO_COMPARE_DATA_DIRECTORY / "analysis"
    report_directory.mkdir(parents=True, exist_ok=True)
    summary_path, frequency_path = _write_csv(rows, report_directory)
    chart_path = report_directory / "accuracy.png"
    _write_chart(rows, chart_path)

    report = [
        "# 多被试钢琴 SSVEP 数据比较", "",
        "## 方法", "",
        "每个数据集按自身 NPZ 频率映射和视觉延迟切窗，使用当前钢琴 FBCCA 设置：{} 次谐波、{} 个子带（{}）。输入为归档的 `eeg`（采集时已做 50 Hz 陷波），FBCCA 内部仍按当前 `FBCCA2.py` 执行滤波器组处理。只统计完整试次；窗口为 1.5、2.0、3.0 秒。".format(
            config.PIANO_SSVEP_NUM_HARMONICS,
            config.PIANO_SSVEP_NUM_FILTERBANKS,
            "、".join("{:.2f}–{:.2f} Hz".format(*band)
                     for band in config.FBCCA_SUB_BANDS_HZ[:config.PIANO_SSVEP_NUM_FILTERBANKS]),
        ), "",
        "另外对每份连续 EEG 整段先施加 {:.1f} Hz、Q={:.0f} 零相位陷波，再用同一 FBCCA 重算，作为旧数据 LOFF 影响对照。新采集应关闭阻抗激励；这个离线陷波对照不代表在线默认滤波方案。31.2 Hz 峰显著度用原始数据 O1/Oz/O2 的峰功率相对邻近频段中位功率估算，只作线索，没有作为硬阈值。".format(
            config.PIANO_COMPARE_NOTCH_FREQ_HZ,
            config.PIANO_COMPARE_NOTCH_Q,
        ), "",
        "所有准确率均为离线重算，不等同于在线完整决策输出。RMS 是每试次减中位数后的幅度指标，不是纯噪声估计。", "",
        "## 各记录表现", "",
        "| 被试 | 记录 | 范式 | 完整试次 | 3 秒基线 | 陷波对照 | 变化 | 31.2 Hz 峰显著度 (dB) |", "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        base = row["accuracy"][3.0]
        cleaned = row["loff_cleaned_accuracy"][3.0]
        report.append("| {} | {} | {} | {} | {:.1%} | {:.1%} | {:+.1%} | {:.1f} |".format(
            row["subject"], row["file"], row["paradigm"], row["n_trials"],
            base, cleaned, cleaned - base,
            row["median_loff_peak_prominence_db"],
        ))
    report.extend([
        "", "![未加 31.2 Hz 陷波的基线准确率](accuracy.png)", "",
        "## 解释", "",
        "若某记录 31.2 Hz 峰显著度很高、且离线陷波后准确率上升，说明该记录可能受阻抗激励影响；新采集应关闭阻抗模式并保持各被试采集流程一致。若峰不明显而准确率仍低，差异不能归因于 31.2 Hz，需继续核对电极位置/阻抗、注视与眨眼/肌电、疲劳与注意状态、刺激刷新同步及目标频率本身。",
        "", "31.2 Hz 陷波对照只能评估此批数据，不能证明新数据会提升，也不能替代新的受控重复采集。`jx` 数据不完整，需谨慎与完整 70 试次记录比较。每份 NPZ 都按其自身频率映射计算，以处理早期记录中映射曾重排的情况。", "",
        "`summary.csv` 含基线与陷波对照准确率及 31.2 Hz 峰显著度；`by_frequency.csv` 含基线频率明细。", "",
    ])
    report_path = report_directory / "report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print("汇总：{}\n频率明细：{}\n报告：{}\n图：{}".format(
        summary_path, frequency_path, report_path, chart_path,
    ))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

