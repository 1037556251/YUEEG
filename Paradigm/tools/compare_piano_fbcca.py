# -*- coding: utf-8 -*-
"""仅使用 FBCCA 比较钢琴 block、ring、circles 三种刺激范式。

在项目根目录运行：
    python tools/compare_piano_fbcca.py --index 1
"""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src.FBCCA2 import fbcca_realtime
from ssvep_analysis import (
    PARADIGMS,
    create_output_directory,
    discover_run_paths,
    infer_batch_id,
    load_run,
    piano_itr,
)


def write_accuracy_scatter(frequencies, accuracy_series, horizon, output_path):
    """写出最长观察时长的 PNG 散点图，每范式每目标频率一个点。"""
    width, height = 1200, 740
    left, right, top, bottom = 120, 970, 90, 590
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    try:
        font = ImageFont.truetype(str(font_path), 20)
        title_font = ImageFont.truetype(str(font_path), 25)
        small_font = ImageFont.truetype(str(font_path), 16)
    except OSError:
        font = title_font = small_font = ImageFont.load_default()

    def y_position(percent):
        return bottom - percent / 100.0 * (bottom - top)

    def centered(text, x, y, use_font):
        box = draw.textbbox((0, 0), text, font=use_font)
        draw.text((x - (box[2] - box[0]) / 2, y), text, fill="#222222", font=use_font)

    centered("视觉延迟后 0–{:.2f}s 首次三连输出准确率".format(horizon), width / 2, 25, title_font)
    for percent in range(0, 101, 10):
        y = y_position(percent)
        draw.line((left, y, right, y), fill="#d9dfe5", width=1)
        draw.text((left - 55, y - 11), "{}%".format(percent), fill="#333333", font=small_font)

    count = len(frequencies)
    x_positions = ([ (left + right) / 2 ] if count == 1 else [
        left + index * (right - left) / (count - 1)
        for index in range(count)
    ])
    for index, frequency in enumerate(frequencies):
        x = x_positions[index]
        draw.line((x, top, x, bottom), fill="#edf0f2", width=1)
        centered("{:g}".format(float(frequency)), x, bottom + 10, small_font)

    colors = ("#2878B5", "#E07A24", "#3A9D5D")
    for series_index, (paradigm, accuracies) in enumerate(accuracy_series):
        color = colors[series_index % len(colors)]
        jitter = (series_index - (len(accuracy_series) - 1) / 2) * 10
        previous_point = None
        for index, accuracy in enumerate(accuracies):
            if accuracy is None:
                previous_point = None
                continue
            x = x_positions[index] + jitter
            y = y_position(float(accuracy) * 100.0)
            if previous_point is not None:
                draw.line((*previous_point, x, y), fill=color, width=3)
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline="white", width=2)
            previous_point = (x, y)

    draw.line((left, bottom, right, bottom), fill="#333333", width=2)
    draw.line((left, top, left, bottom), fill="#333333", width=2)
    centered("真实目标频率（Hz）", (left + right) / 2, bottom + 45, font)
    draw.text((25, 45), "准确率", fill="#222222", font=font)
    draw.text((1005, 105), "范式", fill="#222222", font=font)
    for series_index, (paradigm, _) in enumerate(accuracy_series):
        color = colors[series_index % len(colors)]
        y = 150 + series_index * 35
        draw.ellipse((1008, y, 1022, y + 14), fill=color)
        draw.text((1032, y - 4), paradigm, fill="#222222", font=small_font)
    centered("首次三连类别作为输出；若未三连，则取当前累计段预测。", width / 2, 675, small_font)
    image.save(output_path, format="PNG")


def write_correct_detection_time_chart(
        horizons, detection_counts, no_triple_correct_counts, output_path):
    """绘制各范式首次三连正确试次的检测时长分布。"""
    width, height = 1100, 700
    left, right, top, bottom = 100, 880, 85, 550
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    try:
        font = ImageFont.truetype(str(font_path), 18)
        title_font = ImageFont.truetype(str(font_path), 24)
        small_font = ImageFont.truetype(str(font_path), 15)
    except OSError:
        font = title_font = small_font = ImageFont.load_default()

    draw.text((width / 2, 25), "首次三连正确试次的检测时间分布",
              anchor="mt", fill="#222222", font=title_font)
    max_count = max((max(counts, default=0) for counts in detection_counts.values()), default=0)
    y_max = max(1, max_count)
    tick_step = max(1, int(math.ceil(y_max / 10)))
    y_max = int(math.ceil(y_max / tick_step) * tick_step)
    for count in range(0, y_max + 1, tick_step):
        y = bottom - count / y_max * (bottom - top)
        draw.line((left, y, right, y), fill="#d9dfe5", width=1)
        draw.text((left - 14, y), str(count), anchor="rm", fill="#333333", font=small_font)

    category_width = (right - left) / max(1, len(horizons))
    colors = ("#2878B5", "#E07A24", "#3A9D5D")
    series_count = max(1, len(detection_counts))
    bar_width = min(28, category_width / (series_count + 1))
    for index, horizon in enumerate(horizons):
        center = left + (index + 0.5) * category_width
        draw.text((center, bottom + 12), "{:.2f}".format(horizon),
                  anchor="mt", fill="#333333", font=small_font)
        for series_index, (paradigm, counts) in enumerate(detection_counts.items()):
            count = counts[index]
            color = colors[series_index % len(colors)]
            x = center + (series_index - (series_count - 1) / 2) * bar_width
            y = bottom - count / y_max * (bottom - top)
            draw.rectangle((x - bar_width * 0.38, y, x + bar_width * 0.38, bottom),
                           fill=color)
            if count:
                draw.text((x, y - 3), str(count), anchor="ms",
                          fill="#222222", font=small_font)

    draw.line((left, bottom, right, bottom), fill="#333333", width=2)
    draw.line((left, top, left, bottom), fill="#333333", width=2)
    draw.text(((left + right) / 2, bottom + 47), "检测时长（秒，第三个连续相同预测的累计窗口）",
              anchor="mt", fill="#222222", font=font)
    draw.text((20, top - 28), "正确首次三连试次数", fill="#222222", font=font)
    for series_index, paradigm in enumerate(detection_counts):
        color = colors[series_index % len(colors)]
        y = top + series_index * 30
        draw.rectangle((920, y, 940, y + 15), fill=color)
        draw.text((950, y - 3), paradigm, fill="#222222", font=small_font)
    draw.text((915, 220), "无三连但正确", fill="#222222", font=font)
    for series_index, paradigm in enumerate(detection_counts):
        color = colors[series_index % len(colors)]
        y = 260 + series_index * 32
        draw.ellipse((920, y, 934, y + 14), fill=color)
        draw.text((945, y - 3), "{}：{} 次".format(
            paradigm, no_triple_correct_counts[paradigm]
        ), fill="#222222", font=small_font)
    draw.text((width / 2, 650), "仅计首次三连类别与真实目标相同的试次；无三连或首次三连错误的试次不计入。",
              anchor="mt", fill="#555555", font=small_font)
    image.save(output_path, format="PNG")


def compare_fbcca_runs(run_paths, output_directory):
    """按配置的固定窗长统计各范式 FBCCA 准确率和 ITR。"""
    paradigms = tuple(name for name in PARADIGMS if name in run_paths)
    if len(paradigms) < 2:
        raise ValueError("至少需要两种范式的数据才能进行比较")

    runs = {
        name: load_run(run_paths[name], name)
        for name in paradigms
    }
    reference = runs[paradigms[0]]
    metadata = reference["metadata"]
    expected_sequence = metadata.get("score_chords")
    roots = metadata.get("target_roots", [])
    frequencies = np.asarray(metadata.get("target_frequencies_hz", []), dtype=float)
    if len(roots) < 2 or len(roots) != len(frequencies):
        raise ValueError("采集数据中的根音与目标频率映射无效")

    for paradigm, run in runs.items():
        current = run["metadata"]
        if current.get("score_chords") != expected_sequence:
            raise ValueError("所选范式必须使用相同的白键目标顺序")
        if current.get("target_roots") != roots or not np.allclose(
            current.get("target_frequencies_hz", []), frequencies
        ):
            raise ValueError("所选范式的根音或频率映射不一致")
        if not np.isclose(run["sample_rate"], reference["sample_rate"]):
            raise ValueError("所选范式的采样率不一致")

    sample_rate = float(reference["sample_rate"])
    latency_seconds = float(config.PIANO_COMPARE_LATENCY_SECONDS)
    update_seconds = float(config.PIANO_COMPARE_UPDATE_INTERVAL_SECONDS)
    time_windows = tuple(
        float(value) for value in config.PIANO_COMPARE_TIME_WINDOWS_SECONDS
    )
    horizons = time_windows
    # 首次三连序列还包含输出截止时长之前的 0–1.50s 首窗。
    if (not time_windows or min(time_windows) <= 0 or update_seconds <= 0 or
            tuple(sorted(set(time_windows))) != time_windows):
        raise ValueError("分析窗配置不能为空，更新间隔必须大于 0")
    seed_window = horizons[0] - update_seconds
    prediction_windows = (seed_window,) + horizons
    if seed_window <= 0:
        raise ValueError("分析窗配置不能为空，更新间隔必须大于 0")

    summary_rows = []
    frequency_rows = []
    triple_rows = []
    triple_frequency_rows = []
    for window_seconds in time_windows:
        window_samples = int(round(window_seconds * sample_rate))
        latency_samples = int(round(latency_seconds * sample_rate))
        decision_seconds = math.ceil(
            (latency_seconds + window_seconds) / update_seconds
        ) * update_seconds
        for paradigm, run in runs.items():
            correct_by_frequency = np.zeros(len(frequencies), dtype=np.int64)
            count_by_frequency = np.zeros(len(frequencies), dtype=np.int64)
            for epoch in run["epochs"]:
                if epoch["true_index"] is None:
                    continue
                if epoch["end_index"] - epoch["start_index"] < (
                    latency_samples + window_samples
                ):
                    continue

                true_index = int(epoch["true_index"])
                start = int(epoch["start_index"]) + latency_samples
                offset = start - int(run["metadata"]["sample_start_index"])
                eeg = run["eeg"][:, offset:offset + window_samples]
                if eeg.shape[1] != window_samples:
                    raise ValueError(
                        "{} 的试次 {} EEG 样本不完整".format(
                            paradigm, epoch.get("trial_id")
                        )
                    )
                predicted_index, _ = fbcca_realtime(
                    eeg, frequencies, sample_rate,
                    num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                )
                predicted_index = int(predicted_index)
                if not 0 <= predicted_index < len(frequencies):
                    raise ValueError("FBCCA 返回了超出目标范围的分类索引")
                correct = predicted_index == true_index
                count_by_frequency[true_index] += 1
                correct_by_frequency[true_index] += int(correct)

            sample_count = int(count_by_frequency.sum())
            correct_count = int(correct_by_frequency.sum())
            accuracy = correct_count / sample_count if sample_count else 0.0
            summary_rows.append({
                "paradigm": paradigm,
                "window_seconds": window_seconds,
                "sample_count": sample_count,
                "correct_count": correct_count,
                "accuracy": accuracy,
                "itr_bits_per_minute": piano_itr(
                    accuracy, len(roots), decision_seconds
                ),
            })
            for target_index, frequency in enumerate(frequencies):
                count = int(count_by_frequency[target_index])
                correct = int(correct_by_frequency[target_index])
                frequency_rows.append({
                    "paradigm": paradigm,
                    "window_seconds": window_seconds,
                    "root": roots[target_index],
                    "frequency_hz": float(frequency),
                    "sample_count": count,
                    "correct_count": correct,
                    "accuracy": correct / count if count else 0.0,
                })

    # 每个时长都从同一试次起点累计取数，分别计算一次 FBCCA 预测。
    detection_counts = {
        paradigm: [0] * len(horizons)
        for paradigm in paradigms
    }
    no_triple_correct_counts = {paradigm: 0 for paradigm in paradigms}
    for paradigm, run in runs.items():
        correct_by_horizon = np.zeros(
            (len(horizons), len(frequencies)), dtype=np.int64
        )
        count_by_horizon = np.zeros(
            (len(horizons), len(frequencies)), dtype=np.int64
        )
        for epoch in run["epochs"]:
            if epoch["true_index"] is None:
                continue
            true_index = int(epoch["true_index"])
            predictions = []
            epoch_start = (
                int(epoch["start_index"])
                + int(round(latency_seconds * sample_rate))
            )
            for horizon in prediction_windows:
                window_samples = int(round(horizon * sample_rate))
                end = epoch_start + window_samples
                if end > int(epoch["end_index"]):
                    predictions.append(None)
                    continue
                offset = epoch_start - int(run["metadata"]["sample_start_index"])
                eeg = run["eeg"][:, offset:offset + window_samples]
                if eeg.shape[1] != window_samples:
                    predictions.append(None)
                    continue
                prediction, _ = fbcca_realtime(
                    eeg, frequencies, sample_rate,
                    num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                )
                prediction = int(prediction)
                predictions.append(
                    prediction if 0 <= prediction < len(frequencies) else None
                )

            first_triple_index = None
            previous = None
            consecutive = 0
            for prediction_index, prediction in enumerate(predictions):
                if prediction is None:
                    previous = None
                    consecutive = 0
                    continue
                if prediction == previous:
                    consecutive += 1
                else:
                    previous = prediction
                    consecutive = 1
                if consecutive == 3:
                    first_triple_index = prediction_index - 1
                    break
            if (first_triple_index is not None and
                    predictions[first_triple_index + 1] == true_index):
                detection_counts[paradigm][first_triple_index] += 1
            elif (first_triple_index is None and predictions and
                    predictions[-1] == true_index):
                no_triple_correct_counts[paradigm] += 1

            for horizon_index, horizon in enumerate(horizons):
                # 对截至当前时长的累计窗口预测序列寻找首次三连。
                result = None
                previous = None
                consecutive = 0
                for prediction in predictions[:horizon_index + 2]:
                    if prediction is None:
                        previous = None
                        consecutive = 0
                        continue
                    if prediction == previous:
                        consecutive += 1
                    else:
                        previous = prediction
                        consecutive = 1
                    if consecutive == 3:
                        result = prediction
                        break
                if result is None:
                    # 当前累计窗口没有三连时，以当前窗口预测作为结果。
                    result = predictions[horizon_index + 1]
                if result is None:
                    continue
                count_by_horizon[horizon_index, true_index] += 1
                correct_by_horizon[horizon_index, true_index] += int(
                    result == true_index
                )

        for horizon_index, horizon in enumerate(horizons):
            sample_count = int(count_by_horizon[horizon_index].sum())
            correct_count = int(correct_by_horizon[horizon_index].sum())
            triple_rows.append({
                "paradigm": paradigm,
                "horizon_seconds": horizon,
                "sample_count": sample_count,
                "correct_count": correct_count,
                "accuracy": correct_count / sample_count if sample_count else 0.0,
            })
            for target_index, frequency in enumerate(frequencies):
                frequency_sample_count = int(
                    count_by_horizon[horizon_index, target_index]
                )
                frequency_correct_count = int(
                    correct_by_horizon[horizon_index, target_index]
                )
                triple_frequency_rows.append({
                    "paradigm": paradigm,
                    "horizon_seconds": horizon,
                    "frequency_hz": float(frequency),
                    "sample_count": frequency_sample_count,
                    "correct_count": frequency_correct_count,
                    "accuracy": (
                        frequency_correct_count / frequency_sample_count
                        if frequency_sample_count else None
                    ),
                })

    if not summary_rows or not any(row["sample_count"] for row in summary_rows):
        raise ValueError("没有足够长且包含有效目标的采集试次；请检查窗长配置")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    report_path = output_directory / "main.md"
    frequency_report_path = output_directory / "freq.md"
    subband_description = "、".join(
        "{:.1f}–{:.1f} Hz".format(low_hz, high_hz)
        for low_hz, high_hz in config.FBCCA_SUB_BANDS_HZ
    )
    fixed_windows_description = "、".join(
        "{:.2f}s".format(value) for value in time_windows
    )
    horizon_description = "、".join(
        "{:.2f}s".format(value) for value in horizons
    )

    report_lines = [
        "# 钢琴刺激范式 FBCCA 对比", "",
        "本报告仅统计 FBCCA，基于采集的连续 EEG 离线重切窗。结果不代表现场完整实验验证。", "",
        "- 参与范式：{}".format("、".join(paradigms)),
        "- 任务：{}；目标顺序：{}".format(
            metadata.get("score_name", "未知"), "、".join(expected_sequence or [])
        ),
        "- 目标：{}（{} Hz）".format(
            "、".join(roots), ", ".join("{:g}".format(value) for value in frequencies)
        ),
        "- 采样率：{:g} Hz；视觉延迟：{:.3f}s；FBCCA 谐波数：{}；子带数：{}".format(
            sample_rate, latency_seconds, config.PIANO_SSVEP_NUM_HARMONICS,
            len(config.FBCCA_SUB_BANDS_HZ),
        ),
        "- FBCCA 子带范围：{}。".format(subband_description),
        "- 固定窗口：{}；每个窗从视觉延迟结束后开始截取。".format(
            fixed_windows_description
        ),
        "- ITR 决策时长为视觉延迟加窗口长度，再向上取整到更新间隔（{:.3f}s）的整数倍。".format(
            update_seconds
        ),
        "- FBCCA 输入使用 NPZ 中的 `eeg` 数据。", "",
        "## 整体准确率与 ITR", "",
        "| 窗口(s) | " + " | ".join(
            "{} 正确数 / 准确率 / ITR".format(name) for name in paradigms
        ) + " |",
        "|---:|" + "|".join(":---:" for _ in paradigms) + "|",
    ]
    for window_seconds in time_windows:
        cells = ["{:.2f}".format(window_seconds)]
        for paradigm in paradigms:
            row = next(item for item in summary_rows if
                       item["paradigm"] == paradigm and
                       item["window_seconds"] == window_seconds)
            cells.append("{}/{} · {:.4f} · {:.2f}".format(
                row["correct_count"], row["sample_count"], row["accuracy"],
                row["itr_bits_per_minute"],
            ))
        report_lines.append("| " + " | ".join(cells) + " |")

    frequency_report_lines = [
        "# FBCCA 固定窗口目标频率准确率", "",
        "固定分析窗下，各范式按目标频率统计的正确数和准确率。", "",
        "- 参与范式：{}".format("、".join(paradigms)),
        "- 目标：{}（{} Hz）".format(
            "、".join(roots), ", ".join("{:g}".format(value) for value in frequencies)
        ),
        "- 视觉延迟：{:.3f}s；FBCCA 谐波数：{}；子带数：{}".format(
            latency_seconds, config.PIANO_SSVEP_NUM_HARMONICS,
            len(config.FBCCA_SUB_BANDS_HZ),
        ),
        "- 子带范围：{}。".format(subband_description),
        "- 固定窗口：{}；窗口从视觉延迟结束后开始截取。".format(
            fixed_windows_description
        ), "",
    ]
    for window_seconds in time_windows:
        frequency_report_lines.extend([
            "### {:.2f}s 窗口".format(window_seconds), "",
            "| 根音 | 频率(Hz) | " + " | ".join(
                "{} 正确数 / 准确率".format(name) for name in paradigms
            ) + " |",
            "|---|---:|" + "|".join(":---:" for _ in paradigms) + "|",
        ])
        for target_index, frequency in enumerate(frequencies):
            cells = [roots[target_index], "{:.3f}".format(frequency)]
            for paradigm in paradigms:
                row = next(item for item in frequency_rows if
                           item["paradigm"] == paradigm and
                           item["window_seconds"] == window_seconds and
                           item["root"] == roots[target_index])
                cells.append("{}/{} · {:.4f}".format(
                    row["correct_count"], row["sample_count"], row["accuracy"]
                ))
            frequency_report_lines.append("| " + " | ".join(cells) + " |")
        frequency_report_lines.append("")

    report_lines.extend(["", "## 三连窗口准确率", ""])
    report_lines.extend([
        "每个试次先跳过 {:.3f}s 视觉延迟，再从同一位置累计取各观察时长的数据段（例如延迟后 0–1.50s、0–1.75s、0–2.00s），每段各计算一次 FBCCA 预测。对截至当前时长的预测序列，首次连续三段预测相同即取该类别；若当前时长仍未形成三连，则取当前累计段的预测。".format(
            latency_seconds
        ),
        "子带范围：{}；谐波数：{}。".format(
            subband_description, config.PIANO_SSVEP_NUM_HARMONICS
        ),
        "累计观察时长：{}；时间从跳过视觉延迟后计。".format(
            horizon_description
        ), "",
    ])
    report_lines.extend([
        "| 观察时长(s) | " + " | ".join(
            "{} 正确数 / 准确率".format(name) for name in paradigms
        ) + " |",
        "|---:|" + "|".join(":---:" for _ in paradigms) + "|",
    ])
    for horizon in horizons:
        cells = ["{:.2f}".format(horizon)]
        for paradigm in paradigms:
            row = next(item for item in triple_rows if
                       item["paradigm"] == paradigm and
                       item["horizon_seconds"] == horizon and
                       "root" not in item)
            cells.append("{}/{} · {:.4f}".format(
                row["correct_count"], row["sample_count"], row["accuracy"]
            ))
        report_lines.append("| " + " | ".join(cells) + " |")

    figure_horizon = max(horizons)
    accuracy_series = []
    for paradigm in paradigms:
        accuracy_by_frequency = [
            next(row["accuracy"] for row in triple_frequency_rows
                 if row["paradigm"] == paradigm
                 and row["horizon_seconds"] == figure_horizon
                 and row["frequency_hz"] == float(frequency))
            for frequency in frequencies
        ]
        accuracy_series.append((paradigm, accuracy_by_frequency))
    figure_path = output_directory / "acc.png"
    write_accuracy_scatter(frequencies, accuracy_series, figure_horizon, figure_path)
    detection_time_path = output_directory / "time.png"
    write_correct_detection_time_chart(
        horizons, detection_counts, no_triple_correct_counts,
        detection_time_path
    )
    report_lines.extend([
        "", "### 首次三连准确率散点图", "",
        "图示最长观察时长（0–{:.2f}s）；不同颜色表示范式，每个范式在每个目标频率上各有一个点。".format(
            figure_horizon
        ), "",
        "![最长观察时长下各范式首次三连输出准确率]({})".format(figure_path.name), "",
        "### 首次三连正确试次的检测时间", "",
        "柱形按第三个连续相同预测对应的累计分析时长统计首次三连正确试次数；图右侧另标出截至最长时长无三连、但最后累计段预测正确的试次数。",
        "",
        "![首次三连正确试次的检测时间分布]({})".format(
            detection_time_path.name
        ), "",
    ])

    report_lines.extend([
        "", "固定窗口的目标频率明细见 `{}`。".format(frequency_report_path.name), "",
    ])
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    frequency_report_path.write_text(
        "\n".join(frequency_report_lines), encoding="utf-8"
    )
    return report_path, frequency_report_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="仅比较钢琴 block、ring、circles 范式的 FBCCA 分类结果。"
    )
    parser.add_argument("--index", type=int, default=1, help="数据集编号，默认 1")
    parser.add_argument("--session", help="旧版文件名使用的会话编号")
    parser.add_argument("--block", help="手动指定 block 范式 NPZ")
    parser.add_argument("--ring", help="手动指定 ring 范式 NPZ")
    parser.add_argument("--circles", help="手动指定 circles 范式 NPZ")
    parser.add_argument("--output", help="results 下的输出目录名称")
    args = parser.parse_args(argv)

    if args.index < 1:
        parser.error("--index 必须是大于 0 的整数")
    explicit_paths = {name: getattr(args, name) for name in PARADIGMS}
    provided = {name: value for name, value in explicit_paths.items() if value}
    if args.session and provided:
        parser.error("--session 和手动文件路径参数不能同时使用")
    if provided and len(provided) < 2:
        parser.error("至少提供两种范式文件")

    if provided:
        run_paths = {name: Path(value) for name, value in provided.items()}
        fallback = "custom"
    elif args.session:
        try:
            run_paths, fallback = discover_run_paths(
                ROOT / config.PIANO_COMPARE_DATA_DIRECTORY,
                session_id=args.session,
            )
        except ValueError as error:
            parser.error(str(error))
    else:
        data_directory = ROOT / config.PIANO_COMPARE_DATA_DIRECTORY
        candidates = {
            name: data_directory / "piano_{}_{}.npz".format(name, args.index)
            for name in PARADIGMS
        }
        run_paths = {name: path for name, path in candidates.items() if path.is_file()}
        if len(run_paths) < 2:
            parser.error(
                "编号 {} 至少需要两种范式数据；当前找到 {} 种。".format(
                    args.index, len(run_paths)
                )
            )
        fallback = str(args.index)

    batch_id = infer_batch_id(run_paths, fallback=fallback)
    folder_name = args.output or "fbcca_{}".format(batch_id)
    output_directory = create_output_directory(ROOT / "results", folder_name)
    print("本次仅运行 FBCCA 对比，使用文件：")
    for paradigm in PARADIGMS:
        if paradigm in run_paths:
            print("  {}: {}".format(paradigm, run_paths[paradigm]))
    for path in compare_fbcca_runs(run_paths, output_directory):
        print("已生成：{}".format(path))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("FBCCA 对比失败：{}".format(error), file=sys.stderr)
        raise SystemExit(2)
