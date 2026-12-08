# -*- coding: utf-8 -*-
"""比较钢琴圆形、方块刺激尺寸调整前后的 FBCCA 表现。

输入：配置指定的调整前后钢琴 SSVEP NPZ 数据集。
功能：按固定观察窗和首次连续分类一致指标比较准确率及目标频率表现。
输出：四张 PNG 图和一份 Markdown 汇总，不写出 CSV。

在项目根目录运行：
    python comparisons/compare_piano_size_fbcca.py

调整前合并第 3–6 组数据，调整后使用第 7 组数据。程序生成四张 PNG
和一份 Markdown 汇总，不写出 CSV。
"""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src.FBCCA2 import fbcca_realtime
from ssvep_analysis import load_run


PRE_DATASET_IDS = (3, 4, 5, 6)
POST_DATASET_IDS = (7,)
PARADIGMS = ("circles", "block")
OUTPUT_DIRECTORY_NAME = "piano_size_comparison_3-6_vs_7"
COLOR_BEFORE = "#2878B5"
COLOR_AFTER = "#E07A24"


def configure_plot_font():
    """优先使用 Windows 中文字体，其他平台保留 Matplotlib 默认字体。"""
    font_candidates = (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    )
    for font_path in font_candidates:
        if font_path.is_file():
            from matplotlib import font_manager
            font_manager.fontManager.addfont(str(font_path))
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=str(font_path)
            ).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_dataset(data_directory, paradigm, dataset_id):
    """读取单组采集数据并核对目标频率映射。"""
    path = data_directory / "piano_{}_{}.npz".format(paradigm, dataset_id)
    if not path.is_file():
        raise FileNotFoundError("找不到采集数据：{}".format(path))
    run = load_run(path, paradigm)
    frequencies = np.asarray(
        run["metadata"].get("target_frequencies_hz", []), dtype=float
    )
    roots = run["metadata"].get("target_roots", [])
    if (frequencies.ndim != 1 or len(frequencies) < 2 or
            len(roots) != len(frequencies) or
            not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0)):
        raise ValueError("{} 中的目标频率映射无效".format(path.name))
    return run, path, frequencies


def _classify_epoch(run, epoch, frequencies, sample_rate, windows, latency_samples):
    """计算一个试次各累计观察时长的 FBCCA 预测。"""
    epoch_start = int(epoch["start_index"]) + latency_samples
    sample_start_index = int(run["metadata"]["sample_start_index"])
    predictions = {}
    for seconds in windows:
        window_samples = int(round(seconds * sample_rate))
        if epoch_start + window_samples > int(epoch["end_index"]):
            predictions[seconds] = None
            continue
        offset = epoch_start - sample_start_index
        eeg = run["eeg"][:, offset:offset + window_samples]
        if eeg.shape[1] != window_samples:
            predictions[seconds] = None
            continue
        # FBCCA 核心会输出逐目标调试文本；离线批量生成图时收起这些内容。
        with redirect_stdout(io.StringIO()):
            prediction, _ = fbcca_realtime(
                eeg, frequencies, sample_rate,
                num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
            )
        prediction = int(prediction)
        predictions[seconds] = (
            prediction if 0 <= prediction < len(frequencies) else None
        )
    return predictions


def _first_triple_result(predictions, horizons):
    """返回截至当前观察时长的首次三连结果；没有三连时取当前末窗。"""
    previous = None
    consecutive = 0
    for horizon in horizons:
        prediction = predictions.get(horizon)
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
            return prediction
    return predictions.get(horizons[-1]) if horizons else None


def _frequency_key(value):
    """统一浮点频率键，容纳不同文件中小数序列化的微小误差。"""
    return round(float(value), 6)


def analyze_group(data_directory, paradigm, dataset_ids,
                  fixed_windows, triple_horizons, latency_seconds):
    """逐个分析数据组并按所有有效试次合并正确数。"""
    fixed_counts = {window: [0, 0] for window in fixed_windows}
    triple_counts = {window: [0, 0] for window in triple_horizons}
    by_frequency = {
        "fixed": {window: {} for window in fixed_windows},
        "triple": {window: {} for window in triple_horizons},
    }
    total_trials = 0
    input_files = []
    frequency_values = set()
    sample_rate_reference = None
    roots_reference = None
    update_seconds = float(config.PIANO_COMPARE_UPDATE_INTERVAL_SECONDS)
    seed_window = triple_horizons[0] - update_seconds
    all_windows = tuple(sorted(
        set(fixed_windows) | set(triple_horizons) | {seed_window}
    ))

    for dataset_id in dataset_ids:
        run, path, frequencies = load_dataset(
            data_directory, paradigm, dataset_id
        )
        input_files.append(path.name)
        frequency_values.update(_frequency_key(value) for value in frequencies)
        sample_rate = float(run["sample_rate"])
        roots = tuple(run["metadata"].get("target_roots", []))
        if sample_rate_reference is None:
            sample_rate_reference = sample_rate
            roots_reference = roots
        elif (not math.isclose(sample_rate, sample_rate_reference) or
              roots != roots_reference):
            raise ValueError("所选数据的采样率或目标根音映射不一致")

        latency_samples = int(round(latency_seconds * sample_rate))
        for epoch in run["epochs"]:
            if epoch["true_index"] is None:
                continue
            true_index = int(epoch["true_index"])
            if not 0 <= true_index < len(frequencies):
                raise ValueError("{} 中存在超出目标范围的试次".format(path.name))
            true_frequency = _frequency_key(frequencies[true_index])
            predictions = _classify_epoch(
                run, epoch, frequencies, sample_rate, all_windows,
                latency_samples,
            )
            total_trials += 1

            for window in fixed_windows:
                prediction = predictions.get(window)
                if prediction is None:
                    continue
                correct = _frequency_key(frequencies[prediction]) == true_frequency
                fixed_counts[window][0] += int(correct)
                fixed_counts[window][1] += 1
                bucket = by_frequency["fixed"][window].setdefault(
                    true_frequency, [0, 0]
                )
                bucket[0] += int(correct)
                bucket[1] += 1

            for horizon_index, horizon in enumerate(triple_horizons):
                result = _first_triple_result(
                    predictions,
                    (seed_window,) + triple_horizons[:horizon_index + 1],
                )
                if result is None:
                    continue
                correct = _frequency_key(frequencies[result]) == true_frequency
                triple_counts[horizon][0] += int(correct)
                triple_counts[horizon][1] += 1
                bucket = by_frequency["triple"][horizon].setdefault(
                    true_frequency, [0, 0]
                )
                bucket[0] += int(correct)
                bucket[1] += 1

    return {
        "fixed": fixed_counts,
        "triple": triple_counts,
        "by_frequency": by_frequency,
        "frequencies": sorted(frequency_values),
        "trials": total_trials,
        "files": input_files,
    }


def _accuracy(correct_count, sample_count):
    return 100.0 * correct_count / sample_count if sample_count else float("nan")


def _accuracy_points(counts, windows):
    return [
        _accuracy(*counts[window])
        for window in windows
    ]


def _save_duration_chart(paradigm, before, after, fixed_windows,
                         triple_horizons, latency_seconds, output_directory):
    """保存固定窗与首次三连准确率的时长对比图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True)
    paradigm_label = "圆形" if paradigm == "circles" else "方块"
    fig.suptitle(
        "{}刺激尺寸调整前后离线 FBCCA 准确率".format(paradigm_label),
        fontsize=16,
    )
    panels = (
        (axes[0], "fixed", fixed_windows, "固定窗口分类准确率"),
        (axes[1], "triple", triple_horizons,
         "首次三连输出准确率（未三连取当前末窗）"),
    )
    for axis, key, windows, title in panels:
        before_values = _accuracy_points(before[key], windows)
        after_values = _accuracy_points(after[key], windows)
        axis.plot(
            windows, before_values, marker="o", linewidth=2.4,
            markersize=6, color=COLOR_BEFORE,
            label="调整前：第3–6组，n={}".format(before["trials"]),
        )
        axis.plot(
            windows, after_values, marker="s", linewidth=2.4,
            markersize=6, color=COLOR_AFTER,
            label="调整后：第7组，n={}".format(after["trials"]),
        )
        axis.set_title(title)
        axis.set_xlabel(
            "累计观察时长（秒；已跳过 {:.2f}s 视觉延迟）".format(
                latency_seconds
            )
        )
        axis.set_xticks(windows)
        axis.tick_params(axis="x", rotation=35)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=9, loc="best")
        axis.set_ylim(0, 100)
    axes[0].set_ylabel("准确率（%）")
    fig.text(
        0.5, 0.015,
        "调整前合并第3–6组所有有效试次后计算；按各数据文件记录的频率映射分析。",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    path = output_directory / "{}_before_after.png".format(paradigm)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_frequency_chart(paradigm, before, after, latency_seconds,
                          output_directory):
    """保存 3 秒固定窗与三连输出的目标频率准确率图。"""
    fixed_window = 3.0
    triple_horizon = 3.0
    frequencies = sorted(
        set(before["frequencies"]) | set(after["frequencies"])
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True)
    paradigm_label = "圆形" if paradigm == "circles" else "方块"
    fig.suptitle(
        "{}模式：尺寸调整前后各目标频率准确率（观察至3秒）".format(
            paradigm_label
        ),
        fontsize=16,
    )
    panels = (
        (axes[0], "fixed", fixed_window, "3秒固定窗准确率"),
        (axes[1], "triple", triple_horizon,
         "截至3秒首次三连输出准确率"),
    )
    for axis, kind, window, title in panels:
        for group, color, marker, label in (
                (before, COLOR_BEFORE,
                 "o", "调整前：第3–6组合并，n={}".format(before["trials"])),
                (after, COLOR_AFTER,
                 "s", "调整后：第7组，n={}".format(after["trials"]))):
            counts = group["by_frequency"][kind][window]
            values = [
                _accuracy(*counts.get(frequency, (0, 0)))
                for frequency in frequencies
            ]
            axis.plot(
                frequencies, values, color=color, marker=marker,
                linewidth=2.2, markersize=6, label=label,
            )
        axis.set_title(title)
        axis.set_xlabel("目标频率（Hz）")
        axis.set_xticks(frequencies)
        axis.set_xticklabels(
            ["{:g}".format(value) for value in frequencies], rotation=35
        )
        axis.set_ylim(0, 100)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8, loc="best")
    axes[0].set_ylabel("准确率（%）")
    fig.text(
        0.5, 0.015,
        "每个点按该频率试次的正确数/有效试次数计算；跳过 {:.2f}s 视觉延迟。".format(
            latency_seconds
        ),
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    path = output_directory / "{}_accuracy_by_frequency.png".format(paradigm)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _format_count(counts):
    correct_count, sample_count = counts
    accuracy = correct_count / sample_count * 100.0 if sample_count else 0.0
    return "{}/{} ({:.1f}%)".format(correct_count, sample_count, accuracy)


def _write_summary(output_directory, results, fixed_windows,
                   triple_horizons, latency_seconds):
    """保存两种范式的总体及时长、频率统计。"""
    lines = [
        "# FBCCA 刺激尺寸调整前后对比", "",
        "调整前合并数据组3–6；调整后使用数据组7。每种范式单独分析。",
        "固定窗口准确率按单个累计窗分类；首次三连按截至当前时长的预测序列，首次连续三次相同预测作为结果，未三连时取当前末窗。",
        "视觉延迟跳过 {:.3f}s。第3–4组和第5–7组频率顺序不同，分析时按各 NPZ 元数据中的频率映射分类，再按真实目标频率归并。".format(
            latency_seconds
        ),
        "图中每条曲线的总体准确率按合并后的正确数/有效试次数计算；频率图按对应频率的正确数/有效试次数计算。",
        "",
    ]
    for paradigm in PARADIGMS:
        result = results[paradigm]
        label = "圆形" if paradigm == "circles" else "方块"
        before = result["before"]
        after = result["after"]
        lines.extend([
            "## {}模式".format(label), "",
            "- 调整前：{}（{}个有效试次）".format(
                "、".join(before["files"]), before["trials"]
            ),
            "- 调整后：{}（{}个有效试次）".format(
                "、".join(after["files"]), after["trials"]
            ),
            "- 时长图：`{}_before_after.png`".format(paradigm),
            "- 按频率图：`{}_accuracy_by_frequency.png`".format(paradigm),
            "",
            "| 累计时长(s) | 固定窗调整前 | 固定窗调整后 | 首次三连调整前 | 首次三连调整后 |",
            "|---:|---:|---:|---:|---:|",
        ])
        for window in fixed_windows:
            lines.append("| {:.2f} | {} | {} | {} | {} |".format(
                window,
                _format_count(before["fixed"][window]),
                _format_count(after["fixed"][window]),
                _format_count(before["triple"][window]),
                _format_count(after["triple"][window]),
            ))
        lines.extend([
            "", "### 3秒各频率准确率", "",
            "| 目标频率(Hz) | 固定窗调整前 | 固定窗调整后 | 首次三连调整前 | 首次三连调整后 |",
            "|---:|---:|---:|---:|---:|",
        ])
        frequencies = sorted(
            set(before["frequencies"]) | set(after["frequencies"])
        )
        for frequency in frequencies:
            before_fixed = before["by_frequency"]["fixed"][3.0].get(
                frequency, (0, 0)
            )
            after_fixed = after["by_frequency"]["fixed"][3.0].get(
                frequency, (0, 0)
            )
            before_triple = before["by_frequency"]["triple"][3.0].get(
                frequency, (0, 0)
            )
            after_triple = after["by_frequency"]["triple"][3.0].get(
                frequency, (0, 0)
            )
            lines.append("| {:g} | {} | {} | {} | {} |".format(
                frequency,
                _format_count(before_fixed), _format_count(after_fixed),
                _format_count(before_triple), _format_count(after_triple),
            ))
        lines.append("")
    path = output_directory / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def generate_comparison(data_directory, output_directory):
    """计算并写出四张图及 Markdown 汇总。"""
    fixed_windows = tuple(
        float(value) for value in config.PIANO_COMPARE_TIME_WINDOWS_SECONDS
    )
    triple_horizons = fixed_windows
    latency_seconds = float(config.PIANO_COMPARE_LATENCY_SECONDS)
    if (not fixed_windows or not triple_horizons or latency_seconds < 0 or
            tuple(sorted(set(fixed_windows))) != fixed_windows or
            tuple(sorted(set(triple_horizons))) != triple_horizons or
            any(value <= 0 for value in fixed_windows + triple_horizons)):
        raise ValueError("请检查 config.py 中的观察时长和视觉延迟配置")
    if 3.0 not in fixed_windows or 3.0 not in triple_horizons:
        raise ValueError("按频率图需要固定窗口和首次三连时长均包含 3.0 秒")
    if config.PIANO_SSVEP_NUM_HARMONICS <= 0:
        raise ValueError("FBCCA 谐波数必须大于 0")

    output_directory.mkdir(parents=True, exist_ok=True)
    results = {}
    for paradigm in PARADIGMS:
        print("正在分析{}模式数据……".format(
            "圆形" if paradigm == "circles" else "方块"
        ), flush=True)
        before = analyze_group(
            data_directory, paradigm, PRE_DATASET_IDS,
            fixed_windows, triple_horizons, latency_seconds,
        )
        after = analyze_group(
            data_directory, paradigm, POST_DATASET_IDS,
            fixed_windows, triple_horizons, latency_seconds,
        )
        results[paradigm] = {"before": before, "after": after}
        duration_path = _save_duration_chart(
            paradigm, before, after, fixed_windows, triple_horizons,
            latency_seconds, output_directory,
        )
        frequency_path = _save_frequency_chart(
            paradigm, before, after, latency_seconds, output_directory,
        )
        print("已生成：{}、{}".format(
            duration_path.name, frequency_path.name
        ), flush=True)

    summary_path = _write_summary(
        output_directory, results, fixed_windows, triple_horizons,
        latency_seconds,
    )
    print("汇总表：{}".format(summary_path), flush=True)
    return output_directory


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="比较钢琴圆形、方块刺激尺寸调整前后的 FBCCA 准确率"
    )
    parser.add_argument(
        "--data-dir", type=Path,
        default=ROOT / config.PIANO_COMPARE_DATA_DIRECTORY,
        help="钢琴对比 NPZ 数据目录",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "results" / OUTPUT_DIRECTORY_NAME,
        help="四张图和 Markdown 汇总的输出目录",
    )
    args = parser.parse_args(argv)
    configure_plot_font()
    try:
        output_directory = generate_comparison(
            args.data_dir, args.output_dir
        )
    except (OSError, ValueError, KeyError) as error:
        print("比较失败：{}".format(error), file=sys.stderr)
        return 2
    print("结果目录：{}".format(output_directory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
