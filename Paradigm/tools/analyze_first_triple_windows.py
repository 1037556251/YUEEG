"""按多个累计观察时长统计首次连续三次相同分类的正负样本。"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src.FBCCA2 import fbcca_realtime, jfpm_realtime
from ssvep_analysis import PARADIGMS, create_output_directory, infer_batch_id, load_run


ALGORITHMS = ("FBCCA", "JFPM")


def first_three_same(predictions):
    """返回首次连续三次相同的有效预测；没有三连时返回 None。"""
    previous = None
    consecutive = 0
    for prediction in predictions:
        if prediction is None:
            previous = None
            consecutive = 0
        elif prediction == previous:
            consecutive += 1
        else:
            previous = prediction
            consecutive = 1
        if consecutive == 3:
            return prediction
    return None


def classify_window(eeg, algorithm, frequencies, sample_rate, elapsed_seconds):
    """对单个滑动窗执行 FBCCA 或 JFPM 分类。"""
    if algorithm == "JFPM":
        phases = (
            np.arange(len(frequencies)) * 0.5 * np.pi
            + 2 * np.pi * frequencies * elapsed_seconds
        )
        prediction, _ = jfpm_realtime(
            eeg, frequencies, sample_rate, phases,
            num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
            num_fbs=4,
        )
    else:
        prediction, _ = fbcca_realtime(
            eeg, frequencies, sample_rate,
            num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
        )
    prediction = int(prediction)
    return prediction if 0 <= prediction < len(frequencies) else None


def evaluate_runs(run_paths):
    """按六个观察时长统计每种真实目标频率的正样本率。"""
    runs = {
        paradigm: load_run(path, paradigm)
        for paradigm, path in run_paths.items()
    }
    paradigms = tuple(paradigm for paradigm in PARADIGMS if paradigm in runs)
    reference = runs[paradigms[0]]
    metadata = reference["metadata"]
    frequencies = np.asarray(
        metadata.get("target_frequencies_hz", []), dtype=float
    )
    roots = metadata.get("target_roots", [])
    if len(frequencies) < 2 or len(roots) != len(frequencies):
        raise ValueError("采集文件中的目标频率映射无效")

    for paradigm, run in runs.items():
        current = run["metadata"]
        if (current.get("target_roots") != roots or not np.allclose(
                current.get("target_frequencies_hz", []), frequencies)):
            raise ValueError("各范式数据的目标频率映射不一致")
        if not np.isclose(run["sample_rate"], reference["sample_rate"]):
            raise ValueError("各范式数据的采样率不一致")

    sample_rate = float(reference["sample_rate"])
    latency_seconds = float(config.PIANO_COMPARE_LATENCY_SECONDS)
    latency_samples = int(round(latency_seconds * sample_rate))
    window_seconds = float(config.PIANO_COMPARE_SINGLE_WINDOW_SECONDS)
    update_seconds = float(config.PIANO_COMPARE_UPDATE_INTERVAL_SECONDS)
    horizons = tuple(
        float(value) for value in config.PIANO_FIRST_TRIPLE_HORIZONS_SECONDS
    )
    if window_seconds <= 0 or update_seconds <= 0 or not horizons:
        raise ValueError("分析窗、更新间隔和观察时长必须有效")
    if tuple(sorted(set(horizons))) != horizons or horizons[0] <= 0:
        raise ValueError("首次三连观察时长必须按升序配置且大于 0")

    window_samples = int(round(window_seconds * sample_rate))
    max_horizon = max(horizons)
    prediction_end_times = np.arange(
        window_seconds, max_horizon + 1e-9, update_seconds
    )
    counts = {}

    job_total = len(paradigms) * len(ALGORITHMS)
    job_number = 0
    for paradigm in paradigms:
        run = runs[paradigm]
        epochs = [epoch for epoch in run["epochs"] if epoch["true_index"] is not None]
        for algorithm in ALGORITHMS:
            job_number += 1
            print(
                "首次三连窗口统计 {}/{}：{} / {}（{} 个试次）".format(
                    job_number, job_total, paradigm, algorithm, len(epochs)
                ),
                file=sys.stderr, flush=True,
            )
            correct_counts = np.zeros(
                (len(horizons), len(frequencies)), dtype=np.int64
            )
            sample_counts = np.zeros(len(frequencies), dtype=np.int64)
            with redirect_stdout(StringIO()):
                for epoch_number, epoch in enumerate(epochs, start=1):
                    if epoch_number == 1 or epoch_number % 10 == 0:
                        print(
                            "  试次 {}/{}".format(epoch_number, len(epochs)),
                            file=sys.stderr, flush=True,
                        )
                    true_index = int(epoch["true_index"])
                    sample_counts[true_index] += 1
                    predictions = []
                    for end_after_latency in prediction_end_times:
                        start_after_latency = end_after_latency - window_seconds
                        start_index = (
                            int(epoch["start_index"])
                            + latency_samples
                            + int(round(start_after_latency * sample_rate))
                        )
                        end_index = start_index + window_samples
                        if end_index > int(epoch["end_index"]):
                            predictions.append(None)
                            continue
                        offset = start_index - int(
                            run["metadata"]["sample_start_index"]
                        )
                        eeg = run["eeg"][:, offset:offset + window_samples]
                        if eeg.shape[1] != window_samples:
                            predictions.append(None)
                            continue
                        predictions.append(classify_window(
                            eeg, algorithm, frequencies, sample_rate,
                            latency_seconds + start_after_latency,
                        ))

                    for horizon_index, horizon in enumerate(horizons):
                        prefix = [
                            prediction
                            for end_time, prediction in zip(
                                prediction_end_times, predictions
                            )
                            if end_time <= horizon + 1e-9
                        ]
                        first_prediction = first_three_same(prefix)
                        if first_prediction == true_index:
                            correct_counts[horizon_index, true_index] += 1

            counts[(algorithm, paradigm)] = {
                "correct": correct_counts,
                "samples": sample_counts,
            }

    return runs, paradigms, frequencies, horizons, window_seconds, update_seconds, latency_seconds, counts


def build_report(run_paths, output_directory):
    """分析并写出包含各观察时长正负样本的 Markdown 报告。"""
    (runs, paradigms, frequencies, horizons, window_seconds,
     update_seconds, latency_seconds, counts) = evaluate_runs(run_paths)
    reference = runs[paradigms[0]]
    metadata = reference["metadata"]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    axes = axes.ravel()
    frequency_positions = np.arange(len(frequencies))
    frequency_labels = ["{:.3f}".format(value) for value in frequencies]
    markers = {"FBCCA": "o", "JFPM": "s"}
    colors = plt.get_cmap("tab10").colors
    legend_handles = []
    legend_labels = []
    for horizon_index, horizon in enumerate(horizons):
        axis = axes[horizon_index]
        for paradigm_index, paradigm in enumerate(paradigms):
            for algorithm in ALGORITHMS:
                values = counts[(algorithm, paradigm)]
                correct = values["correct"][horizon_index]
                samples = values["samples"]
                accuracy = np.divide(
                    correct * 100.0, samples,
                    out=np.full(len(frequencies), np.nan, dtype=float),
                    where=samples > 0,
                )
                label = "{} · {}".format(paradigm, algorithm)
                line, = axis.plot(
                    frequency_positions, accuracy,
                    marker=markers[algorithm], linewidth=1.8, markersize=4,
                    color=colors[(paradigm_index * len(ALGORITHMS)
                                  + ALGORITHMS.index(algorithm)) % len(colors)],
                    label=label,
                )
                if horizon_index == 0:
                    legend_handles.append(line)
                    legend_labels.append(label)
        axis.set_title("0–{:.2f}s".format(horizon))
        axis.set_xticks(frequency_positions, frequency_labels, rotation=35)
        axis.set_ylim(0, 100)
        axis.set_yticks(np.arange(0, 101, 20))
        axis.grid(True, alpha=0.3)
    for axis in axes[len(horizons):]:
        axis.set_visible(False)
    figure.supxlabel("目标频率（Hz）")
    figure.supylabel("首次三连确认准确率（%）")
    figure.suptitle(
        "首次连续三次相同频率输出的准确率\n"
        "正确三连为正样本；错误三连或无三连均为负样本",
        fontsize=14,
    )
    figure.legend(
        legend_handles, legend_labels, loc="upper center",
        bbox_to_anchor=(0.5, 0.91), ncol=max(1, len(legend_labels)),
    )
    figure.tight_layout(rect=(0.03, 0.03, 1, 0.83))
    graph_path = output_directory / "first_triple_window_accuracy_by_frequency.png"
    figure.savefig(graph_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    report = [
        "# 首次连续三次相同频率分类统计", "",
        "每个试次在每个观察时长内只取首次连续三次相同分类作为输出。首次三连预测正确为正样本；首次三连预测错误或没有三连均为负样本。准确率=正样本数/该目标频率的全部有效试次数。", "",
        "观察时长从跳过 {:.2f}s 视觉延迟后起算；每次分类使用 {:.2f}s EEG 滑动窗，每 {:.2f}s 更新一次。".format(
            latency_seconds, window_seconds, update_seconds,
        ),
        "分类结果按首次三连出现时刻累计；到该窗口截止仍没有三连的试次记为负样本。", "",
        "- 范式：{}".format("、".join(paradigms)),
        "- 目标频率：{} Hz".format(", ".join("{:.3f}".format(v) for v in frequencies)),
        "- 采样率：{:g} Hz；视觉延迟：{:.2f}s；FBCCA/JFPM 谐波数：{}。".format(
            reference["sample_rate"], latency_seconds,
            config.PIANO_SSVEP_NUM_HARMONICS,
        ), "",
        "![各截止窗口下目标频率准确率]({})".format(graph_path.name), "",
    ]
    for horizon_index, horizon in enumerate(horizons):
        report.extend(["## 观察窗口 0–{:.2f}s".format(horizon), ""])
        for algorithm in ALGORITHMS:
            report.extend(["### {}".format(algorithm), ""])
            for paradigm in paradigms:
                values = counts[(algorithm, paradigm)]
                correct = values["correct"][horizon_index]
                samples = values["samples"]
                report.extend([
                    "#### {}".format(paradigm), "",
                    "| 目标频率 (Hz) | 正样本 | 负样本 | 样本总数 | 准确率 |",
                    "|---:|---:|---:|---:|---:|",
                ])
                for target_index, frequency in enumerate(frequencies):
                    positives = int(correct[target_index])
                    total = int(samples[target_index])
                    negatives = total - positives
                    accuracy = positives / total if total else 0.0
                    report.append(
                        "| {:.3f} | {} | {} | {} | {:.4f} |".format(
                            frequency, positives, negatives, total, accuracy,
                        )
                    )
                report.append("")

    output_path = output_directory / "first_triple_window_report.md"
    output_path.write_text("\n".join(report), encoding="utf-8")
    return output_path, graph_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="统计 0–1.75s 至 0–3.00s 截止时首次连续三次相同分类的正负样本。"
    )
    parser.add_argument("--index", type=int, default=1, help="数据编号，默认 1")
    parser.add_argument("--block", help="手动指定 block 范式 NPZ")
    parser.add_argument("--ring", help="手动指定 ring 范式 NPZ")
    parser.add_argument("--circles", help="手动指定 circles 范式 NPZ")
    parser.add_argument("--output", help="results 下的输出目录名")
    args = parser.parse_args(argv)

    explicit_paths = {name: getattr(args, name) for name in PARADIGMS}
    selected = {name: Path(path).resolve() for name, path in explicit_paths.items() if path}
    if not selected:
        data_directory = ROOT / config.PIANO_COMPARE_DATA_DIRECTORY
        selected = {
            paradigm: data_directory / "piano_{}_{}.npz".format(paradigm, args.index)
            for paradigm in PARADIGMS
        }
        selected = {name: path for name, path in selected.items() if path.is_file()}
    if not selected:
        parser.error("没有找到采集文件；请检查 --index 或提供 NPZ 路径")

    missing = [str(path) for path in selected.values() if not path.is_file()]
    if missing:
        parser.error("采集文件不存在：\n{}".format("\n".join(missing)))
    if args.index < 1:
        parser.error("--index 必须大于 0")

    batch_id = infer_batch_id(selected, fallback=args.index)
    folder_name = args.output or "first_triple_windows_{}".format(batch_id)
    output_directory = create_output_directory(ROOT / "results", folder_name)
    print("使用的采集文件：")
    for paradigm, path in selected.items():
        print("  {}: {}".format(paradigm, path))
    output_path, graph_path = build_report(selected, output_directory)
    print("统计报告已生成：{}".format(output_path))
    print("频率准确率图已生成：{}".format(graph_path))
    print("结果目录：{}".format(output_directory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
