# -*- coding: utf-8 -*-
"""按白键试次离线比较钢琴 block、ring 与 circles 三种刺激范式。

输入：钢琴范式采集的 NPZ 试次数据，可按数据编号自动查找或手动指定文件。
功能：逐白键评估分类准确率、首次连续分类一致表现及信息传输率等指标。
输出：每次比较的图表和 Markdown 汇总，写入 results 下的结果目录。

默认比较编号 1，可直接运行：
    python comparisons/compare_piano_paradigms.py

比较其他编号时运行：
    python comparisons/compare_piano_paradigms.py --index 2
"""




import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src.FBCCA2 import fbcca_realtime
from ssvep_analysis import load_run as load_filtered_run


PARADIGMS = ("block", "ring", "circles")


def discover_run_paths(data_directory, session_id=None):
    """根据会话编号自动配对三种范式的采集文件。"""
    data_directory = Path(data_directory)
    pattern = re.compile(
        r"^(?P<session>.+)_(?P<paradigm>block|ring|circles)_"
        r"(?P<timestamp>\d{8}_\d{6}_\d+)\.npz$"
    )
    files_by_session = {}
    if data_directory.is_dir():
        for path in data_directory.glob("*.npz"):
            match = pattern.match(path.name)
            if match:
                session = match.group("session")
                paradigm = match.group("paradigm")
                files_by_session.setdefault(session, {}).setdefault(
                    paradigm, []
                ).append(path)

    if session_id is not None:
        session_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_id).strip("._")
        session_key = session_key or "session"
        if session_key not in files_by_session:
            available = sorted(
                key for key, runs in files_by_session.items()
                if all(runs.get(paradigm) for paradigm in PARADIGMS)
            )
            raise ValueError(
                "找不到会话 {!r} 的三种范式文件。可用完整会话：{}".format(
                    session_id, "、".join(available) if available else "无"
                )
            )
        selected_session = session_key
    else:
        complete_sessions = sorted(
            key for key, runs in files_by_session.items()
            if all(runs.get(paradigm) for paradigm in PARADIGMS)
        )
        if len(complete_sessions) != 1:
            raise ValueError(
                "需要恰好一组包含三种范式的完整会话；找到 {} 组：{}。"
                "请用 --session 会话编号选择。".format(
                    len(complete_sessions),
                    "、".join(complete_sessions) if complete_sessions else "无",
                )
            )
        selected_session = complete_sessions[0]

    runs = files_by_session[selected_session]
    selected_paths = {}
    for paradigm in PARADIGMS:
        candidates = runs.get(paradigm, [])
        if len(candidates) != 1:
            raise ValueError(
                "会话 {} 的 {} 文件应恰好有一个，实际找到 {} 个：{}。"
                "请用 --block、--ring、--circles 手动指定要比较的文件。".format(
                    selected_session, paradigm, len(candidates),
                    "、".join(path.name for path in candidates) if candidates else "无",
                )
            )
        selected_paths[paradigm] = candidates[0]
    return selected_paths, selected_session


def load_run(path, expected_paradigm):
    """加载采集 NPZ，并按独立试次配对区间，保留同一音符的重复尝试。"""
    return load_filtered_run(path, expected_paradigm)
    # 以下旧版解析逻辑保留以便对照；实际统一走 ssvep_analysis 的滤波加载器。
    with np.load(path, allow_pickle=False) as archive:
        required = ("eeg", "eeg_raw", "events_json", "metadata_json", "sample_rate")
        if any(name not in archive for name in required):
            raise ValueError("{} 缺少钢琴对比采集所需字段".format(path))
        eeg = np.asarray(archive["eeg"], dtype=np.float64)
        eeg_raw = np.asarray(archive["eeg_raw"], dtype=np.float64)
        events = json.loads(str(archive["events_json"].item()))
        metadata = json.loads(str(archive["metadata_json"].item()))
        sample_rate = float(archive["sample_rate"])

    if (eeg.ndim != 2 or eeg.shape[0] == 0 or
            eeg_raw.shape != eeg.shape):
        raise ValueError("{} 中 eeg 必须是 (通道数, 时间点数) 数组".format(path))
    if metadata.get("paradigm") != expected_paradigm:
        raise ValueError(
            "{} 标记的范式为 {}，预期 {}".format(
                path, metadata.get("paradigm"), expected_paradigm
            )
        )

    open_epochs = {}
    target_metadata = {}
    epochs = []
    legacy_counter = 0
    for event in events:
        event_type = event.get("event")
        score_index = event.get("score_index")
        trial_id = event.get("trial_id")
        if event_type == "target_start" and score_index is not None:
            target_metadata[trial_id if trial_id is not None else
                            ("score", int(score_index))] = event
            if trial_id is None:
                # 兼容历史采集文件：旧版本只记录 target_start/target_end。
                legacy_counter += 1
                open_epochs["legacy-{}".format(legacy_counter)] = dict(event)
        elif event_type == "trial_start":
            legacy_counter += 1
            key = trial_id if trial_id is not None else "legacy-{}".format(legacy_counter)
            meta = target_metadata.get(
                trial_id if trial_id is not None else
                ("score", int(score_index)) if score_index is not None else None,
                {},
            )
            start = dict(event)
            for name in ("true_index", "chord"):
                if start.get(name) is None:
                    start[name] = meta.get(name)
            open_epochs[key] = start
        elif event_type in ("trial_end", "target_end"):
            key = trial_id
            if key is None:
                # 兼容旧格式：目标区间按曲谱序号配对。
                key = next((candidate for candidate, start in open_epochs.items()
                            if start.get("score_index") == score_index), None)
            start_event = open_epochs.pop(key, None) if key is not None else None
            if start_event is None:
                continue
            epochs.append({
                "trial_id": start_event.get("trial_id", key),
                "score_index": (int(start_event["score_index"])
                                if start_event.get("score_index") is not None else None),
                "white_key_number": (int(start_event["white_key_number"])
                                      if start_event.get("white_key_number") is not None else None),
                "repeat_index": (int(start_event["repeat_index"])
                                 if start_event.get("repeat_index") is not None else None),
                "repeat_number": (int(start_event["repeat_number"])
                                  if start_event.get("repeat_number") is not None else None),
                "start_index": int(start_event["sample_index"]),
                "end_index": int(event["sample_index"]),
                "true_index": start_event.get("true_index"),
                "chord": start_event.get("chord"),
            })
    return {
        "path": Path(path), "eeg": eeg, "eeg_raw": eeg_raw, "events": events,
        "metadata": metadata, "sample_rate": sample_rate, "epochs": epochs,
    }


def itr(accuracy, class_count, decision_seconds):
    """按标准离散选择公式计算 bit/min，并正确处理 0% 和 100% 准确率。"""
    if class_count <= 1 or decision_seconds <= 0 or accuracy <= 0:
        return 0.0
    if accuracy >= 1:
        bits_per_selection = math.log2(class_count)
    else:
        bits_per_selection = (
            math.log2(class_count)
            + accuracy * math.log2(accuracy)
            + (1 - accuracy) * math.log2((1 - accuracy) / (class_count - 1))
        )
    return max(0.0, bits_per_selection) * 60.0 / decision_seconds


def compare_runs(run_paths, output_prefix):
    runs = {
        paradigm: load_run(run_paths[paradigm], paradigm)
        for paradigm in PARADIGMS
    }
    reference = runs[PARADIGMS[0]]
    metadata = reference["metadata"]
    expected_sequence = metadata.get("score_chords")
    roots = metadata.get("target_roots", [])
    frequencies = np.asarray(metadata.get("target_frequencies_hz", []), dtype=float)
    if len(roots) < 2 or len(roots) != len(frequencies):
        raise ValueError("采集数据中的根音与目标频率映射无效")

    for paradigm, run in runs.items():
        current = run["metadata"]
        if current.get("score_chords") != expected_sequence:
            raise ValueError("三种范式必须使用相同的白键目标顺序")
        if current.get("target_roots") != roots or not np.allclose(
            current.get("target_frequencies_hz", []), frequencies
        ):
            raise ValueError("三种范式的根音或频率映射不一致")
        if not np.isclose(run["sample_rate"], reference["sample_rate"]):
            raise ValueError("三种范式的采样率不一致")

    sample_rate = reference["sample_rate"]
    latency_seconds = float(config.PIANO_COMPARE_LATENCY_SECONDS)
    update_seconds = float(config.PIANO_COMPARE_UPDATE_INTERVAL_SECONDS)
    time_windows = tuple(float(value) for value in config.PIANO_COMPARE_TIME_WINDOWS_SECONDS)
    detail_rows = []
    summary_rows = []

    for window_seconds in time_windows:
        window_samples = int(round(window_seconds * sample_rate))
        latency_samples = int(round(latency_seconds * sample_rate))
        decision_seconds = math.ceil(
            (latency_seconds + window_seconds) / update_seconds
        ) * update_seconds
        for paradigm, run in runs.items():
            predictions = []
            for epoch in run["epochs"]:
                if (epoch["true_index"] is None or
                        epoch["end_index"] - epoch["start_index"] <
                        latency_samples + window_samples):
                    continue
                score_index = epoch["score_index"]
                start = epoch["start_index"] + latency_samples
                offset = start - int(run["metadata"]["sample_start_index"])
                eeg = run["eeg"][:, offset:offset + window_samples]
                if eeg.shape[1] != window_samples:
                    raise ValueError(
                        "{} 的试次 {} EEG 样本不完整".format(
                            paradigm, epoch.get("trial_id")
                        )
                    )
                predicted_index, score = fbcca_realtime(
                    eeg, frequencies, sample_rate,
                    num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                    num_fbs=len(config.FBCCA_SUB_BANDS_HZ)
                )
                predicted_index = int(predicted_index)
                true_index = int(epoch["true_index"])
                correct = predicted_index == true_index
                predictions.append((true_index, predicted_index, correct))
                detail_rows.append({
                    "window_seconds": window_seconds,
                    "paradigm": paradigm,
                    "trial_id": epoch.get("trial_id"),
                    "score_index": score_index,
                    "repeat_index": epoch.get("repeat_index"),
                    "white_key_number": epoch.get("white_key_number"),
                    "repeat_number": epoch.get("repeat_number"),
                    "chord": epoch["chord"],
                    "true_index": true_index,
                    "true_root": roots[true_index],
                    "predicted_index": predicted_index,
                    "predicted_root": roots[predicted_index],
                    "score": float(score),
                    "correct": int(correct),
                })

            accuracy = (float(np.mean([item[2] for item in predictions]))
                        if predictions else 0.0)
            correct_count = sum(item[2] for item in predictions)
            summary_rows.append({
                "window_seconds": window_seconds,
                "decision_seconds_for_itr": decision_seconds,
                "paradigm": paradigm,
                "sample_count": len(predictions),
                "correct_count": correct_count,
                "accuracy": accuracy,
                "itr_bits_per_minute": itr(
                    accuracy, len(roots), decision_seconds
                ),
            })

    if not detail_rows:
        raise ValueError(
            "没有足够长且包含有效目标的采集试次；请确认采集完成并检查窗长配置"
        )

    wide_summary_rows = []
    for window_seconds in sorted({row["window_seconds"] for row in summary_rows}):
        wide_row = {"window_seconds": window_seconds}
        for paradigm in PARADIGMS:
            row = next(
                item for item in summary_rows
                if item["window_seconds"] == window_seconds
                and item["paradigm"] == paradigm
            )
            wide_row["{}_correct".format(paradigm)] = "{}/{}".format(
                row["correct_count"], row["sample_count"]
            )
            wide_row["{}_accuracy".format(paradigm)] = row["accuracy"]
            wide_row["{}_itr_bits_per_minute".format(paradigm)] = row[
                "itr_bits_per_minute"
            ]
        wide_summary_rows.append(wide_row)

    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_prefix.with_suffix(".csv")
    detail_path = output_prefix.with_name(output_prefix.name + "_trials.csv")
    report_path = output_prefix.with_suffix(".md")
    with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(wide_summary_rows[0]))
        writer.writeheader()
        writer.writerows(wide_summary_rows)
    with detail_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)

    table = [
        "| 窗口(s) | {} |".format(" | ".join(
            "{} {}".format(paradigm, metric)
            for paradigm in PARADIGMS
            for metric in ("正确数", "准确率", "ITR (bit/min)")
        )),
        "|---:|{}|".format("|".join(
            ":---:|---:|---:"
            for _ in PARADIGMS
        )),
    ]
    for row in wide_summary_rows:
        cells = ["{:.2f}".format(row["window_seconds"])]
        for paradigm in PARADIGMS:
            cells.extend((
                row["{}_correct".format(paradigm)],
                "{:.4f}".format(row["{}_accuracy".format(paradigm)]),
                "{:.2f}".format(
                    row["{}_itr_bits_per_minute".format(paradigm)]
                ),
            ))
        table.append("| " + " | ".join(cells) + " |")
    report = [
        "# 钢琴块三范式离线对比", "",
        "结果基于采集的连续 EEG 离线重切窗，不代表现场完整实验验证。", "",
        "- 采集任务：{}；白键目标顺序：{}；每键计划采集 {} 次".format(
            metadata.get("score_name", "未知"),
            "、".join(expected_sequence or []),
            metadata.get("repetitions_per_white_key", "未知"),
        ),
        "- 根音目标：{}；频率：{} Hz".format(
            "、".join(roots), ", ".join("{:g}".format(value) for value in frequencies)
        ),
        "- 更新间隔：{:.3f}s；视觉延迟：{:.3f}s；采样率：{:g} Hz".format(
            update_seconds, latency_seconds, sample_rate
        ),
        "- NPZ 同时保存原始 EEG（`eeg_raw`）和串口线程 50 Hz 陷波后 EEG（`eeg`）；离线 FBCCA 使用后者以匹配在线处理。",
        "- ITR 决策时长按视觉延迟加分析窗长，并向上取整到更新周期；未计入试次间停顿及目标切换时间。",
        "- 各范式独立统计所有完整采集试次；同一白键的 {} 次重复各自计入准确率和 ITR，错误判断不会触发补采。".format(
            config.PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY
        ),
        "", *table, "",
        "汇总 CSV：`{}`；逐试次、逐窗结果：`{}`。".format(summary_path, detail_path), "",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    return summary_path, detail_path, report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index", type=int, default=1,
        help="数据集编号，对应 piano_<范式>_<编号>.npz（默认：1）",
    )
    parser.add_argument(
        "--session", help="兼容旧版文件名：按旧会话编号自动配对文件",
    )
    parser.add_argument("--block", help="手动指定 block 范式采集 NPZ")
    parser.add_argument("--ring", help="手动指定 ring 范式采集 NPZ")
    parser.add_argument("--circles", help="手动指定 circles 范式采集 NPZ")
    parser.add_argument(
        "--output", help="输出文件名前缀；默认按会话编号命名",
    )
    args = parser.parse_args(argv)

    explicit_paths = {name: getattr(args, name) for name in PARADIGMS}
    provided_paths = [path for path in explicit_paths.values() if path]
    if args.session and provided_paths:
        parser.error("--session 和三个手动文件路径参数不能同时使用")
    if provided_paths and len(provided_paths) != len(PARADIGMS):
        parser.error("手动指定文件时必须同时提供 --block、--ring 和 --circles")
    if args.index < 1:
        parser.error("--index 必须是大于 0 的整数")

    if provided_paths:
        run_paths = explicit_paths
        output_id = None
    elif args.session:
        data_directory = ROOT / config.PIANO_COMPARE_DATA_DIRECTORY
        try:
            run_paths, output_id = discover_run_paths(
                data_directory, session_id=args.session
            )
        except ValueError as error:
            parser.error(str(error))
    else:
        data_directory = ROOT / config.PIANO_COMPARE_DATA_DIRECTORY
        run_paths = {
            paradigm: data_directory / "piano_{}_{}.npz".format(
                paradigm, args.index
            )
            for paradigm in PARADIGMS
        }
        missing = [str(path) for path in run_paths.values() if not path.is_file()]
        if missing:
            parser.error(
                "找不到编号 {} 的完整三范式数据集：\n{}".format(
                    args.index, "\n".join(missing)
                )
            )
        output_id = str(args.index)

    if args.output:
        output_prefix = args.output
    elif output_id:
        output_prefix = ROOT / "results" / "piano_paradigm_compare_{}".format(
            output_id
        )
    else:
        output_prefix = ROOT / "results" / "piano_paradigm_compare"

    print("使用的采集文件：")
    for paradigm in PARADIGMS:
        print("  {}: {}".format(paradigm, run_paths[paradigm]))
    outputs = compare_runs(
        run_paths, output_prefix,
    )
    for path in outputs:
        print("已生成：{}".format(path))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("分析失败：{}".format(error), file=sys.stderr)
        raise SystemExit(2)
