"""在相同 SGBJ 试次和按文件留一折上比较 MUSIC+SVM 与当前 FBCCA。"""
import argparse
import json
import re
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import evaluate_grouped, load_sgbj_runs
import config
from src.FBCCA2 import fbcca_realtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data_save/piano_compare/sgbj")
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--latency", type=float, default=0.14)
    parser.add_argument("--first-run", type=int, default=3)
    parser.add_argument("--last-run", type=int, default=8)
    parser.add_argument("--output", default="music_svm/comparison_3s_runs_3_8.json")
    args = parser.parse_args()

    all_records = load_sgbj_runs(args.data_dir, args.window, args.latency)
    pattern = re.compile(r"_(\d+)$")
    records = [
        row for row in all_records
        if (match := pattern.search(row[2]))
        and args.first_run <= int(match.group(1)) <= args.last_run
    ]
    if not records:
        raise ValueError("所选编号范围没有可用采集文件")

    groups = {row[2] for row in records}
    if len(groups) < 2:
        raise ValueError("按文件留一至少需要两个采集文件")
    music_result = evaluate_grouped(records, order=20)
    labels = music_result["labels"]
    eeg_trials = [row[0] for row in records]
    fs = records[0][3]
    frequencies = records[0][4]
    fbcca_predictions = []
    for eeg in eeg_trials:
        prediction, _ = fbcca_realtime(
            eeg, frequencies, fs,
            num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
            num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
        )
        fbcca_predictions.append(int(prediction))
    fbcca_predictions = np.asarray(fbcca_predictions, dtype=int)

    paradigms = sorted({row[2].rsplit("_", 1)[0] for row in records})
    summary = {
        "window_seconds": args.window,
        "latency_seconds": args.latency,
        "selected_run_ids": [args.first_run, args.last_run],
        "groups": sorted(groups),
        "trial_count": len(records),
        "classes": len(frequencies),
        "frequency_hz": frequencies.tolist(),
        "sample_rate": fs,
        "validation": "leave-one-acquisition-file-out; same test trials for both methods",
        "music_svm": {"accuracy": music_result["accuracy"]},
        "fbcca_current": {"accuracy": float(accuracy_score(labels, fbcca_predictions))},
        "by_paradigm": {},
        "by_frequency": {},
        "caveat": "Offline grouped CV only; not online validation. Run 3-8 selection includes available block/circles files and ring run 3.",
    }
    for paradigm in paradigms:
        indices = [i for i, row in enumerate(records)
                   if row[2].rsplit("_", 1)[0] == paradigm]
        summary["by_paradigm"][paradigm] = {
            "trials": len(indices),
            "music_svm_accuracy": float(accuracy_score(
                labels[indices], music_result["predictions"][indices]
            )),
            "fbcca_accuracy": float(accuracy_score(
                labels[indices], fbcca_predictions[indices]
            )),
        }
    for target_index, frequency in enumerate(frequencies):
        indices = np.flatnonzero(labels == target_index)
        summary["by_frequency"]["{:.3f} Hz".format(frequency)] = {
            "trials": int(len(indices)),
            "music_svm_accuracy": float(accuracy_score(
                labels[indices], music_result["predictions"][indices]
            )),
            "fbcca_accuracy": float(accuracy_score(
                labels[indices], fbcca_predictions[indices]
            )),
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果已保存：{output}")


if __name__ == "__main__":
    main()
