"""在已有采集数据上扫视觉潜伏期 τ，比较 FBCCA 与相位敏感 JFPM。

用法（在 Paradigm 目录下）：

    ./.venv/python.exe tools/calibrate_jfpm_latency.py data_save/piano_compare/sgbj/piano_circles_24.npz

输出：该批 3 s 单窗准确率 —— FBCCA 基线，以及 JFPM 在 τ=0…0.25 s 上的曲线。
把曲线最高的 τ 填回 config.py 的 PIANO_JFPM_LATENCY_SECONDS。

相位来源：优先读录制 metadata 的 target_phases_rad（新数据才有）；
老数据按历史渲染的交替初相 (i*0.5π) 兜底。
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (FBCCA_SUB_BANDS_HZ, PIANO_JFPM_NUM_HARMONICS,
                    PIANO_SSVEP_NUM_HARMONICS, PIANO_SSVEP_NUM_FILTERBANKS)
from src.FBCCA2 import fbcca_realtime_features, jfpm_scores

FS = 500
WINDOW_SECONDS = 3.0
WINDOW_OFFSET_SECONDS = 0.5
LATENCY_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)


def load_run(path):
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive["metadata_json"]))
    events = json.loads(str(archive["events_json"]))
    raw = np.asarray(archive["eeg_raw"], dtype=np.float64)
    return metadata, events, raw


def cut_trials(raw, events, base_index):
    starts, targets = [], []
    for event in events:
        if event.get("event") == "target_start":
            starts.append(int(event["sample_index"]) - base_index)
            targets.append(int(event["target_index"]))
    segments, labels = [], []
    span = int(round(WINDOW_SECONDS * FS))
    offset = int(round(WINDOW_OFFSET_SECONDS * FS))
    for start, target in zip(starts, targets):
        low = start + offset
        if low + span > raw.shape[-1]:
            continue
        segments.append(raw[:, low:low + span])
        labels.append(target)
    return np.asarray(segments), np.asarray(labels)


def jfpm_score_vector(segment, frequencies, phases, latency, sub_bands):
    """直接复用 src/FBCCA2.jfpm_scores，避免这里再抄一份（抄的那版丢了 CCA 空间滤波）。"""
    _, scores = jfpm_scores(
        segment, frequencies, FS, np.asarray(phases, dtype=float),
        num_harms=PIANO_JFPM_NUM_HARMONICS,
        num_fbs=len(tuple(sub_bands)),
        sub_bands_hz=tuple(sub_bands),
        latency_seconds=latency,
    )
    return np.asarray(scores, dtype=float)


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    path = Path(argv[0])
    metadata, events, raw = load_run(path)
    frequencies = [float(value) for value in metadata.get("target_frequencies_hz", [])]
    phases = metadata.get("target_phases_rad") or [
        index * 0.5 * np.pi for index in range(len(frequencies))]
    base = int(metadata.get("sample_start_index", 0))
    segments, labels = cut_trials(raw, events, base)
    if len(segments) < 10:
        print("试次太少（{}），至少 10 个".format(len(segments)))
        return 1
    predictions = []
    for segment in segments:
        index, _, _ = fbcca_realtime_features(
            segment, frequencies, FS,
            num_harms=PIANO_SSVEP_NUM_HARMONICS,
            num_fbs=PIANO_SSVEP_NUM_FILTERBANKS,
            sub_bands_hz=FBCCA_SUB_BANDS_HZ)
        predictions.append(index)
    baseline = float(np.mean(np.asarray(predictions) == labels))
    print("{}：N={}  FBCCA={:.3f}".format(path.name, len(segments), baseline))
    print("相位表：{}".format(
        ["{:.3f}".format(value) for value in phases]))
    for latency in LATENCY_GRID:
        predictions = []
        for segment in segments:
            scores = jfpm_score_vector(
                segment, frequencies, phases, latency, FBCCA_SUB_BANDS_HZ)
            predictions.append(int(np.argmax(scores)))
        accuracy = float(np.mean(np.asarray(predictions) == labels))
        print("  τ={:.2f}s  JFPM={:.3f}".format(latency, accuracy))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))