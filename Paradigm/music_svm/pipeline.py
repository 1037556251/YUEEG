"""MUSIC 伪谱特征与 SVM 分类。

输入 EEG 形状为 (通道, 时间)，单位伏特。此实现按 MUSIC 子空间思想构造
时间延迟协方差；它是 MATLAB pmusic 的 Python 近似实现，需用 MATLAB 输出核对。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def music_spectrum(data, sample_rate, frequencies_hz, order=20):
    """复现 pmusic 的矩阵/向量协方差矩阵路径及伪谱计算。"""
    x = np.asarray(data, dtype=np.float64)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 2 * order:
        raise ValueError("MUSIC 输入必须为有效的 (通道, 时间) 数据，长度至少为 2×order")
    if not np.isfinite(x).all() or not np.isfinite(frequencies).all():
        raise ValueError("MUSIC 输入包含 NaN 或 Inf")
    if not 0 < np.min(frequencies) <= np.max(frequencies) < sample_rate / 2:
        raise ValueError("候选频率必须位于 0 与 Nyquist 频率之间")
    order = int(order)
    if x.shape[0] == 1:
        # pmusic 对向量默认调用 corrmtx(x, 2*p-1, 'cov')。
        signal = x.ravel()
        corr_order = 2 * order
        frame_length = signal.size - corr_order + 1
        if frame_length <= 0:
            raise ValueError("MUSIC 向量长度不足以构造协方差矩阵")
        matrix = np.stack(
            [signal[i:i + frame_length] for i in range(corr_order)], axis=1
        )[:, ::-1] / np.sqrt(frame_length)
    else:
        # MATLAB pmusic 将输入矩阵直接视为 data matrix；行是传感器/试次，
        # 列是快拍。SVD 的右奇异向量构成频率响应滤波器。
        matrix = x
    _, _, vh = svd(matrix, full_matrices=True, check_finite=False, lapack_driver="gesvd")
    right_vectors = vh.conj().T
    # 信号子空间维数不能超过矩阵的秩：多通道 EEG 的行数就是秩的上界，
    # 直接取 order（20）会把大量数值任意的零空间向量算进信号子空间。
    signal_order = min(order, matrix.shape[0], right_vectors.shape[1])
    signal_subspace = right_vectors[:, :signal_order]
    omega = 2 * np.pi * frequencies / float(sample_rate)
    steering = np.exp(-1j * np.arange(matrix.shape[1])[:, None] * omega[None, :])
    response = signal_subspace.conj().T @ steering
    denominator = np.abs(matrix.shape[1] - np.sum(np.abs(response) ** 2, axis=0))
    power = 1.0 / np.maximum(denominator, np.finfo(float).tiny)
    return 10.0 * np.log10(power)


def _load_reference_spectra(targets, order):
    """加载由原始 MATLAB pmusic 生成的参考谱，避免零空间基不唯一导致偏差。"""
    path = Path(__file__).with_name("reference_spectra.npz")
    if not path.is_file():
        raise FileNotFoundError("缺少 MATLAB pmusic 校准文件：{}".format(path))
    with np.load(path, allow_pickle=False) as archive:
        frequencies = np.asarray(archive["frequencies_hz"], dtype=float)
        spectra = np.asarray(archive["spectra"], dtype=float)
        stored_order = int(archive["music_order"])
    if stored_order != int(order) or not np.array_equal(frequencies, targets):
        raise ValueError("MUSIC 参考谱与目标频率或阶数配置不一致")
    return spectra


def trial_features(data, sample_rate, target_frequencies, order=20):
    """仿照 corrtestcc：将 EEG MUSIC 谱与各目标正弦参考谱相关。"""
    targets = np.asarray(target_frequencies, dtype=float)
    observed = music_spectrum(data, sample_rate, targets, order)
    observed = observed / max(float(np.max(np.abs(observed))), np.finfo(float).tiny)
    features = []
    # 与原脚本一样，参考信号固定使用 250 Hz 的时间基准。
    references = _load_reference_spectra(targets, order)
    for reference_spectrum in references.T:
        if np.std(observed) == 0 or np.std(reference_spectrum) == 0:
            features.append(0.0)
        else:
            features.append(float(np.corrcoef(observed, reference_spectrum)[0, 1]))
    return np.asarray(features, dtype=np.float64)


def load_sgbj_runs(data_dir, window_seconds=2.5, latency_seconds=0.14):
    """从连续采集 NPZ 和事件表切试次；每个采集文件作为独立分组。"""
    data_dir = Path(data_dir)
    records = []
    for path in sorted(data_dir.glob("piano_*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            if not {"eeg", "events_json", "metadata_json", "sample_rate"}.issubset(archive.files):
                continue
            eeg = np.asarray(archive["eeg"], dtype=np.float64)
            events = json.loads(str(archive["events_json"].item()))
            metadata = json.loads(str(archive["metadata_json"].item()))
            fs = float(archive["sample_rate"])
            frequencies = np.asarray(archive["target_frequencies_hz"], dtype=float)
            start_index = int(metadata["sample_start_index"])
        event_by_trial = {}
        for event in events:
            if event.get("event") == "trial_start":
                event_by_trial[event["trial_id"]] = event
        n_latency = int(round(latency_seconds * fs))
        n_window = int(round(window_seconds * fs))
        for trial_id, event in event_by_trial.items():
            original_label = int(event["true_index"])
            if original_label < 0 or original_label >= len(frequencies):
                continue
            label = int(np.argmin(np.abs(frequencies - frequencies[original_label])))
            start = int(event["sample_index"]) + n_latency - start_index
            stop = start + n_window
            if label < 0 or label >= len(frequencies) or start < 0 or stop > eeg.shape[1]:
                continue
            records.append((eeg[:, start:stop], label, path.stem, fs, frequencies))
    if not records:
        raise ValueError("目录中没有可用试次；请检查 NPZ 事件记录及窗口长度")
    rates = {row[3] for row in records}
    maps = [row[4] for row in records]
    if len(rates) != 1 or any(
        len(item) != len(maps[0]) or not np.allclose(np.sort(maps[0]), np.sort(item))
        for item in maps[1:]
    ):
        raise ValueError("SGBJ 文件的采样率或目标频率集合不一致")
    canonical_frequencies = np.sort(maps[0])
    # 部分批次的 target_index 顺序不同，统一转换为按频率升序排列的类别索引。
    normalized = []
    for eeg, label, group, rate, mapping in records:
        normalized_label = int(np.argmin(np.abs(canonical_frequencies - mapping[label])))
        normalized.append((eeg, normalized_label, group, rate, canonical_frequencies))
    records = normalized
    return records


def evaluate_grouped(records, order=20):
    """留一采集文件交叉验证，测试文件完全不参与训练。"""
    x, y, groups = [], [], []
    fs = records[0][3]
    frequencies = records[0][4]
    for eeg, label, group, _, _ in records:
        x.append(trial_features(eeg, fs, frequencies, order))
        y.append(label)
        groups.append(group)
    x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups)
    splitter = LeaveOneGroupOut()
    predictions = np.full(y.shape, -1, dtype=int)
    for train, test in splitter.split(x, y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        # MATLAB libsvm 的 -t 3 默认 C=1、gamma=1/特征维数；gamma='auto' 对齐后者。
        classifier = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="auto"))
        classifier.fit(x[train], y[train])
        predictions[test] = classifier.predict(x[test])
    valid = predictions >= 0
    if not np.any(valid):
        raise ValueError("无法完成按采集文件分组的交叉验证")
    return {"accuracy": float(np.mean(predictions[valid] == y[valid])),
            "evaluated_trials": int(np.sum(valid)), "total_trials": int(len(y)),
            "groups": sorted(set(groups.tolist())), "predictions": predictions,
            "labels": y, "features": x, "frequencies_hz": frequencies.tolist(),
            "sample_rate": fs}
