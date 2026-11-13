"""FBCCA 特征的 SVM 分类器与模型持久化。"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    SSVEP_SVM_C, SSVEP_SVM_FEATURE_MODE, SSVEP_SVM_FEATURE_VERSION,
    SSVEP_SVM_GAMMA, SSVEP_SVM_KERNEL, SSVEP_SVM_RANDOM_SEED,
    SSVEP_SVM_CONFIDENCE_THRESHOLD, SSVEP_SVM_MODEL_FILENAME,
    SSVEP_SVM_DATA_DIRECTORY,
    SSVEP_SVM_DATA_FILENAME,
    SSVEP_SVM_HOLDOUT_DATA_FILENAME,
    SSVEP_SVM_NUM_FILTERBANKS, SSVEP_SVM_NUM_HARMONICS,
    SSVEP_TARGET_FREQUENCIES_HZ,
)
from src.FBCCA2 import fbcca_realtime_features
from src.paths import resource_path


def save_training_trial(data, label, sample_rate, dataset="train"):
    """将单个已标注试次追加到训练集或独立留出集。"""
    filenames = {
        "train": SSVEP_SVM_DATA_FILENAME,
        "holdout": SSVEP_SVM_HOLDOUT_DATA_FILENAME,
    }
    if dataset not in filenames:
        raise ValueError("数据集类型必须是 train 或 holdout")
    data_directory = resource_path(SSVEP_SVM_DATA_DIRECTORY)
    data_directory.mkdir(parents=True, exist_ok=True)
    path = data_directory / filenames[dataset]
    trial = np.asarray(data, dtype=np.float64)
    if trial.ndim != 2:
        raise ValueError("训练试次必须为 (通道数, 时间点数) 二维数组")
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            trials = np.concatenate((archive["trials"], trial[None, :, :]), axis=0)
            labels = np.append(archive["labels"], int(label))
    else:
        trials = trial[None, :, :]
        labels = np.asarray([int(label)], dtype=np.int64)
    np.savez_compressed(path, trials=trials, labels=labels, sample_rate=float(sample_rate))
    return path, len(labels)


class SSVEPClassifier:
    """将 FBCCA 数值特征标准化后输入 RBF-SVM。"""

    def __init__(self, frequencies=None, feature_mode=None):
        selected_frequencies = SSVEP_TARGET_FREQUENCIES_HZ if frequencies is None else frequencies
        self.frequencies = tuple(float(x) for x in selected_frequencies)
        self.feature_mode = feature_mode or SSVEP_SVM_FEATURE_MODE
        self.scaler = StandardScaler()
        self.model = SVC(
            kernel=SSVEP_SVM_KERNEL, C=SSVEP_SVM_C,
            gamma=SSVEP_SVM_GAMMA, probability=True, random_state=SSVEP_SVM_RANDOM_SEED,
        )
        self.metadata = {}

    def fit(self, features, labels):
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(y) == 0:
            raise ValueError("训练特征和标签维度或样本数无效")
        x_scaled = self.scaler.fit_transform(x)
        self.model.fit(x_scaled, y)
        classes, counts = np.unique(y, return_counts=True)
        self.metadata = {
            "target_frequencies_hz": list(self.frequencies),
            "feature_mode": self.feature_mode,
            "training_time_utc": datetime.now(timezone.utc).isoformat(),
            "class_sample_counts": {str(k): int(v) for k, v in zip(classes, counts)},
            "feature_version": SSVEP_SVM_FEATURE_VERSION,
        }
        return self

    def predict(self, features):
        return self.model.predict(self.scaler.transform(np.asarray(features, dtype=np.float64)))

    def predict_proba(self, features):
        return self.model.predict_proba(self.scaler.transform(np.asarray(features, dtype=np.float64)))

    def save(self, path=None):
        destination = (
            Path(path) if path is not None else
            resource_path(SSVEP_SVM_DATA_DIRECTORY) / SSVEP_SVM_MODEL_FILENAME
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler, "metadata": self.metadata}, destination)
        return destination

    @classmethod
    def load(cls, path=None):
        source = (
            Path(path) if path is not None else
            resource_path(SSVEP_SVM_DATA_DIRECTORY) / SSVEP_SVM_MODEL_FILENAME
        )
        payload = joblib.load(source)
        metadata = payload.get("metadata", {})
        expected = tuple(float(x) for x in SSVEP_TARGET_FREQUENCIES_HZ)
        stored = tuple(float(x) for x in metadata.get("target_frequencies_hz", ()))
        if stored != expected:
            raise ValueError("模型目标频率列表与当前 config.py 不一致，已拒绝加载")
        instance = cls(frequencies=stored, feature_mode=metadata.get("feature_mode"))
        instance.model = payload["model"]
        instance.scaler = payload["scaler"]
        instance.metadata = metadata
        return instance


def predict_fbcca_svm(data, frequencies, sample_rate):
    """独立执行 FBCCA 特征提取与已训练 SVM 推断。"""
    classifier = SSVEPClassifier.load()
    window_seconds = classifier.metadata.get("training_window_seconds")
    if window_seconds is not None:
        required_samples = int(round(float(window_seconds) * sample_rate))
        if data.shape[1] < required_samples:
            raise ValueError(
                "当前 EEG 数据不足模型训练窗口：需要 {} 点，实际 {} 点".format(
                    required_samples, data.shape[1]
                )
            )
        data = data[:, :required_samples]
    _, fused_scores, subband_scores = fbcca_realtime_features(
        data, frequencies, sample_rate,
        num_harms=SSVEP_SVM_NUM_HARMONICS,
        num_fbs=SSVEP_SVM_NUM_FILTERBANKS,
    )
    feature = fused_scores if classifier.feature_mode == "fused" else subband_scores.ravel()
    feature = feature.reshape(1, -1)
    index = int(classifier.predict(feature)[0])
    confidence = float(np.max(classifier.predict_proba(feature)[0]))
    if confidence < SSVEP_SVM_CONFIDENCE_THRESHOLD:
        raise ValueError("SVM 识别置信度低于配置阈值")
    return index, confidence
