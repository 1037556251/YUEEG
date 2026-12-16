"""SSVEP 离线分析入口：交叉验证比较与独立留出集评估。"""

"""离线比较 FBCCA MAX 与 RBF-SVM；NPZ 需含 trials、labels，可选 sample_rate。"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from src.FBCCA2 import fbcca_realtime, fbcca_realtime_features
from src.svm_classifier import SSVEPClassifier


def load_compare_trials(path):
    """加载约定格式 NPZ，trials 为 (trial, channel, time)，labels 为频率或目标索引。"""
    with np.load(path, allow_pickle=False) as archive:
        if "trials" not in archive or "labels" not in archive:
            raise ValueError("NPZ 必须包含 trials 和 labels 数组")
        trials = np.asarray(archive["trials"], dtype=np.float64)
        labels = np.asarray(archive["labels"])
        fs = float(archive["sample_rate"]) if "sample_rate" in archive else float(config.SAMPLE_RATE)
    if trials.ndim != 3 or len(trials) != len(labels):
        raise ValueError("trials 必须为 (试次数, 通道数, 时间点数)，且与 labels 等长")
    if trials.shape[1] >= config.CHANNEL_COUNT:
        trials = trials[:, list(config.OCCIPITAL_CHANNELS.values()), :]
    frequencies = np.asarray(config.SSVEP_TARGET_FREQUENCIES_HZ, dtype=float)
    if np.issubdtype(labels.dtype, np.number) and np.all(np.isin(labels, frequencies)):
        labels = np.asarray([int(np.argmin(abs(frequencies - float(v)))) for v in labels])
    else:
        labels = labels.astype(int)
    if np.any(labels < 0) or np.any(labels >= len(frequencies)):
        raise ValueError("labels 必须是目标频率或从 0 开始的目标索引")
    return trials, labels, fs


def compare_itr(accuracy, classes, duration):
    if accuracy <= 0 or accuracy >= 1 or classes <= 1:
        return 0.0
    bits = np.log2(classes) + accuracy * np.log2(accuracy) + (1 - accuracy) * np.log2((1 - accuracy) / (classes - 1))
    return float(max(0.0, bits) * 60 / duration)


def compare_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="包含 trials/labels 的 NPZ 离线数据文件")
    parser.add_argument(
        "--train-model", action="store_true",
        help="对全部离线样本训练并保存在线推断模型（不参与交叉验证准确率计算）",
    )
    args = parser.parse_args()
    data_path = Path(args.data).resolve()
    trials, labels, fs = load_compare_trials(data_path)
    counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    min_count = min(counts.values())
    folds = min(config.SSVEP_SVM_CV_FOLDS, min_count)
    if folds < 2:
        raise ValueError("至少一个类别少于 2 个样本，无法进行分层交叉验证或留一法")
    if folds != config.SSVEP_SVM_CV_FOLDS:
        print(f"提示：最小类别样本数为 {min_count}，折数由配置值降为 {folds}。")

    selected_params = None
    online_duration = min(
        config.SSVEP_TRIAL_DURATION_SECONDS - config.SSVEP_LATENCY_SECONDS,
        max(config.SSVEP_SVM_TIME_WINDOWS_SECONDS),
    )
    if args.train_model:
        online_samples = int(round(online_duration * fs))
        if online_samples > trials.shape[2]:
            raise ValueError("数据不足以训练在线窗口长度的模型")
        train_features = []
        for trial in trials:
            _, fused_scores, subband_scores = fbcca_realtime_features(
                trial[:, :online_samples], config.SSVEP_TARGET_FREQUENCIES_HZ, fs,
                config.SSVEP_SVM_NUM_HARMONICS, config.SSVEP_SVM_NUM_FILTERBANKS,
            )
            train_features.append(
                fused_scores if config.SSVEP_SVM_FEATURE_MODE == "fused" else subband_scores.ravel()
            )
        full_features = np.asarray(train_features)
        model_cv = StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=config.SSVEP_SVM_RANDOM_SEED
        )
        model_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", probability=True,
                         random_state=config.SSVEP_SVM_RANDOM_SEED)),
        ])
        model_search = GridSearchCV(
            model_pipeline,
            {
                "svc__C": config.SSVEP_SVM_GRID_C,
                "svc__gamma": config.SSVEP_SVM_GRID_GAMMA,
            },
            cv=model_cv, scoring="accuracy", n_jobs=1,
        )
        model_search.fit(full_features, labels)
        selected_params = model_search.best_params_
        classifier = SSVEPClassifier()
        classifier.model.set_params(
            C=selected_params["svc__C"], gamma=selected_params["svc__gamma"]
        )
        classifier.fit(full_features, labels)
        classifier.metadata.update({
            "training_window_seconds": float(online_duration),
            "selected_parameters": {
                "C": float(selected_params["svc__C"]),
                "gamma": selected_params["svc__gamma"],
            },
            "parameter_selection_cv_folds": int(folds),
        })
        model_path = classifier.save()
        print(
            "在线模型选参：C={}，gamma={}（{} 折）；窗口 {:.1f}s".format(
                selected_params["svc__C"], selected_params["svc__gamma"],
                folds, online_duration,
            )
        )
        print(f"在线 SVM 模型已保存：{model_path}")
    outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.SSVEP_SVM_RANDOM_SEED)
    rows = []
    for duration in config.SSVEP_SVM_TIME_WINDOWS_SECONDS:
        n_samples = int(round(duration * fs))
        if n_samples > trials.shape[2]:
            raise ValueError(f"数据最长仅 {trials.shape[2] / fs:.3f}s，无法截取 {duration:.1f}s")
        features = []
        max_predictions = []
        for trial in trials:
            _, fused, bands = fbcca_realtime_features(
                trial[:, :n_samples], config.SSVEP_TARGET_FREQUENCIES_HZ, fs,
                config.SSVEP_SVM_NUM_HARMONICS, config.SSVEP_SVM_NUM_FILTERBANKS,
            )
            features.append(fused if config.SSVEP_SVM_FEATURE_MODE == "fused" else bands.ravel())
            max_predictions.append(int(np.nanargmax(fused)))
        features = np.asarray(features)
        max_predictions = np.asarray(max_predictions)
        svm_predictions = np.empty_like(labels)
        for train_idx, test_idx in outer.split(features, labels):
            inner_folds = min(folds, min(np.unique(labels[train_idx], return_counts=True)[1]))
            inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=config.SSVEP_SVM_RANDOM_SEED)
            pipeline = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", probability=True, random_state=config.SSVEP_SVM_RANDOM_SEED))])
            search = GridSearchCV(pipeline, {
                "svc__C": config.SSVEP_SVM_GRID_C,
                "svc__gamma": config.SSVEP_SVM_GRID_GAMMA,
            }, cv=inner, scoring="accuracy", n_jobs=1)
            search.fit(features[train_idx], labels[train_idx])
            svm_predictions[test_idx] = search.predict(features[test_idx])
        for method, predictions in (("FBCCA MAX", max_predictions), ("RBF-SVM nested CV", svm_predictions)):
            accuracy = float(np.mean(predictions == labels))
            rows.append((duration, method, accuracy, compare_itr(accuracy, len(config.SSVEP_TARGET_FREQUENCIES_HZ), duration)))

    table = ["| 时间窗(s) | 方法 | 准确率 | ITR (bit/min) |", "|---:|---|---:|---:|"]
    table.extend(f"| {d:.1f} | {m} | {a:.4f} | {i:.2f} |" for d, m, a, i in rows)
    report = ["# FBCCA MAX 与 SVM 离线对比", "", "结果来自离线数据，不代表在线有效性。", "",
              f"- 数据文件：`{data_path}`", f"- 数据形状：{trials.shape}；采样率：{fs:g} Hz；目标频率：{list(config.SSVEP_TARGET_FREQUENCIES_HZ)}",
              f"- 总试次数：{len(labels)}；每类样本数（目标索引）：`{json.dumps(counts, ensure_ascii=False)}`",
              f"- 随机种子：{config.SSVEP_SVM_RANDOM_SEED}；分层外层折数：{folds}；调参内层折数：最多 {folds}",
              f"- 搜索范围：C={config.SSVEP_SVM_GRID_C}；gamma={config.SSVEP_SVM_GRID_GAMMA}；核=RBF",
              (f"- 在线模型参数：C={selected_params['svc__C']}；gamma={selected_params['svc__gamma']}；"
               f"{folds} 折 CV 后使用全部数据重训；窗口={online_duration:.1f}s"
               if selected_params is not None else "- 未请求训练或覆盖在线模型。"),
              f"- 特征：FBCCA {config.SSVEP_SVM_FEATURE_MODE}；环境：Python {platform.python_version()}，NumPy {np.__version__}，scikit-learn {sklearn.__version__}",
              "- SVM 为嵌套分层交叉验证准确率；FBCCA MAX 在同一外层测试折上的固定判别准确率。", "", *table, ""]
    output = ROOT / "results" / "fbcca_svm_compare.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(table))
    print(f"报告已写入：{output}")
    return 0

""" python tools/ssvep_analysis.py holdout data_save/ssvep_training_data.npz data_save/ssvep_holdout_data.npz
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.FBCCA2 import fbcca_realtime_features


def load_holdout_trials(path):
    """加载训练采集器写出的 NPZ，并将标签统一为目标索引。"""
    with np.load(path, allow_pickle=False) as archive:
        if "trials" not in archive or "labels" not in archive:
            raise ValueError("NPZ 必须包含 trials 和 labels 数组")
        trials = np.asarray(archive["trials"], dtype=np.float64)
        labels = np.asarray(archive["labels"])
        sample_rate = float(archive["sample_rate"]) if "sample_rate" in archive else float(config.SAMPLE_RATE)
    if trials.ndim != 3 or len(trials) != len(labels):
        raise ValueError("trials 必须为 (试次数, 通道数, 时间点数)，且与 labels 等长")
    frequencies = np.asarray(config.SSVEP_TARGET_FREQUENCIES_HZ, dtype=float)
    if np.issubdtype(labels.dtype, np.number) and np.all(np.isin(labels, frequencies)):
        labels = np.asarray([int(np.argmin(abs(frequencies - float(value)))) for value in labels])
    else:
        labels = labels.astype(int)
    if np.any(labels < 0) or np.any(labels >= len(frequencies)):
        raise ValueError("labels 必须是目标频率或从 0 开始的目标索引")
    if trials.shape[1] >= config.CHANNEL_COUNT:
        trials = trials[:, list(config.OCCIPITAL_CHANNELS.values()), :]
    return trials, labels, sample_rate


def itr(accuracy, class_count, duration_seconds):
    """按当前分析窗口时长计算信息传输率（bit/min）。"""
    if accuracy <= 0 or accuracy >= 1 or class_count <= 1:
        return 0.0
    bits = (
        np.log2(class_count)
        + accuracy * np.log2(accuracy)
        + (1 - accuracy) * np.log2((1 - accuracy) / (class_count - 1))
    )
    return float(max(0.0, bits) * 60 / duration_seconds)


def holdout_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_data", help="训练集 NPZ，用于各时间窗单独调参")
    parser.add_argument("holdout_data", help="独立留出集 NPZ，不参与训练或选参")
    parser.add_argument(
        "--output-prefix", default=str(ROOT / "results" / "fbcca_svm_holdout"),
        help="结果文件名前缀；默认写入 results/fbcca_svm_holdout",
    )
    args = parser.parse_args()

    training_path = Path(args.training_data).resolve()
    holdout_path = Path(args.holdout_data).resolve()
    training_trials, training_labels, training_fs = load_holdout_trials(training_path)
    holdout_trials, holdout_labels, holdout_fs = load_holdout_trials(holdout_path)
    if not len(training_labels) or not len(holdout_labels):
        raise ValueError("训练集和留出集都必须至少包含一个试次")
    if training_fs != holdout_fs:
        raise ValueError("训练集与留出集采样率不一致")
    sample_rate = training_fs
    counts = np.unique(training_labels, return_counts=True)[1]
    folds = min(config.SSVEP_SVM_CV_FOLDS, int(np.min(counts)))
    if folds < 2:
        raise ValueError("训练集中每类至少需要 2 个试次，才能交叉验证选参")
    frequencies = np.asarray(config.SSVEP_TARGET_FREQUENCIES_HZ, dtype=float)
    rows = []
    summaries = []
    parameter_rows = []
    for window_seconds in config.SSVEP_SVM_TIME_WINDOWS_SECONDS:
        sample_count = int(round(float(window_seconds) * sample_rate))
        if sample_count > training_trials.shape[2] or sample_count > holdout_trials.shape[2]:
            raise ValueError(
                "{:.1f}s 窗口超过训练集或留出集的最长时长".format(window_seconds)
            )
        training_features = []
        for trial in training_trials:
            _, fused, subbands = fbcca_realtime_features(
                trial[:, :sample_count], frequencies, sample_rate,
                config.SSVEP_SVM_NUM_HARMONICS, config.SSVEP_SVM_NUM_FILTERBANKS,
            )
            features = fused if config.SSVEP_SVM_FEATURE_MODE == "fused" else subbands.ravel()
            training_features.append(features)
        training_features = np.asarray(training_features)
        cv = StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=config.SSVEP_SVM_RANDOM_SEED
        )
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", probability=True,
                         random_state=config.SSVEP_SVM_RANDOM_SEED)),
        ])
        search = GridSearchCV(
            pipeline,
            {
                "svc__C": config.SSVEP_SVM_GRID_C,
                "svc__gamma": config.SSVEP_SVM_GRID_GAMMA,
            },
            cv=cv, scoring="accuracy", n_jobs=1,
        )
        search.fit(training_features, training_labels)
        best_model = search.best_estimator_
        parameter_rows.append(
            "- {:.1f}s：C={}，gamma={}（训练集 {} 折 CV）".format(
                window_seconds, search.best_params_["svc__C"],
                search.best_params_["svc__gamma"], folds,
            )
        )
        svm_correct = 0
        fbcca_correct = 0
        for trial_index, (trial, label) in enumerate(
            zip(holdout_trials, holdout_labels), start=1
        ):
            data = trial[:, :sample_count]
            _, fused, subbands = fbcca_realtime_features(
                data, frequencies, sample_rate,
                config.SSVEP_SVM_NUM_HARMONICS, config.SSVEP_SVM_NUM_FILTERBANKS,
            )
            features = fused if config.SSVEP_SVM_FEATURE_MODE == "fused" else subbands.ravel()
            feature = features.reshape(1, -1)
            svm_prediction = int(best_model.predict(feature)[0])
            confidence = float(np.max(best_model.predict_proba(feature)[0]))
            fbcca_prediction = int(np.nanargmax(fused))
            svm_is_correct = svm_prediction == int(label)
            fbcca_is_correct = fbcca_prediction == int(label)
            svm_correct += int(svm_is_correct)
            fbcca_correct += int(fbcca_is_correct)
            rows.append({
                "window_seconds": float(window_seconds),
                "trial": trial_index,
                "true_index": int(label),
                "true_hz": float(frequencies[label]),
                "svm_index": svm_prediction,
                "svm_hz": float(frequencies[svm_prediction]),
                "svm_confidence": confidence,
                "svm_correct": int(svm_is_correct),
                "fbcca_max_index": fbcca_prediction,
                "fbcca_max_hz": float(frequencies[fbcca_prediction]),
                "fbcca_max_correct": int(fbcca_is_correct),
            })
        total = len(holdout_labels)
        svm_accuracy = svm_correct / total
        fbcca_accuracy = fbcca_correct / total
        summaries.append((window_seconds, svm_correct, fbcca_correct, total,
                          svm_accuracy, fbcca_accuracy,
                          itr(svm_accuracy, len(frequencies), window_seconds),
                          itr(fbcca_accuracy, len(frequencies), window_seconds)))

    output_prefix = Path(args.output_prefix).resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    report_path = output_prefix.with_suffix(".md")
    columns = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    table = ["| 窗口(s) | SVM 正确数 | SVM 准确率 | SVM ITR (bit/min) | FBCCA MAX 正确数 | FBCCA MAX 准确率 | FBCCA MAX ITR (bit/min) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    table.extend(
        "| {:.1f} | {}/{} | {:.4f} | {:.2f} | {}/{} | {:.4f} | {:.2f} |".format(
            window, svm_n, total, svm_acc, svm_itr,
            fbcca_n, total, fbcca_acc, fbcca_itr,
        )
        for window, svm_n, fbcca_n, total, svm_acc, fbcca_acc, svm_itr, fbcca_itr in summaries
    )
    report = [
        "# FBCCA-SVM 多时间窗留出集评估", "",
        "每个窗口的 SVM 仅用训练集独立调参和拟合；留出集不参与选参。", "",
        f"- 训练数据：`{training_path}`",
        f"- 独立留出数据：`{holdout_path}`",
        f"- 训练试次数：{len(training_labels)}；留出试次数：{len(holdout_labels)}",
        f"- 每类留出数量：`{dict((int(k), int(v)) for k, v in zip(*np.unique(holdout_labels, return_counts=True)))}`",
        f"- 采样率：{sample_rate:g} Hz；留出通道数：{holdout_trials.shape[1]}",
        "- 各窗口选出的 SVM 参数：", *parameter_rows,
        "- ITR 按分析窗口时长计算，未计入试次间隔或额外操作时间。",
        "", *table, "", f"逐试次结果：`{csv_path}`。", "",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"报告：{report_path}")
    return 0


# -*- coding: utf-8 -*-
"""按白键试次离线比较钢琴块的 block、ring 与 circles 三种刺激范式。

默认比较编号 1，可直接运行：
    python tools/ssvep_analysis.py piano

比较其他编号时运行：
    python tools/ssvep_analysis.py piano --index 2
"""




import argparse
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.FBCCA2 import fbcca_realtime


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
                if sum(bool(runs.get(paradigm)) for paradigm in PARADIGMS) >= 1
            )
            raise ValueError(
                "找不到会话 {!r} 的范式文件。可用会话：{}".format(
                    session_id, "、".join(available) if available else "无"
                )
            )
        selected_session = session_key
    else:
        available_sessions = sorted(
            key for key, runs in files_by_session.items()
            if sum(bool(runs.get(paradigm)) for paradigm in PARADIGMS) >= 1
        )
        if len(available_sessions) != 1:
            raise ValueError(
                "需要恰好一组含范式数据的会话；找到 {} 组：{}。"
                "请用 --session 会话编号选择。".format(
                    len(available_sessions),
                    "、".join(available_sessions) if available_sessions else "无",
                )
            )
        selected_session = available_sessions[0]

    runs = files_by_session[selected_session]
    selected_paths = {}
    for paradigm in PARADIGMS:
        candidates = runs.get(paradigm, [])
        if not candidates:
            continue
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

    # 新采集文件的 eeg 已在采集线程完成带通；旧文件从原始 EEG 补做同一滤波。
    filter_description = str(metadata.get("eeg", "")).lower()
    has_bandpass = "bandpass" in filter_description or "带通" in filter_description
    if has_bandpass:
        applied_filter = metadata.get("eeg", "NPZ eeg（已带通）")
    else:
        if not 0 < config.PIANO_COMPARE_BANDPASS_LOW_HZ < config.PIANO_COMPARE_BANDPASS_HIGH_HZ < sample_rate / 2:
            raise ValueError("钢琴对比带通频率必须位于 0 至奈奎斯特频率之间")
        notch_b, notch_a = iirnotch(
            config.SSVEP_NOTCH_FREQ_HZ,
            config.SSVEP_NOTCH_QUALITY_FACTOR,
            fs=sample_rate,
        )
        notch_sos = tf2sos(notch_b, notch_a)
        bandpass_sos = butter(
            4,
            (config.PIANO_COMPARE_BANDPASS_LOW_HZ,
             config.PIANO_COMPARE_BANDPASS_HIGH_HZ),
            btype="bandpass", fs=sample_rate, output="sos",
        )
        try:
            eeg = sosfiltfilt(notch_sos, eeg_raw, axis=1)
            eeg = sosfiltfilt(bandpass_sos, eeg, axis=1)
        except ValueError as error:
            raise ValueError("NPZ EEG 数据过短，无法执行零相位带通滤波：{}".format(error))
        applied_filter = "NPZ eeg_raw + {:.1f} Hz 陷波 + {:.1f}–{:.1f} Hz 四阶 Butterworth 零相位带通".format(
            config.SSVEP_NOTCH_FREQ_HZ,
            config.PIANO_COMPARE_BANDPASS_LOW_HZ,
            config.PIANO_COMPARE_BANDPASS_HIGH_HZ,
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
        "applied_filter": applied_filter,
    }


def piano_itr(accuracy, class_count, decision_seconds):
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


def infer_batch_id(run_paths, fallback=None):
    """优先按 piano_<范式>_<编号>.npz 的文件编号归档比较结果。"""
    filename_indices = []
    for path in run_paths.values():
        match = re.fullmatch(
            r"piano_(?:block|ring|circles)(?:_(?:fbcca|jfpm))?_(\d+)",
            Path(path).stem, flags=re.IGNORECASE,
        )
        if match:
            filename_indices.append(match.group(1))
    if len(filename_indices) == len(run_paths) and filename_indices:
        unique_indices = set(filename_indices)
        if len(unique_indices) > 1:
            raise ValueError(
                "所选范式 NPZ 的文件末尾编号不一致，请选择编号相同的文件"
            )
        # 文件名后缀用于配对数据集；旧文件的 metadata.dataset_index 可能不一致。
        return filename_indices[0]

    dataset_indices = set()
    for path in run_paths.values():
        with np.load(path, allow_pickle=False) as archive:
            if "metadata_json" not in archive:
                continue
            metadata = json.loads(str(archive["metadata_json"].item()))
        if metadata.get("dataset_index") is not None:
            dataset_indices.add(str(int(metadata["dataset_index"])))
    if len(dataset_indices) > 1:
        raise ValueError("所选范式 NPZ 的 dataset_index 不一致，不能归为同一批次")
    if dataset_indices:
        return dataset_indices.pop()
    return str(fallback or "custom")


def create_output_directory(results_directory, folder_name):
    """创建不会覆盖旧结果的批次目录；同批次后续运行依次追加 _2、_3。"""
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    base_name = Path(str(folder_name)).name
    if not base_name or base_name in (".", ".."):
        base_name = "piano_paradigm_compare_custom"
    candidate = results_directory / base_name
    suffix = 2
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = results_directory / "{}_{}".format(base_name, suffix)
            suffix += 1


def compare_runs(run_paths, output_prefix):
    paradigms = tuple(paradigm for paradigm in PARADIGMS if paradigm in run_paths)
    if not paradigms:
        raise ValueError("没有可分析的范式数据")
    runs = {
        paradigm: load_run(run_paths[paradigm], paradigm)
        for paradigm in paradigms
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

    sample_rate = reference["sample_rate"]
    latency_seconds = float(config.PIANO_COMPARE_LATENCY_SECONDS)
    update_seconds = float(config.PIANO_COMPARE_UPDATE_INTERVAL_SECONDS)
    time_windows = tuple(float(value) for value in config.PIANO_COMPARE_TIME_WINDOWS_SECONDS)
    detail_rows = []
    summary_rows = []
    weighted_detail_rows = []
    weighted_summary_rows = []
    original_weights = (5, 7, 9, 10, 11, 12, 13, 15, 18)
    if not time_windows or time_windows[-1] > 3.0:
        raise ValueError("加权判断模式要求配置有效且不超过 3 秒的观察窗口")
    selected_weights = original_weights[-len(time_windows):]
    weight_scale = 100.0 / sum(selected_weights)
    weighted_values = [int(round(value * weight_scale))
                       for value in selected_weights]
    weighted_values[-1] += 100 - sum(weighted_values)

    for window_seconds in time_windows:
        window_samples = int(round(window_seconds * sample_rate))
        latency_samples = int(round(latency_seconds * sample_rate))
        decision_seconds = math.ceil(
            (latency_seconds + window_seconds) / update_seconds
        ) * update_seconds
        for paradigm, run in runs.items():
          for algorithm in ("FBCCA",):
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
                    num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
                )
                predicted_index = int(predicted_index)
                true_index = int(epoch["true_index"])
                correct = predicted_index == true_index
                predictions.append((true_index, predicted_index, correct))
                detail_rows.append({
                    "window_seconds": window_seconds,
                    "paradigm": paradigm,
                    "algorithm": algorithm,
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
                "algorithm": algorithm,
                "sample_count": len(predictions),
                "correct_count": correct_count,
                "accuracy": accuracy,
                "itr_bits_per_minute": piano_itr(
                    accuracy, len(roots), decision_seconds
                ),
            })

    if not detail_rows:
        raise ValueError(
            "没有足够长且包含有效目标的采集试次；请确认采集完成并检查窗长配置"
        )

    segment_start_seconds = float(config.PIANO_COMPARE_SINGLE_START_SECONDS)
    segment_end_seconds = float(config.PIANO_COMPARE_SINGLE_END_SECONDS)
    segment_step_seconds = update_seconds
    single_window_seconds = float(
        config.PIANO_COMPARE_SINGLE_WINDOW_SECONDS
    )
    if segment_step_seconds <= 0:
        raise ValueError("单次识别更新间隔必须大于 0")
    if single_window_seconds <= 0:
        raise ValueError("单次识别窗口长度必须大于 0")
    single_window_count = int(math.floor(
        (segment_end_seconds - single_window_seconds - segment_start_seconds)
        / segment_step_seconds + 1e-9
    )) + 1
    single_starts = [
        segment_start_seconds + index * segment_step_seconds
        for index in range(single_window_count)
    ]
    single_window_samples = int(round(single_window_seconds * sample_rate))
    latency_samples = int(round(latency_seconds * sample_rate))
    target_count = len(frequencies)
    single_prediction_counts = {
        (algorithm, paradigm): [
            np.zeros((target_count, target_count + 1), dtype=np.int64)
            for _ in range(single_window_count)
        ]
        for algorithm in ("FBCCA",)
        for paradigm in paradigms
    }
    first_triple_correct_counts = {
        (algorithm, paradigm): np.zeros(target_count, dtype=np.int64)
        for algorithm in ("FBCCA",)
        for paradigm in paradigms
    }
    first_triple_sample_counts = {
        (algorithm, paradigm): np.zeros(target_count, dtype=np.int64)
        for algorithm in ("FBCCA",)
        for paradigm in paradigms
    }
    single_job = 0
    single_job_count = len(runs)
    for paradigm, run in runs.items():
        target_epochs = [
            epoch for epoch in run["epochs"]
            if epoch["true_index"] is not None
        ]
        for algorithm in ("FBCCA",):
            single_job += 1
            print(
                "单次识别准确率 {}/{}：{} / {}".format(
                    single_job, single_job_count, paradigm, algorithm,
                ),
                file=sys.stderr, flush=True,
            )
            # 分类算法的调试输出收起，进度仍写到 stderr。
            with redirect_stdout(StringIO()):
                for epoch_index, epoch in enumerate(target_epochs, start=1):
                    if epoch_index == 1 or epoch_index % 10 == 0:
                        print(
                            "  试次 {}/{}".format(epoch_index, len(target_epochs)),
                            file=sys.stderr, flush=True,
                        )
                    true_index = int(epoch["true_index"])
                    first_triple_sample_counts[(algorithm, paradigm)][true_index] += 1
                    for single_index, single_start in enumerate(single_starts):
                        window_start = (
                            int(epoch["start_index"])
                            + latency_samples
                            + int(round(single_start * sample_rate))
                        )
                        window_end = window_start + single_window_samples
                        if window_end > int(epoch["end_index"]):
                            single_prediction_counts[(algorithm, paradigm)][single_index][
                                true_index, -1
                            ] += 1
                            continue
                        offset = window_start - int(
                            run["metadata"]["sample_start_index"]
                        )
                        eeg = run["eeg"][:, offset:offset + single_window_samples]
                        if eeg.shape[1] != single_window_samples:
                            single_prediction_counts[(algorithm, paradigm)][single_index][
                                true_index, -1
                            ] += 1
                            continue
                        prediction, _ = fbcca_realtime(
                            eeg, frequencies, sample_rate,
                            num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                            num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
                        )
                        prediction = int(prediction)
                        column = prediction if 0 <= prediction < target_count else -1
                        single_prediction_counts[(algorithm, paradigm)][single_index][
                            true_index, column
                        ] += 1
                    seed_window = time_windows[0] - update_seconds
                    cumulative_predictions = []
                    for cumulative_seconds in (seed_window,) + time_windows:
                        cumulative_samples = int(round(
                            cumulative_seconds * sample_rate
                        ))
                        start_index = int(epoch["start_index"]) + latency_samples
                        end_index = start_index + cumulative_samples
                        if end_index > int(epoch["end_index"]):
                            cumulative_predictions.append(None)
                            continue
                        offset = start_index - int(
                            run["metadata"]["sample_start_index"]
                        )
                        eeg = run["eeg"][:, offset:offset + cumulative_samples]
                        if eeg.shape[1] != cumulative_samples:
                            cumulative_predictions.append(None)
                            continue
                        prediction, _ = fbcca_realtime(
                            eeg, frequencies, sample_rate,
                            num_harms=config.PIANO_SSVEP_NUM_HARMONICS,
                            num_fbs=config.PIANO_SSVEP_NUM_FILTERBANKS,
                        )
                        prediction = int(prediction)
                        cumulative_predictions.append(
                            prediction if 0 <= prediction < target_count else None
                        )
                    previous_prediction = None
                    consecutive_count = 0
                    first_triple_prediction = None
                    for prediction in cumulative_predictions:
                        if prediction is None:
                            previous_prediction = None
                            consecutive_count = 0
                        elif prediction == previous_prediction:
                            consecutive_count += 1
                        else:
                            previous_prediction = prediction
                            consecutive_count = 1
                        if consecutive_count == config.PIANO_COMPARE_CONFIRMATIONS:
                            first_triple_prediction = prediction
                            break
                    if first_triple_prediction is None:
                        first_triple_prediction = cumulative_predictions[-1]
                    if first_triple_prediction == true_index:
                        first_triple_correct_counts[(algorithm, paradigm)][true_index] += 1

    # 同一试次按每窗权重累计预测目标分；首次达到 70 分即输出，否则取最高分。
    for paradigm, run in runs.items():
      for algorithm in ("FBCCA",):
        by_trial = {}
        for row in detail_rows:
            if row["paradigm"] == paradigm and row["algorithm"] == algorithm:
                by_trial.setdefault(row["trial_id"], {})[
                    row["window_seconds"]
                ] = row
        outcomes = []
        decision_durations = []
        for epoch in run["epochs"]:
            if epoch["true_index"] is None:
                continue
            predictions = by_trial.get(epoch.get("trial_id"), {})
            scores = [0.0] * len(roots)
            decision_index = None
            for window_seconds, weight in zip(time_windows, weighted_values):
                prediction = predictions.get(window_seconds)
                if prediction is None:
                    break
                scores[int(prediction["predicted_index"])] += weight
                if scores[int(prediction["predicted_index"])] >= 70:
                    decision_index = int(prediction["predicted_index"])
                    break
            if decision_index is None and len(predictions) == len(time_windows) and scores:
                decision_index = int(np.argmax(scores))
            if decision_index is None:
                continue
            correct = decision_index == int(epoch["true_index"])
            outcomes.append(correct)
            decision_durations.append(
                latency_seconds + float(window_seconds)
            )
            weighted_detail_rows.append({
                "paradigm": paradigm, "algorithm": algorithm,
                "trial_id": epoch.get("trial_id"),
                "true_root": roots[int(epoch["true_index"])],
                "predicted_root": roots[decision_index],
                "decision_window_seconds": window_seconds,
                "scores_by_root": json.dumps(dict(zip(roots, scores)), ensure_ascii=False),
                "correct": int(correct),
            })
        count = len(outcomes)
        accuracy = float(np.mean(outcomes)) if count else 0.0
        mean_decision_seconds = (
            float(np.mean(decision_durations)) if decision_durations else 3.0
        )
        weighted_summary_rows.append({
            "paradigm": paradigm, "algorithm": algorithm,
            "correct_count": sum(outcomes),
            "sample_count": count, "accuracy": accuracy,
            "mean_decision_seconds": mean_decision_seconds,
            "itr_bits_per_minute": piano_itr(
                accuracy, len(roots), mean_decision_seconds
            ),
        })

    wide_summary_rows = []
    for window_seconds in sorted({row["window_seconds"] for row in summary_rows}):
        wide_row = {"window_seconds": window_seconds}
        for paradigm in paradigms:
            row = next(
                item for item in summary_rows
                if item["window_seconds"] == window_seconds
                and item["paradigm"] == paradigm
                and item["algorithm"] == "FBCCA"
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
    report_path = output_prefix.with_suffix(".md")
    frequency_report_path = output_prefix.with_name(
        output_prefix.name + "_frequency_accuracy.md"
    )
    combined_report_path = output_prefix.with_name(
        output_prefix.name + "_weighted_and_single_accuracy.md"
    )
    frequency_curve_path = output_prefix.with_name(
        output_prefix.name + "_frequency_accuracy_over_time.png"
    )
    first_triple_accuracy_path = output_prefix.with_name(
        output_prefix.name + "_first_three_same_accuracy_by_frequency.png"
    )

    figure, axes = plt.subplots(
        len(paradigms), 1,
        figsize=(15, max(4.5, 4.2 * len(paradigms))),
        sharex=True, sharey=True, squeeze=False,
    )
    prediction_times = np.asarray(single_starts) + single_window_seconds
    colors = plt.get_cmap("tab10").colors
    for paradigm_index, paradigm in enumerate(paradigms):
        for algorithm_index, algorithm in enumerate(("FBCCA",)):
            axis = axes[paradigm_index, algorithm_index]
            for target_index, frequency in enumerate(frequencies):
                accuracies = []
                for matrix in single_prediction_counts[(algorithm, paradigm)]:
                    row_total = int(matrix[target_index].sum())
                    accuracies.append(
                        matrix[target_index, target_index] / row_total
                        if row_total else np.nan
                    )
                axis.plot(
                    prediction_times, np.asarray(accuracies) * 100.0,
                    marker="o", linewidth=1.8, markersize=4,
                    color=colors[target_index % len(colors)],
                    label="{:.3f} Hz".format(frequency),
                )
            axis.set_title("{} · {}".format(paradigm, algorithm))
            axis.set_ylim(0, 100)
            axis.set_yticks(np.arange(0, 101, 20))
            axis.grid(True, alpha=0.3)
            axis.legend(loc="best", fontsize=8, ncol=2)
    figure.supxlabel("时间（秒，视觉延迟后；窗口末端）")
    figure.supylabel("单次识别准确率（%）")
    figure.suptitle(
        "各目标频率单次识别准确率随时间变化\n"
        "每 {:.2f}s 更新一次，滑动窗 {:.2f}s".format(
            segment_step_seconds, single_window_seconds,
        ),
        fontsize=14,
    )
    figure.tight_layout(rect=(0.03, 0.03, 1, 0.93))
    figure.savefig(frequency_curve_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(
        len(paradigms), 1,
        figsize=(15, max(4.5, 4.2 * len(paradigms))),
        sharex=True, sharey=True, squeeze=False,
    )
    frequency_positions = np.arange(target_count)
    frequency_labels = ["{:.3f}".format(value) for value in frequencies]
    for paradigm_index, paradigm in enumerate(paradigms):
        for algorithm_index, algorithm in enumerate(("FBCCA",)):
            axis = axes[paradigm_index, algorithm_index]
            positive_counts = first_triple_correct_counts[(algorithm, paradigm)]
            sample_counts = first_triple_sample_counts[(algorithm, paradigm)]
            accuracies = np.divide(
                positive_counts * 100.0, sample_counts,
                out=np.full(target_count, np.nan, dtype=float),
                where=sample_counts > 0,
            )
            axis.plot(
                frequency_positions, accuracies, marker="o", linewidth=2,
                color="#2878B5",
            )
            for index, (positive, total, accuracy) in enumerate(zip(
                positive_counts, sample_counts, accuracies
            )):
                if total:
                    axis.annotate(
                        "{}/{}".format(int(positive), int(total)),
                        (index, accuracy), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8,
                    )
            axis.set_title("{} · {}".format(paradigm, algorithm))
            axis.set_xticks(frequency_positions, frequency_labels, rotation=35)
            axis.set_ylim(0, 100)
            axis.set_yticks(np.arange(0, 101, 20))
            axis.grid(True, alpha=0.3)
    figure.supxlabel("目标频率（Hz）")
    figure.supylabel("首次三连确认准确率（%）")
    figure.suptitle(
        "首次连续 {} 次输出同一频率的准确率\n".format(
            config.PIANO_COMPARE_CONFIRMATIONS) +
        "每个试次采用首次三连结果；若无三连则取 0–3s 累计窗预测；标注为正确数/总样本数",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.03, 0.03, 1, 0.89))
    figure.savefig(first_triple_accuracy_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    algorithm_tables = {}
    for algorithm, suffix in (("FBCCA", ""),):
        table = [
            "| 窗口(s) | {} |".format(" | ".join(
                "{} {}".format(paradigm, metric)
                for paradigm in paradigms
                for metric in ("正确数", "准确率", "ITR (bit/min)")
            )),
            "|---:|{}|".format("|".join(":---:|---:|---:" for _ in paradigms)),
        ]
        for row in wide_summary_rows:
            cells = ["{:.2f}".format(row["window_seconds"])]
            for paradigm in paradigms:
                cells.extend((
                    row["{}{}_correct".format(paradigm, suffix)],
                    "{:.4f}".format(row["{}{}_accuracy".format(paradigm, suffix)]),
                    "{:.2f}".format(row["{}{}_itr_bits_per_minute".format(paradigm, suffix)]),
                ))
            table.append("| " + " | ".join(cells) + " |")
        algorithm_tables[algorithm] = table
    report = [
        "# 钢琴块刺激模式离线对比", "",
        "结果基于采集的连续 EEG 离线重切窗，不代表现场完整实验验证。", "",
        "- 本次参与比较：{}；未提供：{}。".format(
            "、".join(paradigms),
            "、".join(p for p in PARADIGMS if p not in paradigms) or "无",
        ),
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
        "- FBCCA 谐波数：{}；滤波子带数：{}。".format(
            config.PIANO_SSVEP_NUM_HARMONICS, len(config.FBCCA_SUB_BANDS_HZ)
        ),
        "- ITR 决策时长按视觉延迟加分析窗长，并向上取整到更新周期；未计入试次间停顿及目标切换时间。",
        "- 各范式独立统计所有完整采集试次；同一白键的 {} 次重复各自计入准确率和 ITR，错误判断不会触发补采。".format(
            config.PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY
        ),
        "", "## FBCCA", "", *algorithm_tables["FBCCA"], "",
        "加权结果和单次识别准确率曲线见：`{}`。首次三连确认准确率（按目标频率）见：`{}`。".format(
            combined_report_path, first_triple_accuracy_path
        ), "",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    weighted_tables = {}
    for algorithm in ("FBCCA",):
        weighted_table = [
            "| 范式 | 正确数 | 准确率 | 平均决策时长(s) | ITR (bit/min) |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in weighted_summary_rows:
            if row["algorithm"] == algorithm:
                weighted_table.append("| {} | {}/{} | {:.4f} | {:.2f} | {:.2f} |".format(
                    row["paradigm"], row["correct_count"], row["sample_count"],
                    row["accuracy"], row["mean_decision_seconds"],
                    row["itr_bits_per_minute"]
                ))
        weighted_tables[algorithm] = weighted_table
    weighted_report = [
        "# 钢琴块刺激模式加权离线对比", "",
        "结果基于采集的连续 EEG 离线重切窗，不代表现场完整实验验证。", "",
        "- 每窗权重：{}；累计达到 70 分提前输出，否则数据完整时在 3.00 秒输出最高分目标。".format(
            "/".join(str(value) for value in weighted_values)
        ),
        "", "## FBCCA", "", *weighted_tables["FBCCA"], "",
        "逐窗及逐频率结果分别见主报告和频率报告。", "",
    ]
    single_accuracy_report = [
        "## 单次识别准确率曲线", "",
        "每 {:.2f}s 更新一次结果，每次使用 {:.2f}s 滑动窗。横坐标为视觉延迟后的窗口末端时间，纵坐标为各目标频率单独计算的识别准确率。".format(
            segment_step_seconds, single_window_seconds,
        ), "",
        "![七个目标频率单次识别准确率曲线]({})".format(
            frequency_curve_path.name
        ), "",
    ]
    combined_report = weighted_report + ["", "---", ""] + single_accuracy_report
    combined_report_path.write_text("\n".join(combined_report), encoding="utf-8")

    frequency_report = ["# 钢琴块不同目标频率准确率对比", ""]
    for algorithm in ("FBCCA",):
        for window_seconds, is_weighted in [
            *((value, False) for value in time_windows), ("加权", True)
        ]:
            section = "{} 加权".format(algorithm) if is_weighted else (
                "{} · {:.2f}s 窗口".format(algorithm, window_seconds)
            )
            frequency_report.extend([
                "## {}".format(section), "",
                "| 目标频率(Hz) | {} |".format(" | ".join(
                    "{} {}".format(paradigm, metric)
                    for paradigm in paradigms
                    for metric in ("正确数", "准确率")
                )),
                "|---:|{}|".format("|".join(":---:|---:" for _ in paradigms)),
            ])
            for target_index, frequency in enumerate(frequencies):
                cells = ["{:.3f}".format(frequency)]
                for paradigm in paradigms:
                    if is_weighted:
                        rows = [
                            row for row in weighted_detail_rows
                            if row["algorithm"] == algorithm
                            and row["paradigm"] == paradigm
                            and roots.index(row["true_root"]) == target_index
                        ]
                    else:
                        rows = [
                            row for row in detail_rows
                            if row["algorithm"] == algorithm
                            and row["paradigm"] == paradigm
                            and row["window_seconds"] == window_seconds
                            and row["true_index"] == target_index
                        ]
                    correct = sum(row["correct"] for row in rows)
                    cells.extend((
                        "{}/{}".format(correct, len(rows)),
                        "{:.4f}".format(correct / len(rows) if rows else 0.0),
                    ))
                frequency_report.append("| " + " | ".join(cells) + " |")
            frequency_report.append("")
    frequency_report_path.write_text("\n".join(frequency_report), encoding="utf-8")
    return (
        report_path, combined_report_path, frequency_report_path,
        frequency_curve_path, first_triple_accuracy_path,
    )


def piano_compare_main(argv=None):
    parser = argparse.ArgumentParser(
        description="分析钢琴 block、ring、circles 刺激模式的 FBCCA 分类结果。",
        epilog=(
            "直接运行 piano 子命令会列出可用数据组供选择；"
            "也可通过 --subject 和 --index 指定数据。"
        ),
    )
    parser.add_argument(
        "--index", type=int, default=None,
        help="数据集编号；省略时进入交互选择（支持只分析一个范式）",
    )
    parser.add_argument(
        "--session", help="兼容旧版文件名：按旧会话编号自动配对文件",
    )
    parser.add_argument(
        "--subject", help="从对应受试者目录选择数据，并将分析结果写入同名结果目录",
    )
    parser.add_argument("--block", help="手动指定 block 范式采集 NPZ")
    parser.add_argument("--ring", help="手动指定 ring 范式采集 NPZ")
    parser.add_argument("--circles", help="手动指定 circles 范式采集 NPZ")
    parser.add_argument(
        "--output", "--output-name", dest="output_name",
        help="results 下的输出文件夹名称；目录已存在时自动追加 _2、_3……",
    )
    args = parser.parse_args(argv)

    explicit_paths = {name: getattr(args, name) for name in PARADIGMS}
    provided_paths = [path for path in explicit_paths.values() if path]
    data_directory = ROOT / config.PIANO_COMPARE_DATA_DIRECTORY
    interactive = not (args.session or args.subject or args.index is not None
                       or provided_paths)
    if interactive:
        groups = {}
        for paradigm in PARADIGMS:
            pattern = re.compile(r"^piano_{}_([0-9]+)\.npz$".format(paradigm))
            if data_directory.is_dir():
                for path in data_directory.rglob("piano_{}_*.npz".format(paradigm)):
                    match = pattern.match(path.name)
                    if match:
                        key = (path.parent, int(match.group(1)))
                        groups.setdefault(key, {})[paradigm] = path
        options = sorted(
            ((folder, index, paths) for (folder, index), paths in groups.items()
             if paths),
            key=lambda item: (item[0].name.casefold(), item[1]),
        )
        if not options:
            parser.error("没有找到范式数据组：{}".format(data_directory))
        print("可用于 FBCCA 分析的数据组：")
        for option_index, (folder, dataset_index, paths) in enumerate(options, 1):
            present = ", ".join(name for name in PARADIGMS if name in paths)
            print("  {}) 受试者 {} / 数据组 {}（范式：{}）".format(
                option_index, folder.name, dataset_index, present
            ))
        while True:
            try:
                choice = input("请输入要分析的数据组序号（q 退出）：").strip()
            except (EOFError, KeyboardInterrupt):
                print("已取消。")
                return 0
            if choice.casefold() == "q":
                print("已取消。")
                return 0
            if choice.isdigit() and 1 <= int(choice) <= len(options):
                selected_folder, args.index, _ = options[int(choice) - 1]
                args.subject = selected_folder.name
                break
            print("请输入 1 到 {} 之间的序号，或输入 q 退出。".format(len(options)))

    if args.session and (provided_paths or args.subject):
        parser.error("--session 不能与 --subject 或手动文件路径参数同时使用")
    if args.index is not None and args.index < 1:
        parser.error("--index 必须是大于 0 的整数")

    if provided_paths:
        run_paths = {
            paradigm: path for paradigm, path in explicit_paths.items() if path
        }
        output_id = None
        subject_id = Path(next(iter(run_paths.values()))).parent.name
        parent_dirs = {Path(path).resolve().parent for path in run_paths.values()}
        if len(parent_dirs) > 1:
            parser.error("手动指定的采集文件必须来自同一个受试者目录")
    elif args.session:
        try:
            run_paths, output_id = discover_run_paths(
                data_directory, session_id=args.session
            )
        except ValueError as error:
            parser.error(str(error))
        subject_id = output_id
    else:
        if args.index is None:
            args.index = 1
        candidate_groups = {}
        for paradigm in PARADIGMS:
            filename = "piano_{}_{}.npz".format(paradigm, args.index)
            candidates = list(data_directory.rglob(filename)) if data_directory.is_dir() else []
            if args.subject:
                candidates = [path for path in candidates
                              if path.parent.name == args.subject]
            for path in candidates:
                candidate_groups.setdefault(path.parent, {})[paradigm] = path
        complete_groups = {
            folder: paths for folder, paths in candidate_groups.items()
            if paths
        }
        if len(complete_groups) != 1:
            found = sorted(folder.name for folder in complete_groups)
            parser.error(
                "数据集编号 {} 匹配到 {} 个受试者目录{}；请用 --subject 指定。".format(
                    args.index, len(complete_groups),
                    ("：" + "、".join(found)) if found else "",
                )
            )
        subject_folder, run_paths = next(iter(complete_groups.items()))
        subject_id = subject_folder.name
        if not run_paths:
            parser.error("受试者目录中没有可用范式数据。")
        output_id = str(args.index)

    batch_id = infer_batch_id(run_paths, fallback=output_id)
    folder_name = args.output_name or "piano_paradigm_compare_{}".format(batch_id)
    safe_subject_id = re.sub(r"[^\w.-]+", "_", str(subject_id), flags=re.UNICODE).strip("._")
    if not safe_subject_id:
        safe_subject_id = "unknown_subject"
    source_directories = {Path(path).resolve().parent for path in run_paths.values()}
    subject_directory = (
        next(iter(source_directories)) if len(source_directories) == 1
        else ROOT / config.PIANO_COMPARE_DATA_DIRECTORY / safe_subject_id
    )
    output_directory = create_output_directory(
        subject_directory / "analysis", folder_name
    )
    output_prefix = output_directory / "piano_paradigm_compare"

    print("使用的采集文件：")
    for paradigm in PARADIGMS:
        if paradigm in run_paths:
            print("  {}: {}".format(paradigm, run_paths[paradigm]))
        else:
            print("  {}: 缺少，跳过".format(paradigm))
    outputs = compare_runs(
        run_paths, output_prefix,
    )
    for path in outputs:
        print("已生成：{}".format(path))
    print("本次结果目录：{}".format(output_directory))
    return 0

def main(argv=None):
    """按子命令分派离线分析任务，参数细节由对应任务解析。"""
    import sys

    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        print("用法：python tools/ssvep_analysis.py {compare|holdout|piano} ...")
        print("  compare  交叉验证比较 FBCCA 与 SVM，可选 --train-model")
        print("  holdout  用训练集调参并在独立留出集评估")
        print("  piano    比较钢琴三种刺激范式的离线结果")
        return 0 if arguments else 2

    mode = arguments.pop(0)
    original_argv = sys.argv[:]
    sys.argv = [original_argv[0]] + arguments
    try:
        if mode == "compare":
            return compare_main()
        if mode == "holdout":
            return holdout_main()
        if mode == "piano":
            return piano_compare_main()
        raise ValueError("未知分析模式：{}（请选择 compare、holdout 或 piano）".format(mode))
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("离线分析失败：{}".format(exc), file=sys.stderr)
        raise SystemExit(2)
