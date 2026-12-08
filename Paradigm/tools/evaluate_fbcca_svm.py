"""使用训练集调参并在独立留出集上评估 FBCCA 与 SVM 分类效果。

输入：训练数据 NPZ 和独立留出数据 NPZ。
示例：python tools/evaluate_fbcca_svm.py data_save/ssvep_training_data.npz data_save/ssvep_holdout_data.npz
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


def load_trials(path):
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


def main():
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
    training_trials, training_labels, training_fs = load_trials(training_path)
    holdout_trials, holdout_labels, holdout_fs = load_trials(holdout_path)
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


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        raise SystemExit(2)
