"""比较 FBCCA 与 RBF-SVM 的离线分类表现。

输入：包含 ``trials``、``labels`` 的 NPZ 数据集，可选 ``sample_rate``。
功能：使用同一组 EEG 试次运行 FBCCA 和 RBF-SVM，汇总准确率及 ITR 等指标。
运行：python comparisons/compare_fbcca_svm.py <数据集.npz>
输出：控制台报告，以及脚本指定位置的评估结果文件。
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from src.FBCCA2 import fbcca_realtime_features
from src.svm_classifier import SSVEPClassifier


def load_trials(path):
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


def itr(accuracy, classes, duration):
    if accuracy <= 0 or accuracy >= 1 or classes <= 1:
        return 0.0
    bits = np.log2(classes) + accuracy * np.log2(accuracy) + (1 - accuracy) * np.log2((1 - accuracy) / (classes - 1))
    return float(max(0.0, bits) * 60 / duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="包含 trials/labels 的 NPZ 离线数据文件")
    parser.add_argument(
        "--train-model", action="store_true",
        help="对全部离线样本训练并保存在线推断模型（不参与交叉验证准确率计算）",
    )
    args = parser.parse_args()
    data_path = Path(args.data).resolve()
    trials, labels, fs = load_trials(data_path)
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
            rows.append((duration, method, accuracy, itr(accuracy, len(config.SSVEP_TARGET_FREQUENCIES_HZ), duration)))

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


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"实验失败：{exc}", file=sys.stderr)
        raise SystemExit(2)
