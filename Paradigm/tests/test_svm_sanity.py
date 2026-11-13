"""SSVEPClassifier 合成特征与模型持久化自检。"""
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import SSVEP_TARGET_FREQUENCIES_HZ
from src.svm_classifier import SSVEPClassifier


def main():
    rng = np.random.default_rng(20261110)
    features = np.vstack([rng.normal(i * 2.0, 0.15, (12, 4)) for i in range(4)])
    labels = np.repeat(np.arange(4), 12)
    classifier = SSVEPClassifier().fit(features, labels)
    expected = classifier.predict(features)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory) / "classifier.joblib"
        classifier.save(path)
        restored = SSVEPClassifier.load(path)
        actual = restored.predict(features)
        assert np.array_equal(expected, actual)
        assert np.array_equal(classifier.predict_proba(features), restored.predict_proba(features))
        assert restored.scaler.mean_.shape == (features.shape[1],)
        payload = joblib.load(path)
        payload["metadata"]["target_frequencies_hz"] = [99.0]
        joblib.dump(payload, path)
        try:
            SSVEPClassifier.load(path)
        except ValueError as exc:
            assert "频率" in str(exc)
        else:
            raise AssertionError("频率列表不匹配时应拒绝加载")
    print("SSVEPClassifier 合成特征、保存/加载、预测一致性、scaler 持久化及频率校验均通过")


if __name__ == "__main__":
    main()
