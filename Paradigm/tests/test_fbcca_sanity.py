"""Standalone synthetic sanity checks for the project's realtime FBCCA.

Run with: py -3 tests/test_fbcca_sanity.py
No project algorithm code is changed by this test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import SSVEP_TARGET_FREQUENCIES_HZ  # noqa: E402
from src.FBCCA2 import cca_reference, filterbank, fbcca_realtime, my_cca  # noqa: E402


FS = 500
CHANNELS = 3
DURATION = 4.0 - 0.14
TRIALS_PER_CLASS = 8
HARMONICS = 4
FILTERBANKS = 4
SEED = 20261109


def synthesize(freq: float, rng: np.random.Generator, noise: float = 0.10) -> np.ndarray:
    n = int(FS * DURATION)
    t = np.arange(n) / FS
    phases = rng.uniform(0, 2 * np.pi, (CHANNELS, HARMONICS))
    gains = rng.uniform(0.7, 1.3, CHANNELS)
    x = np.zeros((CHANNELS, n))
    for ch in range(CHANNELS):
        for h in range(1, HARMONICS + 1):
            x[ch] += gains[ch] * (1 / h) * np.sin(2 * np.pi * h * freq * t + phases[ch, h - 1])
    return x + rng.normal(0, noise, x.shape)


def diagnose(x: np.ndarray, label: str) -> None:
    ref = cca_reference(SSVEP_TARGET_FREQUENCIES_HZ, FS, x.shape[1], HARMONICS)
    fb = filterbank(x, FS, FILTERBANKS)
    corr = np.array([my_cca(fb[i], ref)[1] for i in range(FILTERBANKS)])
    weights = np.array([i ** -1.25 + 0.25 for i in range(1, FILTERBANKS + 1)])
    scores = np.nansum(corr ** 2 * weights[:, None], axis=0)
    print(f"\n{label}: input={x.shape}, subbands={fb.shape}, reference={ref.shape}")
    print("  CCA per subband (rows) and frequency (columns):\n", np.array2string(corr, precision=4))
    print("  fused scores:", np.array2string(scores, precision=5))
    return scores


def main() -> int:
    rng = np.random.default_rng(SEED)
    freqs = np.asarray(SSVEP_TARGET_FREQUENCIES_HZ, dtype=float)
    truth, predicted, cca_predicted, wide_cca_predicted = [], [], [], []
    print(f"targets={freqs.tolist()}, fs={FS}, channels={CHANNELS}, duration={DURATION:.3f}s, trials/class={TRIALS_PER_CLASS}")

    for true_idx, freq in enumerate(freqs):
        for trial in range(TRIALS_PER_CLASS):
            x = synthesize(freq, rng)
            scores = diagnose(x, f"synthetic true={freq:g}Hz trial={trial + 1}")
            idx, score = fbcca_realtime(x, freqs, FS, HARMONICS, FILTERBANKS)
            truth.append(true_idx)
            predicted.append(idx)
            # Conventional single-band CCA baseline on the first (broadest) subband.
            cca_predicted.append(int(np.nanargmax(my_cca(filterbank(x, FS, 1)[0], cca_reference(freqs, FS, x.shape[1], HARMONICS))[1])))
            wide_cca_predicted.append(int(np.nanargmax(my_cca(x, cca_reference(freqs, FS, x.shape[1], HARMONICS))[1])))
            print(f"  truth={true_idx}({freq:g}Hz), FBCCA={idx}({freqs[idx]:g}Hz), fused_return={score:.5f}, CCA={cca_predicted[-1]}")

    acc = float(np.mean(np.asarray(truth) == predicted))
    cca_acc = float(np.mean(np.asarray(truth) == cca_predicted))
    wide_cca_acc = float(np.mean(np.asarray(truth) == wide_cca_predicted))
    print(f"\nA synthetic accuracy: FBCCA={acc:.3%}; first-subband CCA={cca_acc:.3%}; wideband CCA={wide_cca_acc:.3%}; chance={1/len(freqs):.3%}")
    assert acc >= 0.95, f"Synthetic FBCCA accuracy below 95%: {acc:.3%}"

    noise_pred = []
    for i in range(400):
        x = rng.normal(0, 1, (CHANNELS, int(FS * DURATION)))
        noise_pred.append(fbcca_realtime(x, freqs, FS, HARMONICS, FILTERBANKS)[0])
    noise_counts = np.bincount(noise_pred, minlength=len(freqs))
    noise_pct = noise_counts / len(noise_pred) * 100
    print(f"B noise predictions={noise_counts.tolist()}, percentages={np.round(noise_pct, 1).tolist()}, chance per class=25.0%")
    print("  approximate uniformity (15%-35% each):", bool(np.all((noise_pct >= 15) & (noise_pct <= 35))))

    print("\nC constant/zero inputs:")
    for name, x in (("zero", np.zeros((CHANNELS, int(FS * DURATION)))), ("constant", np.full((CHANNELS, int(FS * DURATION)), 2.0))):
        try:
            print(name, fbcca_realtime(x, freqs, FS, HARMONICS, FILTERBANKS))
        except Exception as exc:
            print(name, "raises", type(exc).__name__, str(exc))
            if name == "constant":
                assert isinstance(exc, ValueError) and "方差" in str(exc)

    # EEG 输入单位为伏特；10 µV 量级的有效正弦不能被误判为常量。
    t = np.arange(int(FS * DURATION)) / FS
    microvolt_eeg = np.vstack([
        10e-6 * np.sin(2 * np.pi * freqs[0] * t + phase)
        for phase in (0.0, 0.7, 1.4)
    ])
    microvolt_result = fbcca_realtime(microvolt_eeg, freqs, FS, HARMONICS, FILTERBANKS)
    print("10 uV scale signal accepted =>", microvolt_result)

    print("\nD boundaries:")
    for name, x in (("single channel", synthesize(freqs[0], rng)[:1]), ("short 0.5s", synthesize(freqs[0], rng)[:, :250])):
        try:
            print(name, "shape", x.shape, "=>", fbcca_realtime(x, freqs, FS, HARMONICS, FILTERBANKS))
        except Exception as exc:
            print(name, "shape", x.shape, "raises", type(exc).__name__, str(exc))
    try:
        x = synthesize(freqs[0], rng)
        print("single trial =>", fbcca_realtime(x, freqs, FS, HARMONICS, FILTERBANKS))
    except Exception as exc:
        print("single trial raises", type(exc).__name__, str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
