# -*- coding: utf-8 -*-
"""
ADS1299 连续采集模式验证（干电极/外部信号）

目的：
  在无固定电极条件下，验证连续采集链路能否采到有意义信号。
  脚本发送 '1' 进入连续模式，采集 N 秒，输出时域统计、频段能量、
  通道间相关性，并给判读建议。

典型用法：
  1) 悬空：看噪声底与饱和情况
  2) 手指/手腕/耳垂接触电极：看心电串扰、肌电伪迹
  3) 手靠近/远离：看 50Hz 工频响应
  4) 咬牙/眨眼：看肌电爆发

协议：AA 55 + 8 个 little-endian float32 + 5A，35 字节，921600 baud，500 SPS
运行：
  D:\\conda\\envs\\YuEEG\\python.exe E:\\bci\\YuEEG\\Paradigm\\check_continuous.py
"""

import struct
import sys
import time

import numpy as np
import serial
from scipy import signal


# -------------------- 可配置参数 --------------------
SERIAL_PORT = "COM7"
BAUD_RATE = 921600
SAMPLE_RATE = 500
CHANNEL_COUNT = 8
HEADER = b"\xAA\x55"
TAIL = 0x5A
FRAME_SIZE = 2 + CHANNEL_COUNT * 4 + 1

CAPTURE_SECONDS = 5.0
POST_CMD_DELAY = 0.4
FIRST_FRAME_TIMEOUT = 15.0

# 饱和判定：|V| 超过满量程 0.1875V 的 95% 视为贴轨
RAIL_V = 0.1875
RAIL_RATIO = 0.95

# 判读阈值
NOISE_STD_MIN_UV = 0.5       # 低于此值说明几乎没有信号（可能是短路/配置错）
NOISE_STD_MAX_UV = 200.0     # 高于此值说明噪声/干扰很大
LINE_NOISE_WARN_RATIO = 0.30 # 50Hz 能量占总能量比例超过此值则告警


# -------------------- 帧解析 --------------------
def parse_frames(rx_buffer):
    frames = []
    tail_errors = 0
    nan_inf = 0
    while True:
        idx = rx_buffer.find(HEADER)
        if idx < 0:
            if rx_buffer.endswith(HEADER[:1]):
                rx_buffer[:] = rx_buffer[-1:]
            else:
                rx_buffer.clear()
            break
        if idx:
            del rx_buffer[:idx]
        if len(rx_buffer) < FRAME_SIZE:
            break
        frame = rx_buffer[:FRAME_SIZE]
        if frame[-1] != TAIL:
            tail_errors += 1
            del rx_buffer[0]
            continue
        payload = frame[len(HEADER):-1]
        values = struct.unpack("<8f", payload)
        del rx_buffer[:FRAME_SIZE]
        if not np.isfinite(values).all():
            nan_inf += 1
            continue
        frames.append(values)
    return frames, tail_errors, nan_inf


# -------------------- 采集 --------------------
def capture(ser, duration):
    samples, timestamps = [], []
    tail_errors = nan_inf = 0
    rx_buffer = bytearray()
    deadline = time.monotonic() + duration

    while time.monotonic() < deadline:
        waiting = ser.in_waiting
        chunk = ser.read(waiting if waiting > 0 else 1)
        if not chunk:
            continue
        rx_buffer.extend(chunk)
        frames, te, ni = parse_frames(rx_buffer)
        tail_errors += te
        nan_inf += ni
        now = time.monotonic()
        for v in frames:
            samples.append(v)
            timestamps.append(now)

    if samples:
        samples = np.asarray(samples, dtype=np.float64)
    else:
        samples = np.zeros((0, CHANNEL_COUNT))

    return samples, {"tail_errors": tail_errors, "nan_inf": nan_inf}, timestamps


# -------------------- 分析 --------------------
def band_energy(psd, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def detect_ecg(sig, fs):
    """标准 QRS 检测：5~15Hz 带通（Pan-Tompkins 频段）。
    返回 (n_rpeaks, heart_rate_bpm, r_amp_uv, snr)。"""
    if len(sig) < int(fs * 2):
        return 0, 0.0, 0.0, 0.0
    # 5~15Hz 带通：去除基线漂移和 T 波，突出 QRS 主峰
    b, a = signal.butter(3, [5.0 / (fs / 2), 15.0 / (fs / 2)], btype="band")
    filt = signal.filtfilt(b, a, sig)
    med = float(np.median(filt))
    mad = float(np.median(np.abs(filt - med)))
    if mad < 1e-9:
        return 0, 0.0, 0.0, 0.0
    # 稳健阈值：中位数 + 4 倍 MAD（MAD 等价于噪声标准差）
    thresh = med + 4.0 * mad
    peaks, _ = signal.find_peaks(filt, height=thresh, distance=int(fs * 0.3))
    if len(peaks) < 2:
        return len(peaks), 0.0, 0.0, 0.0
    rr = np.diff(peaks) / fs
    hr = 60.0 / float(np.median(rr))
    peak_vals = filt[peaks]
    # R 波幅度用 90 分位（避免个别过高峰拉偏均值）
    r_amp = float(np.percentile(peak_vals, 90) - med)
    # SNR = R 波峰值 / 噪声标准差（MAD 换算为 sigma）
    noise_sigma = 1.4826 * mad
    snr = float(np.median(peak_vals - med) / noise_sigma) if noise_sigma > 0 else 0.0
    return len(peaks), hr, r_amp, snr


def analyze(samples, timestamps):
    n = samples.shape[0]
    if n < 64:
        return None

    fs = (n - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else SAMPLE_RATE
    samples_uv = samples * 1e6  # V -> μV

    rows = []
    rail_channels = []
    for ch in range(CHANNEL_COUNT):
        sig = samples_uv[:, ch]
        max_abs = float(np.max(np.abs(sig)) / 1e6)  # 回到 V 判断贴轨
        if max_abs >= RAIL_V * RAIL_RATIO:
            rail_channels.append(ch + 1)

        # 原始 PSD（含工频）
        freqs, psd_raw = signal.welch(sig, fs=fs, nperseg=min(len(sig), 1024))
        total_raw = band_energy(psd_raw, freqs, 0.5, 100.0)
        line50 = band_energy(psd_raw, freqs, 49.0, 51.0)

        # 50Hz 陷波后再算 PSD，用于"透过工频看底层信号"
        # Q=30 对应约 1.7Hz 带宽，只挖掉工频，不影响 delta/theta/alpha
        if len(sig) > 32:
            b_notch, a_notch = signal.iirnotch(50.0, 30.0, fs=fs)
            sig_notched = signal.filtfilt(b_notch, a_notch, sig)
        else:
            sig_notched = sig
        freqs2, psd_notch = signal.welch(sig_notched, fs=fs, nperseg=min(len(sig_notched), 1024))

        delta = band_energy(psd_notch, freqs2, 0.5, 4.0)
        theta = band_energy(psd_notch, freqs2, 4.0, 8.0)
        alpha = band_energy(psd_notch, freqs2, 8.0, 13.0)
        beta = band_energy(psd_notch, freqs2, 13.0, 30.0)
        gamma = band_energy(psd_notch, freqs2, 30.0, 45.0)
        total_notch = delta + theta + alpha + beta + gamma

        # 心电检测（用陷波后信号，避免 50Hz 干扰峰值检测）
        ecg_peaks, ecg_hr, ecg_amp, ecg_snr = detect_ecg(sig_notched, fs)

        rows.append({
            "ch": ch + 1,
            "min": float(np.min(sig)),
            "max": float(np.max(sig)),
            "mean": float(np.mean(sig)),
            "std": float(np.std(sig)),
            "std_notch": float(np.std(sig_notched)),
            "p2p": float(np.max(sig) - np.min(sig)),
            "line_ratio": (line50 / total_raw) if total_raw > 0 else 0.0,
            "delta": delta, "theta": theta, "alpha": alpha,
            "beta": beta, "gamma": gamma,
            "total_notch": total_notch,
            "ecg_peaks": ecg_peaks,
            "ecg_hr": ecg_hr,
            "ecg_amp": ecg_amp,
            "ecg_snr": ecg_snr,
        })

    # 通道间相关性（跳过 std 为 0 的通道，避免除零警告）
    active = [i for i in range(CHANNEL_COUNT) if np.std(samples_uv[:, i]) > 1e-9]
    if len(active) >= 2:
        corr = np.corrcoef(samples_uv[:, active], rowvar=False)
        if corr.ndim == 2:
            mask = ~np.eye(corr.shape[0], dtype=bool)
            off_diag = corr[mask]
            mean_corr = float(np.nanmean(off_diag)) if off_diag.size else 0.0
        else:
            mean_corr = 0.0
    else:
        mean_corr = float("nan")

    # 总体判定
    verdicts = []
    std_list = [r["std"] for r in rows]
    line_list = [r["line_ratio"] for r in rows]

    if rail_channels:
        verdicts.append("通道 {} 贴轨（|V| 接近 {:.4f}V 满量程），输入饱和".format(
            rail_channels, RAIL_V))
    if min(std_list) < NOISE_STD_MIN_UV:
        verdicts.append("最小通道 std 仅 {:.2f}μV，几乎无信号（可能短路/未接入）".format(
            min(std_list)))
    if max(std_list) > NOISE_STD_MAX_UV:
        verdicts.append("最大通道 std 达 {:.1f}μV，噪声/干扰很大".format(max(std_list)))
    if max(line_list) > LINE_NOISE_WARN_RATIO:
        verdicts.append(
            "50Hz 工频能量占比最高 {:.0%}（人体/天线效应常见），"
            "请看'陷波后'频段能量判断底层信号".format(max(line_list))
        )
    if mean_corr > 0.9:
        verdicts.append("通道间平均相关 {:.2f}，疑似共模干扰主导（如工频、参考不良）".format(
            mean_corr))

    return {
        "fs": fs,
        "rows": rows,
        "mean_corr": mean_corr,
        "verdicts": verdicts,
    }


# -------------------- 主流程 --------------------
def main():
    print("=" * 62)
    print("ADS1299 连续采集模式验证（干电极/外部信号）")
    print("=" * 62)

    if FRAME_SIZE != 35:
        print("[FAIL] 帧长度配置错误")
        return 1

    ser = None
    try:
        print("打开串口 {} @ {} baud ...".format(SERIAL_PORT, BAUD_RATE))
        ser = serial.Serial(SERIAL_PORT, baudrate=BAUD_RATE, timeout=0.1)
        time.sleep(1.5)
        ser.reset_input_buffer()

        print("发送 '1'，切换到连续采集模式 ...")
        ser.write(b"1")
        ser.flush()
        time.sleep(POST_CMD_DELAY)
        ser.reset_input_buffer()

        print("等待首帧 ...")
        rx_buffer = bytearray()
        got_first = False
        deadline = time.monotonic() + FIRST_FRAME_TIMEOUT
        while time.monotonic() < deadline:
            waiting = ser.in_waiting
            chunk = ser.read(waiting if waiting > 0 else 1)
            if not chunk:
                continue
            rx_buffer.extend(chunk)
            frames, _, _ = parse_frames(rx_buffer)
            if frames:
                got_first = True
                break
        if not got_first:
            print("[FAIL] {}s 内未收到有效帧".format(FIRST_FRAME_TIMEOUT))
            return 1

        print("开始采集 {:.1f}s（请保持当前电极/接触状态不变）...".format(CAPTURE_SECONDS))
        samples, stats, timestamps = capture(ser, CAPTURE_SECONDS)

        if samples.shape[0] < 64:
            print("[FAIL] 有效样本过少：{} 帧".format(samples.shape[0]))
            return 1

        result = analyze(samples, timestamps)
        if result is None:
            print("[FAIL] 数据不足以分析")
            return 1

        print("")
        print("---------- 采集统计 ----------")
        print("有效帧   : {}".format(samples.shape[0]))
        print("包尾错误 : {}".format(stats["tail_errors"]))
        print("NaN/Inf  : {}".format(stats["nan_inf"]))
        print("估算采样率: {:.1f} Hz（目标 {}）".format(result["fs"], SAMPLE_RATE))

        print("")
        print("---------- 逐通道时域统计（单位 μV） ----------")
        print("{:<4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9}".format(
            "CH", "min", "max", "mean", "std", "std(陷波)", "50Hz占比"))
        for r in result["rows"]:
            print("{:<4} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f} {:>8.0%}".format(
                "CH{}".format(r["ch"]), r["min"], r["max"], r["mean"],
                r["std"], r["std_notch"], r["line_ratio"]))

        print("")
        print("---------- 频段能量（50Hz 陷波后，单位 μV²） ----------")
        print("{:<4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}".format(
            "CH", "δ(0.5-4)", "θ(4-8)", "α(8-13)", "β(13-30)", "γ(30-45)", "总(0.5-45)"))
        for r in result["rows"]:
            # 饱和通道（std==0）频段能量是浮点噪声，统一显示为 0
            if r["std"] == 0.0:
                print("{:<4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}".format(
                    "CH{}".format(r["ch"]), "0", "0", "0", "0", "0", "0"))
            else:
                print("{:<4} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>12.3e}".format(
                    "CH{}".format(r["ch"]), r["delta"], r["theta"],
                    r["alpha"], r["beta"], r["gamma"], r["total_notch"]))

        print("")
        print("---------- 心电检测（陷波后信号） ----------")
        ecg_hit = False
        for r in result["rows"]:
            if r["ecg_peaks"] >= 2 and 30 <= r["ecg_hr"] <= 200:
                quality = "可靠" if r["ecg_snr"] >= 5 else ("弱" if r["ecg_snr"] >= 2 else "可疑")
                print("CH{}: {} 个 R 波，心率 {:.0f} bpm，R 波幅度 {:.1f} μV，SNR {:.1f}（{}）".format(
                    r["ch"], r["ecg_peaks"], r["ecg_hr"], r["ecg_amp"], r["ecg_snr"], quality))
                if r["ecg_snr"] >= 2:
                    ecg_hit = True
            elif r["ecg_peaks"] > 0:
                print("CH{}: 检出 {} 个峰，但心率 {:.0f} bpm 不合理（可能误检）".format(
                    r["ch"], r["ecg_peaks"], r["ecg_hr"]))
        if not ecg_hit:
            print("  未检测到可信心电（SNR < 2 或 R 波不足）")

        print("")
        print("---------- 判读 ----------")
        if np.isfinite(result["mean_corr"]):
            print("通道间平均相关: {:.2f}".format(result["mean_corr"]))
        else:
            print("通道间平均相关: 不可计算（有效通道不足）")
        if result["verdicts"]:
            for v in result["verdicts"]:
                print("  [!] {}".format(v))
        else:
            print("  [OK] 未发现明显异常")

        print("")
        print("提示：")
        print("  - 'std' 含工频；'std(陷波)' 是 50Hz 陷波后的真实波动")
        print("  - 心电验证：左腕电极->CH1(P)，右腕湿纸巾->GND，双手放松不动")
        print("    成功标志：检测到 R 波且心率 50~100 bpm")
        print("  - 咬牙/眨眼：β/γ(陷波后) 应显著跳升（肌电是宽带高频）")
        print("  - 若 std 很大但 std(陷波) 很小，说明信号几乎全是工频")
        return 0

    except serial.SerialException as exc:
        print("[FAIL] 串口打开或通信失败：{}".format(exc))
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
        return 1
    finally:
        if ser is not None and ser.is_open:
            ser.close()
            print("串口已关闭。")


if __name__ == "__main__":
    sys.exit(main())
