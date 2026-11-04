# -*- coding: utf-8 -*-
"""YuEEG 下位机串口联调工具。

帧协议与采集统一由 ``src/eeg_protocol.py`` 提供，本文件只保留各模式自己的
分析与判定，避免"开串口 → 发命令 → 采集 → 打印"的骨架在多处复制。

用法：
    python tools/eeg_check.py --mode selftest             # ADS1299 内部自检信号
    python tools/eeg_check.py --mode continuous           # 连续采集 / 干电极现场判读
    python tools/eeg_check.py --mode raw                  # 只打印原始通道值
    python tools/eeg_check.py --mode live                 # 8 通道实时波形（转 eeg_waveform）

常用参数：--port COM5 / --seconds 5
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import serial
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eeg_protocol import (  # noqa: E402  (需先完成 sys.path 注入)
    BAUD_RATE,
    CHANNEL_COUNT,
    CMD_CONTINUOUS,
    CMD_SELFTEST,
    DEFAULT_PORT,
    SAMPLE_RATE,
    capture,
    open_stream,
    wait_for_first_frame,
)

FIRST_FRAME_TIMEOUT = 15.0
POST_CMD_DELAY = 0.4

# -------------------- 自检模式阈值 --------------------
# 自检信号理论值（内部参考 4.5V、增益 24、1x 幅度）
SELF_TEST_PEAK_MV = 1.875     # 单边幅度
SELF_TEST_P2P_MV = 2 * SELF_TEST_PEAK_MV
# 判定阈值（有意放宽，兼顾固件/时钟差异）
P2P_TOLERANCE = 0.30          # 峰峰值与理论值相对误差 <= 30%
STD_MIN_MV = 0.4              # 每通道 std 下限，低于此值视为"无信号"
CHANNEL_SPREAD_MAX_MV = 0.8   # 8 通道之间峰峰值的最大差异
FREQ_MIN, FREQ_MAX = 0.3, 5.0  # 方波频率合理范围
SELFTEST_SECONDS = 3.0

# -------------------- 连续采集模式阈值 --------------------
# 饱和判定：|V| 超过满量程 0.1875V 的 95% 视为贴轨
RAIL_V = 0.1875
RAIL_RATIO = 0.95
# 判读阈值
NOISE_STD_MIN_UV = 0.5        # 低于此值说明几乎没有信号（可能是短路/配置错）
NOISE_STD_MAX_UV = 200.0      # 高于此值说明噪声/干扰很大
LINE_NOISE_WARN_RATIO = 0.30  # 50Hz 能量占总能量比例超过此值则告警
CONTINUOUS_SECONDS = 5.0


# ==================== 自检模式 ====================

def estimate_square_freq(sig, fs):
    """用均值穿越估算方波频率。"""
    if len(sig) < 4:
        return 0.0
    center = 0.5 * (np.max(sig) + np.min(sig))
    above = sig > center
    edges = int(np.sum(above[1:] != above[:-1]))
    total_time = len(sig) / fs
    return edges / 2.0 / total_time if total_time > 0 else 0.0


def analyze_selftest(samples, timestamps):
    """对采样矩阵做逐通道统计与总体判定（单位 mV）。"""
    n = samples.shape[0]
    if n < 8:
        return None

    fs = (n - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else SAMPLE_RATE

    rows = []
    for ch in range(CHANNEL_COUNT):
        sig = samples[:, ch]
        p2p = float(np.max(sig) - np.min(sig))
        rows.append({
            "ch": ch + 1,
            "min": float(np.min(sig)),
            "max": float(np.max(sig)),
            "mean": float(np.mean(sig)),
            "std": float(np.std(sig)),
            "p2p": p2p,
            "freq": estimate_square_freq(sig, fs),
        })

    p2p_list = [r["p2p"] for r in rows]
    std_list = [r["std"] for r in rows]
    mean_p2p = float(np.mean(p2p_list))
    spread = max(p2p_list) - min(p2p_list)

    verdicts = []
    if mean_p2p < SELF_TEST_P2P_MV * (1 - P2P_TOLERANCE):
        verdicts.append("峰峰值 {:.3f}mV 明显低于理论 {:.3f}mV（可能仍在连续采集/输入饱和）".format(
            mean_p2p, SELF_TEST_P2P_MV))
    elif mean_p2p > SELF_TEST_P2P_MV * (1 + P2P_TOLERANCE):
        verdicts.append("峰峰值 {:.3f}mV 明显高于理论 {:.3f}mV".format(mean_p2p, SELF_TEST_P2P_MV))

    if min(std_list) < STD_MIN_MV:
        verdicts.append("有通道 std < {:.2f}mV，疑似无信号".format(STD_MIN_MV))

    if spread > CHANNEL_SPREAD_MAX_MV:
        verdicts.append("8 通道峰峰值差异 {:.3f}mV 过大".format(spread))

    for r in rows:
        if not (FREQ_MIN <= r["freq"] <= FREQ_MAX):
            verdicts.append("CH{} 频率 {:.2f}Hz 超出 {:.1f}~{:.1f}Hz".format(
                r["ch"], r["freq"], FREQ_MIN, FREQ_MAX))
            break

    return {
        "fs": fs,
        "rows": rows,
        "mean_p2p": mean_p2p,
        "spread": spread,
        "verdicts": verdicts,
        "passed": len(verdicts) == 0,
    }


def mode_selftest(port, seconds):
    """ADS1299 内部测试信号（自检模式）验证。"""
    print("=" * 60)
    print("ADS1299 内部测试信号（自检模式）验证")
    print("=" * 60)

    ser = None
    try:
        print("打开串口 {}，{} baud ...".format(port, BAUD_RATE))
        ser = open_stream(
            port, settle=1.5, command=CMD_SELFTEST, post_cmd_delay=POST_CMD_DELAY,
        )
        print("发送 '3'，切换到自检模式 ...")

        print("等待首个有效数据帧 ...")
        if not wait_for_first_frame(ser, FIRST_FRAME_TIMEOUT):
            print("[FAIL] {:.0f}s 内未收到有效帧。".format(FIRST_FRAME_TIMEOUT))
            print("  可能原因：串口号错误 / 设备未连接 / 固件未烧录 v2.ino（二进制协议）")
            return 1

        print("首帧已到达，开始采集 {:.1f}s ...".format(seconds))
        samples, stats, timestamps = capture(ser, seconds, scale=1000.0)

        if samples.shape[0] < 8:
            print("[FAIL] 有效样本过少：{} 帧".format(samples.shape[0]))
            return 1

        result = analyze_selftest(samples, timestamps)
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

        print("---------- 逐通道统计（单位 mV） ----------")
        print("{:<4} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8}".format(
            "CH", "min", "max", "mean", "std", "p2p", "freq"))
        for r in result["rows"]:
            print("{:<4} {:>9.4f} {:>9.4f} {:>9.4f} {:>9.4f} {:>9.4f} {:>7.2f}Hz".format(
                "CH{}".format(r["ch"]), r["min"], r["max"], r["mean"],
                r["std"], r["p2p"], r["freq"]))

        print("")
        print("---------- 判定 ----------")
        print("理论峰峰值: {:.3f} mV".format(SELF_TEST_P2P_MV))
        print("实测均值  : {:.3f} mV".format(result["mean_p2p"]))
        print("通道差异  : {:.3f} mV".format(result["spread"]))

        if result["passed"]:
            print("[PASS] 自检信号符合预期，芯片->固件->串口->上位机链路正常。")
            return 0

        print("[FAIL] 未通过：")
        for v in result["verdicts"]:
            print("  - {}".format(v))
        print("")
        print("排查建议：")
        print("  1) 若峰峰值接近 0 且数值贴在 ±0.1875V，说明仍在连续采集模式。")
        print("     ESP32 打开串口时可能被 DTR/RTS 复位，setup() 会覆盖自检配置。")
        print("     可先拔插一次 USB，在设备启动完成后立即重跑本脚本。")
        print("  2) 若通道差异过大，检查 ADS1299 焊接、VREFP 电容、SPI 连接。")
        print("  3) 确认固件为 v2.ino / test.ino（二进制协议），而非被注释的旧版。")
        return 1

    except serial.SerialException as exc:
        print("[FAIL] 串口打开或通信失败：{}".format(exc))
        print("  请确认串口号正确，且未被其它程序（波形查看/串口监视器）占用。")
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
        return 1
    finally:
        if ser is not None and ser.is_open:
            ser.close()
            print("串口已关闭。")


# ==================== 连续采集模式 ====================

def band_energy(psd, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def analyze_continuous(samples, timestamps):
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
        freqs2, psd_notch = signal.welch(
            sig_notched, fs=fs, nperseg=min(len(sig_notched), 1024)
        )

        delta = band_energy(psd_notch, freqs2, 0.5, 4.0)
        theta = band_energy(psd_notch, freqs2, 4.0, 8.0)
        alpha = band_energy(psd_notch, freqs2, 8.0, 13.0)
        beta = band_energy(psd_notch, freqs2, 13.0, 30.0)
        gamma = band_energy(psd_notch, freqs2, 30.0, 45.0)
        total_notch = delta + theta + alpha + beta + gamma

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


def mode_continuous(port, seconds):
    """ADS1299 连续采集模式验证（干电极/外部信号）。"""
    print("=" * 62)
    print("ADS1299 连续采集模式验证（干电极/外部信号）")
    print("=" * 62)

    ser = None
    try:
        print("打开串口 {} @ {} baud ...".format(port, BAUD_RATE))
        ser = open_stream(
            port, settle=1.5, command=CMD_CONTINUOUS, post_cmd_delay=POST_CMD_DELAY,
        )
        print("发送 '1'，切换到连续采集模式 ...")

        print("等待首帧 ...")
        if not wait_for_first_frame(ser, FIRST_FRAME_TIMEOUT):
            print("[FAIL] {}s 内未收到有效帧".format(FIRST_FRAME_TIMEOUT))
            return 1

        print("开始采集 {:.1f}s（请保持当前电极/接触状态不变）...".format(seconds))
        samples, stats, timestamps = capture(ser, seconds)

        if samples.shape[0] < 64:
            print("[FAIL] 有效样本过少：{} 帧".format(samples.shape[0]))
            return 1

        result = analyze_continuous(samples, timestamps)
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


# ==================== 原始帧模式 ====================

def mode_raw(port, seconds=None):
    """只打印原始通道值，用于确认帧格式和接线（原 test.py）。"""
    print("打开串口 {}，等待数据（Ctrl+C 退出）...".format(port))
    ser = None
    try:
        ser = open_stream(port, timeout=1.0, settle=0.5)
        deadline = None if not seconds else time.monotonic() + seconds
        while deadline is None or time.monotonic() < deadline:
            if ser.in_waiting < 3:
                time.sleep(0.01)
                continue
            header = ser.read(2)
            if header != b"\xAA\x55":
                # 丢弃一个字节后重新找包头。
                ser.read(1)
                continue
            payload = ser.read(33)
            if len(payload) == 33 and payload[-1] == 0x5A:
                values = np.frombuffer(payload[:-1], dtype="<f4")
                if values.size == CHANNEL_COUNT:
                    print("收到: " + ", ".join(
                        "CH{}={:+.6g}".format(i + 1, v) for i, v in enumerate(values)
                    ))
    except serial.SerialException as exc:
        print("[FAIL] 串口打开或通信失败：{}".format(exc))
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
        return 0
    finally:
        if ser is not None and ser.is_open:
            ser.close()
    return 0


# ==================== 入口 ====================

def mode_live(port):
    """转交实时波形查看器（tools/eeg_waveform.py）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eeg_waveform

    eeg_waveform.main(port)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="YuEEG 下位机串口联调工具（自检/连续采集/原始帧/实时波形）",
    )
    parser.add_argument(
        "--mode",
        choices=("selftest", "continuous", "raw", "live"),
        default="continuous",
        help="selftest=内部自检信号；continuous=连续采集判读；"
             "raw=打印原始通道值；live=实时波形",
    )
    parser.add_argument(
        "--port", default=DEFAULT_PORT, help="串口号，默认 {}".format(DEFAULT_PORT)
    )
    parser.add_argument(
        "--seconds", type=float, default=None,
        help="采集时长；默认 selftest {:.0f}s / continuous {:.0f}s".format(
            SELFTEST_SECONDS, CONTINUOUS_SECONDS),
    )
    return parser


def main(argv=None):
    arguments = build_parser().parse_args(argv)

    if arguments.mode == "selftest":
        seconds = arguments.seconds or SELFTEST_SECONDS
        return mode_selftest(arguments.port, seconds)
    if arguments.mode == "continuous":
        seconds = arguments.seconds or CONTINUOUS_SECONDS
        return mode_continuous(arguments.port, seconds)
    if arguments.mode == "raw":
        return mode_raw(arguments.port, arguments.seconds)
    return mode_live(arguments.port)


if __name__ == "__main__":
    sys.exit(main())
