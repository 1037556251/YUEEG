# -*- coding: utf-8 -*-
"""YuEEG 下位机串口联调工具。

帧协议、采集与分析统一由 ``core.py`` 提供，本文件只保留各模式的串口流程与报告，
避免"开串口 → 发命令 → 采集 → 打印"的骨架在多处复制。

用法：
    python tools/eeg_check.py selftest                    # ADS1299 内部自检信号
    python tools/eeg_check.py continuous                  # 连续采集 / 干电极现场判读
    python tools/eeg_check.py raw                         # 只打印原始通道值

常用参数：--port COM5 / --seconds 5
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import serial

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (  # noqa: E402  (需先完成 sys.path 注入)
    BAUD_RATE,
    CHANNEL_COUNT,
    CMD_CONTINUOUS,
    CMD_SELFTEST,
    CONTINUOUS_SECONDS,
    DEFAULT_PORT,
    FIRST_FRAME_TIMEOUT,
    POST_CMD_DELAY,
    SAMPLE_RATE,
    SELFTEST_SECONDS,
    SELF_TEST_P2P_MV,
    FrameDecoder,
    analyze_continuous,
    analyze_selftest,
    capture,
    decode_frame,
    open_stream,
    wait_for_first_frame,
)

# ==================== 自检模式 ====================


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
        decoder = FrameDecoder()
        while deadline is None or time.monotonic() < deadline:
            waiting = ser.in_waiting
            chunk = ser.read(min(waiting, 4096) if waiting else 1)
            for values in decode_frame(decoder, chunk):
                print("收到: " + ", ".join(
                    "CH{}={:+.6g}".format(i + 1, value)
                    for i, value in enumerate(values)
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

def build_parser():
    parser = argparse.ArgumentParser(description="YuEEG 下位机串口联调工具")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("raw", "打印原始通道值"),
        ("continuous", "连续采集与频段判读"),
        ("selftest", "ADS1299 内部自检信号判读"),
    ):
        subparser = commands.add_parser(name, help=help_text)
        subparser.add_argument("--port", default=DEFAULT_PORT)
        subparser.add_argument("--seconds", type=float, default=None,
                               help="采集时长（raw 默认持续运行）")
    return parser


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    if arguments.command == "raw":
        return mode_raw(arguments.port, arguments.seconds)
    if arguments.command == "continuous":
        return mode_continuous(
            arguments.port, arguments.seconds or CONTINUOUS_SECONDS
        )
    return mode_selftest(arguments.port, arguments.seconds or SELFTEST_SECONDS)

if __name__ == "__main__":
    sys.exit(main())
