# -*- coding: utf-8 -*-
"""
ADS1299 内部测试信号（自检模式）验证脚本

目的：
  在不接电极、无法固定电极的条件下，验证 ADS1299 芯片 -> 固件 -> 串口 -> 上位机
  全链路是否正确。脚本通过串口发送 '3' 让固件进入自检模式（CONFIG2=0xD1，
  CHnSET=0x65），芯片内部产生 ±1.875mV / 约 1~2Hz 的方波，8 个通道共用同一信号。

协议：AA 55 + 8 个 little-endian float32 + 5A，共 35 字节，921600 baud，500 SPS

运行：
  D:\\conda\\envs\\YuEEG\\python.exe E:\\bci\\YuEEG\\Paradigm\\check_selftest.py
"""

import struct
import sys
import time

import numpy as np
import serial


# -------------------- 可配置参数 --------------------
SERIAL_PORT = "COM7"          # 改成你的实际串口
BAUD_RATE = 921600
SAMPLE_RATE = 500
CHANNEL_COUNT = 8
HEADER = b"\xAA\x55"
TAIL = 0x5A
FRAME_SIZE = 2 + CHANNEL_COUNT * 4 + 1

CAPTURE_SECONDS = 3.0
FIRST_FRAME_TIMEOUT_SECONDS = 15.0
POST_CMD_DELAY = 0.4          # 发 '3' 后等待固件切模式

# 自检信号理论值（内部参考 4.5V、增益 24、1x 幅度）
SELF_TEST_PEAK_MV = 1.875     # 单边幅度
SELF_TEST_P2P_MV = 2 * SELF_TEST_PEAK_MV

# 判定阈值（有意放宽，兼顾固件/时钟差异）
P2P_TOLERANCE = 0.30          # 峰峰值与理论值相对误差 <= 30%
STD_MIN_MV = 0.4              # 每通道 std 下限，低于此值视为"无信号"
CHANNEL_SPREAD_MAX_MV = 0.8   # 8 通道之间峰峰值的最大差异
FREQ_MIN, FREQ_MAX = 0.3, 5.0 # 方波频率合理范围


# -------------------- 帧解析 --------------------
def parse_frames(rx_buffer):
    """从字节缓冲中提取完整帧。返回 (frames, tail_errors, nan_inf)。"""
    frames = []
    tail_errors = 0
    nan_inf = 0
    while True:
        header_index = rx_buffer.find(HEADER)
        if header_index < 0:
            # 保留末尾可能被拆开的 AA 包头首字节
            if rx_buffer.endswith(HEADER[:1]):
                rx_buffer[:] = rx_buffer[-1:]
            else:
                rx_buffer.clear()
            break

        if header_index:
            del rx_buffer[:header_index]

        if len(rx_buffer) < FRAME_SIZE:
            break

        frame = rx_buffer[:FRAME_SIZE]
        if frame[-1] != TAIL:
            # 错位或损坏，逐字节滑动重新找包头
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
    """采集指定时长，返回 (samples, stats)。samples 形状 (n, 8)，单位 mV。"""
    samples = []
    timestamps = []
    tail_errors = 0
    nan_inf = 0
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
        for values in frames:
            samples.append(values)
            timestamps.append(now)

    stats = {
        "tail_errors": tail_errors,
        "nan_inf": nan_inf,
        "duration": duration,
    }
    if samples:
        samples = np.asarray(samples, dtype=np.float64) * 1000.0  # V -> mV
    else:
        samples = np.zeros((0, CHANNEL_COUNT))

    return samples, stats, timestamps


# -------------------- 统计 --------------------
def estimate_square_freq(sig, fs):
    """用均值穿越估算方波频率。"""
    if len(sig) < 4:
        return 0.0
    center = 0.5 * (np.max(sig) + np.min(sig))
    above = sig > center
    edges = int(np.sum(above[1:] != above[:-1]))
    total_time = len(sig) / fs
    return edges / 2.0 / total_time if total_time > 0 else 0.0


def analyze(samples, timestamps):
    """对采样矩阵做逐通道统计与总体判定。"""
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


# -------------------- 主流程 --------------------
def main():
    print("=" * 60)
    print("ADS1299 内部测试信号（自检模式）验证")
    print("=" * 60)

    if FRAME_SIZE != 35:
        print("[FAIL] 帧长度配置错误：{}".format(FRAME_SIZE))
        return 1

    ser = None
    try:
        print("打开串口 {}，{} baud ...".format(SERIAL_PORT, BAUD_RATE))
        ser = serial.Serial(SERIAL_PORT, baudrate=BAUD_RATE, timeout=0.1)

        # 打开串口可能触发 ESP32 复位，等待固件启动文本输出完毕
        time.sleep(1.5)
        ser.reset_input_buffer()

        print("发送 '3'，切换到自检模式 ...")
        ser.write(b"3")
        ser.flush()
        time.sleep(POST_CMD_DELAY)

        # 清掉切换瞬间可能残留的文本
        ser.reset_input_buffer()

        print("等待首个有效数据帧 ...")
        rx_buffer = bytearray()
        first_deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_SECONDS
        got_first = False
        while time.monotonic() < first_deadline:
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
            print("[FAIL] {:.0f}s 内未收到有效帧。".format(FIRST_FRAME_TIMEOUT_SECONDS))
            print("  可能原因：串口号错误 / 设备未连接 / 固件未烧录 v2.ino（二进制协议）")
            return 1

        print("首帧已到达，开始采集 {:.1f}s ...".format(CAPTURE_SECONDS))
        samples, stats, timestamps = capture(ser, CAPTURE_SECONDS)

        if samples.shape[0] < 8:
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
        else:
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
        print("  请确认串口号正确，且未被其它程序（test_waveform/FIFO_plot）占用。")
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
