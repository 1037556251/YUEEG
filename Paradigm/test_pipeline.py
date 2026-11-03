# -*- coding: utf-8 -*-
"""
ESP32 + ADS1299 串口链路与信号处理自检脚本

测试程序：D:\conda\envs\YuEEG\python.exe E:\bci\YuEEG\Paradigm\test_pipeline.py

协议：AA 55 + 8 个 little-endian float32 + 5A，共 35 字节
串口：921600 baud
目标采样率：500 SPS

注意：
1. 当前协议没有帧序号，因此丢包率是按理论采样数估算，不能精确定位丢失了哪一帧。
2. 本脚本会向设备发送 b"1" 启动连续采集模式。
3. 第 4 项测试使用后台接收线程和有限长度队列，模拟 FBCCA 期间 UI/算法线程阻塞。
"""

import math
import queue
import struct
import threading
import time
import numpy as np
import serial
from scipy import signal


# -------------------- 可配置参数 --------------------

SERIAL_PORT = "COM7"
BAUD_RATE = 921600

HEADER = b"\xAA\x55"
TAIL = 0x5A
CHANNEL_COUNT = 8
FRAME_SIZE = 2 + CHANNEL_COUNT * 4 + 1

TARGET_SAMPLE_RATE = 500
CAPTURE_SECONDS = 5.0
FIRST_FRAME_TIMEOUT_SECONDS = 15.0

# 应用层缓存容量。5000 帧约等于 10 秒数据。
FRAME_QUEUE_CAPACITY = 5000

# 采样率允许误差范围，默认 ±5%。
SAMPLE_RATE_TOLERANCE = 25.0


# -------------------- 帧解析 --------------------

class FrameParser:
    """解析串口字节流，自动查找帧头并进行包尾、浮点有限值检查。"""

    def __init__(self, frame_queue):
        self.frame_queue = frame_queue
        self.buffer = bytearray()
        self.lock = threading.Lock()

        self.rx_bytes_total = 0
        self.valid_frames = 0
        self.tail_error_frames = 0
        self.nan_inf_frames = 0
        self.sync_lost_bytes = 0
        self.queue_dropped_frames = 0

        self.latest_frame = None
        self.first_valid_event = threading.Event()

    def feed(self, chunk):
        if not chunk:
            return

        with self.lock:
            self.rx_bytes_total += len(chunk)
            self.buffer.extend(chunk)

            while True:
                header_index = self.buffer.find(HEADER)

                if header_index < 0:
                    # 保留可能是被拆开的包头首字节 AA。
                    if self.buffer.endswith(HEADER[:1]):
                        discard_count = len(self.buffer) - 1
                        self.sync_lost_bytes += discard_count
                        if discard_count:
                            del self.buffer[:discard_count]
                    else:
                        self.sync_lost_bytes += len(self.buffer)
                        self.buffer.clear()
                    return

                if header_index > 0:
                    self.sync_lost_bytes += header_index
                    del self.buffer[:header_index]

                if len(self.buffer) < FRAME_SIZE:
                    return

                frame = self.buffer[:FRAME_SIZE]

                if frame[-1] != TAIL:
                    # 没有校验和，只能检查包尾；错位时逐字节滑动重同步。
                    self.tail_error_frames += 1
                    del self.buffer[0]
                    continue

                payload = frame[len(HEADER):-1]
                values = struct.unpack("<8f", payload)
                del self.buffer[:FRAME_SIZE]

                if not np.isfinite(values).all():
                    self.nan_inf_frames += 1
                    continue

                values = tuple(float(value) for value in values)
                self.valid_frames += 1
                self.latest_frame = values
                self.first_valid_event.set()

                try:
                    self.frame_queue.put_nowait(values)
                except queue.Full:
                    # 这是本脚本应用层队列溢出计数，不等同于 UART 硬件溢出。
                    self.queue_dropped_frames += 1

    def snapshot(self):
        """返回线程安全的累计计数快照。"""
        with self.lock:
            return {
                "rx_bytes_total": self.rx_bytes_total,
                "valid_frames": self.valid_frames,
                "tail_error_frames": self.tail_error_frames,
                "nan_inf_frames": self.nan_inf_frames,
                "sync_lost_bytes": self.sync_lost_bytes,
                "queue_dropped_frames": self.queue_dropped_frames,
                "latest_frame": self.latest_frame,
            }


class SerialReceiver(threading.Thread):
    """后台串口接收线程：读字节、解析帧、放入有限长度队列。"""

    def __init__(self, serial_port, parser):
        super().__init__(name="SerialReceiver", daemon=True)
        self.serial_port = serial_port
        self.parser = parser
        self.stop_event = threading.Event()
        self.error = None

    def run(self):
        try:
            while not self.stop_event.is_set():
                waiting = self.serial_port.in_waiting
                read_size = min(waiting, 4096) if waiting > 0 else 1
                chunk = self.serial_port.read(read_size)
                if chunk:
                    self.parser.feed(chunk)
        except Exception as exc:
            self.error = exc
            self.stop_event.set()

    def stop(self):
        self.stop_event.set()


# -------------------- 测试模块 --------------------

def print_channel_values(values):
    if values is None:
        print("  当前尚无有效帧。")
        return

    formatted = ", ".join(
        "CH{}={:+.6g}".format(index + 1, value)
        for index, value in enumerate(values)
    )
    print("  最新通道值: " + formatted)


def run_serial_rate_test(parser, receiver):
    """采集指定时长，计算帧率、吞吐率和估算丢包率。"""
    print("\n[测试 1/4] 通信速率、帧校验与解析观察")

    if not parser.first_valid_event.wait(FIRST_FRAME_TIMEOUT_SECONDS):
        raise RuntimeError(
            "等待有效帧超时。请检查串口号、设备供电、波特率和设备启动状态。"
        )

    start_stats = parser.snapshot()
    start_time = time.monotonic()
    last_report = start_time

    while True:
        now = time.monotonic()
        elapsed = now - start_time
        if elapsed >= CAPTURE_SECONDS:
            break

        time.sleep(min(0.1, CAPTURE_SECONDS - elapsed))
        now = time.monotonic()

        if now - last_report >= 1.0:
            stats = parser.snapshot()
            print("  已采集 {:.1f}/{:.1f} 秒".format(
                now - start_time, CAPTURE_SECONDS
            ))
            print_channel_values(stats["latest_frame"])
            last_report = now

    end_time = time.monotonic()
    end_stats = parser.snapshot()
    measured_seconds = end_time - start_time

    received_frames = end_stats["valid_frames"] - start_stats["valid_frames"]
    received_bytes = end_stats["rx_bytes_total"] - start_stats["rx_bytes_total"]
    tail_errors = (
        end_stats["tail_error_frames"] - start_stats["tail_error_frames"]
    )
    nan_inf_errors = (
        end_stats["nan_inf_frames"] - start_stats["nan_inf_frames"]
    )
    sync_lost_bytes = (
        end_stats["sync_lost_bytes"] - start_stats["sync_lost_bytes"]
    )

    actual_sample_rate = received_frames / measured_seconds
    actual_byte_rate = received_bytes / measured_seconds

    expected_frames = TARGET_SAMPLE_RATE * measured_seconds
    estimated_lost_frames = max(0.0, expected_frames - received_frames)
    estimated_loss_rate = (
        estimated_lost_frames / expected_frames if expected_frames else 0.0
    )

    rate_ok = abs(actual_sample_rate - TARGET_SAMPLE_RATE) <= SAMPLE_RATE_TOLERANCE
    framing_ok = tail_errors == 0 and nan_inf_errors == 0

    print("\n  采集时长: {:.3f} 秒".format(measured_seconds))
    print("  接收字节: {}，实际字节率: {:.1f} B/s".format(
        received_bytes, actual_byte_rate
    ))
    print("  有效数据包: {}，实际采样率: {:.1f} Hz（目标 {} Hz）".format(
        received_frames, actual_sample_rate, TARGET_SAMPLE_RATE
    ))
    print("  估算丢包: {:.1f} 帧，估算丢包率: {:.3f}%".format(
        estimated_lost_frames, estimated_loss_rate * 100.0
    ))
    print("  包尾错误: {}，NaN/Inf 帧: {}，重同步丢弃字节: {}".format(
        tail_errors, nan_inf_errors, sync_lost_bytes
    ))
    print("  速率检查: {}".format("PASS" if rate_ok else "WARN"))
    print("  帧格式检查: {}".format("PASS" if framing_ok else "WARN"))

    return {
        "sample_rate": actual_sample_rate,
        "estimated_loss_rate": estimated_loss_rate,
        "tail_errors": tail_errors,
        "nan_inf_errors": nan_inf_errors,
        "sync_lost_bytes": sync_lost_bytes,
    }


def run_notch_filter_test():
    """用含 50 Hz 干扰的模拟信号，计算陷波前后的 50 Hz 带内能量。"""
    print("\n[测试 3/4] 50 Hz 陷波器 DSP 测试")

    fs = TARGET_SAMPLE_RATE
    duration = 10.0
    t = np.arange(int(fs * duration), dtype=np.float64) / fs
    rng = np.random.default_rng(2026)

    # 10 Hz 模拟脑电 + 50 Hz 工频干扰 + 少量白噪声。
    clean_signal = 20e-6 * np.sin(2.0 * np.pi * 10.0 * t)
    interference = 8e-6 * np.sin(2.0 * np.pi * 50.0 * t)
    noise = 0.5e-6 * rng.standard_normal(t.size)
    raw_signal = clean_signal + interference + noise

    b, a = signal.iirnotch(w0=50.0, Q=30.0, fs=fs)
    filtered_signal = signal.filtfilt(b, a, raw_signal)

    frequencies, raw_psd = signal.welch(
        raw_signal, fs=fs, nperseg=len(raw_signal)
    )
    _, filtered_psd = signal.welch(
        filtered_signal, fs=fs, nperseg=len(filtered_signal)
    )

    band = (frequencies >= 49.0) & (frequencies <= 51.0)
    raw_band_power = np.trapz(raw_psd[band], frequencies[band])
    filtered_band_power = np.trapz(
        filtered_psd[band], frequencies[band]
    )

    if raw_band_power <= 0 or filtered_band_power <= 0:
        attenuation_db = float("inf")
    else:
        attenuation_db = 10.0 * math.log10(
            raw_band_power / filtered_band_power
        )

    attenuation_percent = (
        100.0 * (1.0 - filtered_band_power / raw_band_power)
    )

    passed = attenuation_db >= 20.0
    print("  滤波前 49–51 Hz 能量: {:.6e}".format(raw_band_power))
    print("  滤波后 49–51 Hz 能量: {:.6e}".format(filtered_band_power))
    print("  能量衰减: {:.2f} dB（降低 {:.2f}%）".format(
        attenuation_db, attenuation_percent
    ))
    print("  陷波检查: {}".format("PASS" if passed else "WARN"))

    return passed


def run_blocking_stress_test(parser, receiver, frame_queue):
    """
    模拟算法每次耗时 50 ms，同时让后台串口线程持续接收。

    有效数据帧会进入有限长度队列；算法模拟结束后主线程取走队列数据。
    如果队列满导致帧被丢弃，会单独计数。
    """
    print("\n[测试 4/4] 算法阻塞与后台接收压力测试")

    # 清理前一阶段累积在应用队列中的帧，单独统计本轮压力测试。
    while True:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            break

    before = parser.snapshot()
    stress_duration = 2.0
    simulated_compute_seconds = 0.05
    max_queue_depth = 0
    consumed_frames = 0
    start_time = time.monotonic()

    while time.monotonic() - start_time < stress_duration:
        # 模拟一次耗时 FBCCA 计算；接收线程仍独立读取串口。
        time.sleep(simulated_compute_seconds)

        max_queue_depth = max(max_queue_depth, frame_queue.qsize())

        while True:
            try:
                frame_queue.get_nowait()
                consumed_frames += 1
            except queue.Empty:
                break

    # 结束前清空剩余队列。
    while True:
        try:
            frame_queue.get_nowait()
            consumed_frames += 1
        except queue.Empty:
            break

    elapsed = time.monotonic() - start_time
    after = parser.snapshot()
    received_frames = after["valid_frames"] - before["valid_frames"]
    queue_drops = (
        after["queue_dropped_frames"] - before["queue_dropped_frames"]
    )
    sample_rate = received_frames / elapsed if elapsed > 0 else 0.0

    passed = (
        receiver.error is None
        and queue_drops == 0
        and sample_rate >= TARGET_SAMPLE_RATE - SAMPLE_RATE_TOLERANCE
    )

    print("  压测时长: {:.3f} 秒，模拟算法耗时: {:.0f} ms/次".format(
        elapsed, simulated_compute_seconds * 1000.0
    ))
    print("  后台接收有效帧: {}，接收速率: {:.1f} Hz".format(
        received_frames, sample_rate
    ))
    print("  主线程处理帧: {}，队列峰值: {}/{}".format(
        consumed_frames, max_queue_depth, FRAME_QUEUE_CAPACITY
    ))
    print("  应用队列丢帧: {}".format(queue_drops))
    if receiver.error is not None:
        print("  接收线程错误: {}".format(receiver.error))
    print("  压力测试: {}".format("PASS" if passed else "WARN"))

    return passed


# -------------------- 主程序 --------------------

def main():
    if FRAME_SIZE != 35:
        raise RuntimeError("帧长度配置错误：当前为 {} 字节".format(FRAME_SIZE))

    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_CAPACITY)
    parser = FrameParser(frame_queue)
    receiver = None
    ser = None

    try:
        print("打开串口 {}，波特率 {}...".format(SERIAL_PORT, BAUD_RATE))
        ser = serial.Serial(
            port=SERIAL_PORT,
            baudrate=BAUD_RATE,
            timeout=0.05,
            write_timeout=0.5,
        )

        # 给 USB 串口设备留出重启时间，清理启动文本后发送连续采集命令。
        time.sleep(0.2)
        ser.reset_input_buffer()
        ser.write(b"1")
        ser.flush()

        receiver = SerialReceiver(ser, parser)
        receiver.start()

        print("等待首个有效数据帧...")
        rate_results = run_serial_rate_test(parser, receiver)

        run_notch_filter_test()
        run_blocking_stress_test(parser, receiver, frame_queue)

        print("\n========== 测试总结 ==========")
        if receiver.error is not None:
            print("[FAIL] 串口接收线程异常：{}".format(receiver.error))
        else:
            print("[INFO] 串口接收线程运行正常。")

        print(
            "[INFO] 速率 {:.1f} Hz；估算丢包率 {:.3f}%；"
            "包尾错误 {}；NaN/Inf {}".format(
                rate_results["sample_rate"],
                rate_results["estimated_loss_rate"] * 100.0,
                rate_results["tail_errors"],
                rate_results["nan_inf_errors"],
            )
        )

    except serial.SerialException as exc:
        print("[FAIL] 串口打开或通信失败：{}".format(exc))
        print("请确认串口号正确，且没有被上位机或串口监视器占用。")
    except Exception as exc:
        print("[FAIL] 测试执行失败：{}".format(exc))
        raise
    finally:
        if receiver is not None:
            receiver.stop()
            receiver.join(timeout=2.0)

        if ser is not None and ser.is_open:
            ser.close()
            print("串口已关闭。")


if __name__ == "__main__":
    main()