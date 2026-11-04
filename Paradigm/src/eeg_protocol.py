# -*- coding: utf-8 -*-
"""YuEEG 下位机串口协议的唯一定义。

帧格式：``AA 55`` + 8 个 little-endian float32（单位 V）+ ``5A``，共 35 字节。

主程序（``ssvep_paradigm.SerialThread``）与联调工具（``tools/eeg_check.py``、
``tools/eeg_waveform.py``）都通过本模块读取串口。此前同一套解析逻辑在上位机、
自检、连续采集、链路压测、波形查看里各写了一遍，改一处漏一处就会出现
"某个脚本能收到数据、另一个收不到"的现象，因此统一到这里维护。
"""

import struct
import threading
import time

import numpy as np

# -------------------- 协议常量 --------------------
DEFAULT_PORT = "COM7"
BAUD_RATE = 921600
SAMPLE_RATE = 500
CHANNEL_COUNT = 8

HEADER = b"\xAA\x55"
TAIL = 0x5A
FRAME_SIZE = len(HEADER) + CHANNEL_COUNT * 4 + 1
PAYLOAD_FORMAT = "<{}f".format(CHANNEL_COUNT)

# 下位机模式命令（单字节）
CMD_CONTINUOUS = b"1"
CMD_IMPEDANCE = b"2"
CMD_SELFTEST = b"3"


class FrameDecoder:
    """增量帧解码器，可安全地处理被 ``read()`` 拆开的帧。

    ``feed()`` 返回本次新解出的帧（8 元组，单位 V）。累计计数通过属性读取：
    ``tail_errors`` / ``nan_inf_frames`` / ``sync_lost_bytes``。
    """

    def __init__(self):
        self.buffer = bytearray()
        self.tail_errors = 0
        self.nan_inf_frames = 0
        self.sync_lost_bytes = 0

    def reset(self):
        self.buffer.clear()
        self.tail_errors = 0
        self.nan_inf_frames = 0
        self.sync_lost_bytes = 0

    def feed(self, chunk):
        frames = []
        if chunk:
            self.buffer.extend(chunk)

        while True:
            header_index = self.buffer.find(HEADER)

            if header_index < 0:
                # 保留末尾可能是被拆开的包头首字节 AA。
                if self.buffer.endswith(HEADER[:1]):
                    discard = len(self.buffer) - 1
                    if discard:
                        self.sync_lost_bytes += discard
                        del self.buffer[:discard]
                else:
                    self.sync_lost_bytes += len(self.buffer)
                    self.buffer.clear()
                return frames

            if header_index:
                self.sync_lost_bytes += header_index
                del self.buffer[:header_index]

            if len(self.buffer) < FRAME_SIZE:
                return frames

            # 没有校验和，只能检查包尾；错位时逐字节滑动重同步。
            if self.buffer[FRAME_SIZE - 1] != TAIL:
                self.tail_errors += 1
                del self.buffer[0]
                continue

            values = struct.unpack_from(PAYLOAD_FORMAT, self.buffer, len(HEADER))
            del self.buffer[:FRAME_SIZE]

            if not np.isfinite(values).all():
                self.nan_inf_frames += 1
                continue

            frames.append(values)


def parse_frames(rx_buffer):
    """解析 ``bytearray`` 中的完整帧，未消费的残字节回填到 ``rx_buffer``。

    保留这个批量接口是为了让"喂一段字节→拿一批帧"的写法保持简单，
    返回 ``(frames, tail_errors, nan_inf)``。
    """
    decoder = FrameDecoder()
    frames = decoder.feed(bytes(rx_buffer))
    del rx_buffer[:]
    rx_buffer.extend(decoder.buffer)
    return frames, decoder.tail_errors, decoder.nan_inf_frames


def open_stream(port=DEFAULT_PORT, baudrate=BAUD_RATE, timeout=0.1,
                command=None, settle=1.5, post_cmd_delay=0.4,
                drain_after_command=True):
    """打开串口；可先等待设备启动、再发送一条模式命令并清理启动文本。"""
    import serial

    ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)
    if settle:
        # 打开串口可能触发 ESP32 复位，等固件启动文本输出完毕。
        time.sleep(settle)
        ser.reset_input_buffer()

    if command is not None:
        send_command(ser, command)
        if post_cmd_delay:
            time.sleep(post_cmd_delay)
        if drain_after_command:
            # 清掉切换瞬间可能残留的启动文本。
            ser.reset_input_buffer()
    return ser


def send_command(ser, command):
    """向下位机发送单字节模式命令。"""
    ser.write(command)
    ser.flush()


def wait_for_first_frame(ser, timeout):
    """在 ``timeout`` 秒内等待首个有效帧，返回是否收到。"""
    decoder = FrameDecoder()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        waiting = ser.in_waiting
        chunk = ser.read(waiting if waiting > 0 else 1)
        if not chunk:
            continue
        if decoder.feed(chunk):
            return True
    return False


def capture(ser, duration, scale=1.0, on_frame=None):
    """采集指定时长，返回 ``(samples, stats, timestamps)``。

    ``samples`` 形状为 ``(n, CHANNEL_COUNT)``，单位由 ``scale`` 决定
    （1.0 -> V，1000.0 -> mV）。
    """
    samples = []
    timestamps = []
    decoder = FrameDecoder()
    deadline = time.monotonic() + duration

    while time.monotonic() < deadline:
        waiting = ser.in_waiting
        chunk = ser.read(waiting if waiting > 0 else 1)
        if not chunk:
            continue

        frames = decoder.feed(chunk)
        now = time.monotonic()
        for values in frames:
            samples.append(values)
            timestamps.append(now)
            if on_frame is not None:
                on_frame(values)

    if samples:
        samples = np.asarray(samples, dtype=np.float64) * scale
    else:
        samples = np.zeros((0, CHANNEL_COUNT), dtype=np.float64)

    stats = {
        "tail_errors": decoder.tail_errors,
        "nan_inf": decoder.nan_inf_frames,
        "sync_lost_bytes": decoder.sync_lost_bytes,
        "duration": duration,
    }
    return samples, stats, timestamps


class FrameParser:
    """把解码结果送入有限长度队列，并统计应用层丢帧（链路压测用）。"""

    def __init__(self, frame_queue=None):
        self.frame_queue = frame_queue
        self.decoder = FrameDecoder()
        self.lock = threading.Lock()

        self.rx_bytes_total = 0
        self.valid_frames = 0
        self.queue_dropped_frames = 0

        self.latest_frame = None
        self.first_valid_event = threading.Event()

    def feed(self, chunk):
        if not chunk:
            return

        with self.lock:
            self.rx_bytes_total += len(chunk)
            frames = self.decoder.feed(chunk)
            for values in frames:
                self.valid_frames += 1
                self.latest_frame = values
                self.first_valid_event.set()
                if self.frame_queue is None:
                    continue
                try:
                    self.frame_queue.put_nowait(values)
                except Exception:
                    # 这是应用层队列溢出计数，不等同于 UART 硬件溢出。
                    self.queue_dropped_frames += 1

    def snapshot(self):
        """返回线程安全的累计计数快照。"""
        with self.lock:
            return {
                "rx_bytes_total": self.rx_bytes_total,
                "valid_frames": self.valid_frames,
                "tail_error_frames": self.decoder.tail_errors,
                "nan_inf_frames": self.decoder.nan_inf_frames,
                "sync_lost_bytes": self.decoder.sync_lost_bytes,
                "queue_dropped_frames": self.queue_dropped_frames,
                "latest_frame": self.latest_frame,
            }


class SerialReceiver(threading.Thread):
    """后台接收线程：读字节并交给 ``parser.feed()``。"""

    def __init__(self, serial_port, parser, read_limit=4096):
        super().__init__(name="SerialReceiver", daemon=True)
        self.serial_port = serial_port
        self.parser = parser
        self.read_limit = read_limit
        self.stop_event = threading.Event()
        self.error = None

    def run(self):
        try:
            while not self.stop_event.is_set():
                waiting = self.serial_port.in_waiting
                read_size = min(waiting, self.read_limit) if waiting > 0 else 1
                chunk = self.serial_port.read(read_size)
                if chunk:
                    self.parser.feed(chunk)
        except Exception as exc:
            self.error = exc
            self.stop_event.set()

    def stop(self):
        self.stop_event.set()
