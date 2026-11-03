# -*- coding: utf-8 -*-
"""
ADS1299 实时心电图 (ECG) 临床高清晰版
特点：
  1. 8~20Hz 带通，完美提取 QRS 波，波形锐利
  2. 只显示 CH1 全屏
  3. 自动检测 R 波并高亮
"""

import sys
import struct
import time
import threading
from collections import deque

import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy import signal

# -------------------- 配置 --------------------
SERIAL_PORT = "COM7"
BAUD_RATE = 921600
SAMPLE_RATE = 500
CHANNEL_COUNT = 8
HEADER = b"\xAA\x55"
TAIL = 0x5A
FRAME_SIZE = 35
WINDOW_SIZE = 500
ANIMATION_INTERVAL_MS = 20

class SerialEEGReader(threading.Thread):
    def __init__(self, port):
        super().__init__(name="SerialEEGReader", daemon=True)
        self.port = port
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.channels = [deque(maxlen=WINDOW_SIZE) for _ in range(CHANNEL_COUNT)]
        self.serial_port = None
        self.total_frames = 0

        # 8~20 Hz 带通，完美提取 QRS
        self.b_high, self.a_high = signal.butter(2, [8.0, 20.0], btype='band', fs=SAMPLE_RATE)
        self.zi_high = [signal.lfilter_zi(self.b_high, self.a_high) for _ in range(CHANNEL_COUNT)]

    def run(self):
        try:
            self.serial_port = serial.Serial(self.port, baudrate=BAUD_RATE, timeout=0.1)
            time.sleep(2.0)
            self.serial_port.reset_input_buffer()
            
            self.serial_port.write(b'1')
            time.sleep(0.5)
            self.serial_port.reset_input_buffer()
            print("已发送启动命令 '1'，开始等待数据...")

            rx_buffer = bytearray()
            while not self.stop_event.is_set():
                waiting = self.serial_port.in_waiting
                chunk = self.serial_port.read(min(waiting, 4096) if waiting else 1)
                if not chunk:
                    continue
                
                rx_buffer.extend(chunk)
                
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
                        del rx_buffer[0]
                        continue

                    payload = frame[len(HEADER):-1]
                    values = struct.unpack("<8f", payload)
                    del rx_buffer[:FRAME_SIZE]

                    if not np.isfinite(values).all():
                        continue

                    filtered = []
                    for i in range(CHANNEL_COUNT):
                        val = values[i] * 1e6
                        y_high, self.zi_high[i] = signal.lfilter(self.b_high, self.a_high, [val], zi=self.zi_high[i])
                        filtered.append(y_high[0])

                    with self.lock:
                        for i in range(CHANNEL_COUNT):
                            self.channels[i].append(filtered[i])
                        self.total_frames += 1
                        if self.total_frames % 1000 == 0:
                            print(f"已接收 {self.total_frames} 帧...")

        except serial.SerialException as e:
            print(f"串口错误: {e}")
        finally:
            if self.serial_port and self.serial_port.is_open:
                self.serial_port.close()

    def stop(self):
        self.stop_event.set()

    def snapshot(self):
        with self.lock:
            return [np.array(ch) for ch in self.channels]


def main():
    reader = SerialEEGReader(SERIAL_PORT)
    
    plt.style.use('dark_background')
    # 只画一个子图，全屏显示 CH1
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("YuEEG 临床级心电 (CH1 胸口，8-20Hz滤波)", fontsize=14, color='cyan')
    
    line, = ax.plot([], [], linewidth=1.5, color='#00FFCC', label='CH1')
    peaks_scatter, = ax.plot([], [], 'ro', markersize=6, label='R波 (心跳)')
    
    ax.set_ylabel("Amplitude (μV)", fontsize=12)
    ax.set_xlabel("时间 (秒)", fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(0, WINDOW_SIZE / SAMPLE_RATE)
    ax.set_ylim(-1000, 1000)
    ax.legend(loc='upper right')

    def update(_):
        data = reader.snapshot()
        if len(data[0]) < 10:
            return line, peaks_scatter

        y = data[0]
        t = np.arange(len(y)) / SAMPLE_RATE
        
        # 找 R 波
        # 动态计算阈值：最大值的一半或最小值+高度
        try:
            peaks, _ = signal.find_peaks(y, height=np.max(y)*0.5, distance=SAMPLE_RATE*0.3)
        except Exception:
            peaks = []
            
        px = t[peaks]
        py = y[peaks]
        
        line.set_data(t, y)
        peaks_scatter.set_data(px, py)
        
        # 动态 Y 轴自适应
        if len(y) > 10:
            low, high = np.min(y), np.max(y)
            span = high - low
            if span < 100: span = 100
            ax.set_ylim(low - span*0.2, high + span*0.2)

        return line, peaks_scatter

    reader.start()
    ani = FuncAnimation(fig, update, interval=ANIMATION_INTERVAL_MS, blit=False, cache_frame_data=False)

    def on_close(_event):
        reader.stop()

    fig.canvas.mpl_connect('close_event', on_close)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
