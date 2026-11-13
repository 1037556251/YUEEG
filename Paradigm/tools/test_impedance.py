"""通过 ADS1299 的交流激励估算各通道阻抗。

示例：cd E:\bci\YuEEG\Paradigm
        & "D:\conda\envs\YuEEG\python.exe" .\tools\test_impedance.py --port COM7
帧格式：AA 55 + 8 个 little-endian float32 电压(V) + 5A，共 35 字节。
"""
import argparse
import struct
import sys
import time

import numpy as np
import serial


HEADER = b"\xAA\x55"
TAIL = 0x5A
FRAME_SIZE = 35
STIM_CURRENT_A = 24e-9


def read_frame(ser, buffer):
    """从串口缓冲区取出一帧；自动丢弃包头前的杂字节并校验包尾。"""
    while True:
        start = buffer.find(HEADER)
        if start >= 0:
            if start:
                del buffer[:start]
            if len(buffer) >= FRAME_SIZE:
                frame = bytes(buffer[:FRAME_SIZE])
                del buffer[:FRAME_SIZE]
                if frame[-1] != TAIL:
                    # 包尾错位时只丢弃首字节，重新搜索，尽量保持同步。
                    del buffer[:0]
                    return None
                return frame
        elif len(buffer) > 1:
            # 保留最后一个字节，因为它可能是跨 read 的 0xAA 包头首字节。
            del buffer[:-1]

        chunk = ser.read(max(1, min(ser.in_waiting or 1, 4096)))
        if chunk:
            buffer.extend(chunk)
        else:
            return None


def collect_samples(ser, n_channels, duration):
    """按帧收集指定时长的数据，串口超时会由循环持续等待。"""
    samples = []
    buffer = bytearray()
    deadline = time.monotonic() + duration
    bad_frames = 0
    while time.monotonic() < deadline:
        frame = read_frame(ser, buffer)
        if frame is None:
            continue
        if frame[-1] != TAIL:
            bad_frames += 1
            continue
        values = struct.unpack("<8f", frame[2:34])
        samples.append(values[:n_channels])
    return np.asarray(samples, dtype=np.float64), bad_frames


def estimate_impedance(samples, sample_rate, stim_current):
    """用激励频率处的单边 FFT 峰值估算阻抗。

    去均值可消除直流偏置。rfft 给出正频率谱；对非 DC/Nyquist 频点，
    乘 2/N 得到正弦峰值幅度 V_peak。阻抗幅值由 |Z|=V_peak/I_stim
    得到，最后换算为 kΩ。频率只在 20–150 Hz 内搜索，以避开直流漂移。
    """
    n_samples, n_channels = samples.shape
    if n_samples < 4:
        raise ValueError("收到的数据帧太少，无法进行 FFT")
    centered = samples - np.mean(samples, axis=0, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=0)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    amplitudes = 2.0 * np.abs(spectrum) / n_samples
    amplitudes[0, :] *= 0.5  # DC 分量不应乘 2（搜索区间通常不会用到）
    if n_samples % 2 == 0:
        amplitudes[-1, :] *= 0.5  # Nyquist 点同样没有负频率镜像

    band = (freqs >= 20.0) & (freqs <= 150.0)
    if not np.any(band):
        raise ValueError("采样率过低，FFT 在 20–150 Hz 范围内没有频点")
    band_indices = np.flatnonzero(band)
    peak_indices = band_indices[np.argmax(amplitudes[band, :], axis=0)]
    peak_v = amplitudes[peak_indices, np.arange(n_channels)]
    peak_hz = freqs[peak_indices]
    impedance_kohm = peak_v / stim_current / 1e3
    return peak_hz, peak_v, impedance_kohm


def main(argv=None):
    parser = argparse.ArgumentParser(description="ADS1299 各通道交流阻抗测量")
    parser.add_argument("--port", required=True, help="串口名称，例如 COM3")
    parser.add_argument("--channels", type=int, default=8, help="读取通道数（1–8，默认 8）")
    parser.add_argument("--baudrate", type=int, default=921600, help="串口波特率")
    parser.add_argument("--sample-rate", type=float, default=500.0, help="采样率 SPS（默认 500）")
    parser.add_argument("--duration", type=float, default=1.0, help="每次刷新使用的数据时长秒（默认 1 秒）")
    parser.add_argument(
        "--current-na",
        type=float,
        default=STIM_CURRENT_A * 1e9,
        help="激励电流 nA（默认与固件一致：24 nA）",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.channels <= 8:
        parser.error("--channels 必须在 1 到 8 之间")
    if args.sample_rate <= 0 or args.duration <= 0 or args.current_na <= 0:
        parser.error("采样率、时长和激励电流必须为正数")

    ser = None
    try:
        ser = serial.Serial(args.port, baudrate=args.baudrate, timeout=0.1)
        print("已连接 {} @ {} baud".format(args.port, args.baudrate))
        ser.write(b"2")
        ser.flush()
        time.sleep(0.1)  # 给下位机切换激励模式的时间
        ser.reset_input_buffer()
        expected = int(round(args.sample_rate * args.duration))
        print("阻抗模式已启动，每 {:.2f}s 刷新一次（目标约 {} 帧/次）。按 Ctrl+C 停止。".format(
            args.duration, expected
        ))
        while True:
            samples, bad_frames = collect_samples(ser, args.channels, args.duration)
            if samples.size == 0:
                raise RuntimeError("本轮未收到有效数据帧；请检查串口、帧格式及下位机模式")
            peak_hz, peak_v, impedance = estimate_impedance(
                samples, args.sample_rate, args.current_na * 1e-9
            )
            print("\n[{}] {} 帧{} | I_stim={:g} nA".format(
                time.strftime("%H:%M:%S"), len(samples),
                "（存在包尾校验失败）" if bad_frames else "", args.current_na
            ))
            for ch, (hz, volts, kohm) in enumerate(zip(peak_hz, peak_v, impedance), 1):
                if kohm < 5:
                    quality = "Excellent"
                elif kohm < 10:
                    quality = "Good"
                elif kohm > 50:
                    quality = "Poor/Bad"
                else:
                    quality = "Fair"
                print("CH{}: {:.3f} kΩ | peak {:.2f} Hz | V_peak {:.6g} V | {}".format(
                    ch, kohm, hz, volts, quality
                ))
        return 0
    except KeyboardInterrupt:
        print("\n收到停止请求，正在切回正常采集模式…")
        return 0
    except (serial.SerialException, OSError) as exc:
        print("串口错误：{}".format(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print("测量失败：{}".format(exc), file=sys.stderr)
        return 1
    finally:
        if ser is not None:
            try:
                if ser.is_open:
                    ser.write(b"1")
                    ser.flush()
                    time.sleep(0.05)
                    ser.close()
                    print("已切回正常连续采集模式并关闭串口")
            except (serial.SerialException, OSError) as exc:
                print("切回模式/关闭串口时出错：{}".format(exc), file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
