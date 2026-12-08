# -*- coding: utf-8 -*-
"""用全屏闪烁测试图检查程序画面提交节拍与显示器刷新率。

运行示例：
    python tools/test_stimulus_timing.py
    python tools/test_stimulus_timing.py --refresh-rate 320 --duration 4
    python tools/test_stimulus_timing.py --frequency 10 --windowed

本工具用 SDL2 硬件渲染器请求垂直同步，并记录 present 前后的软件时间戳。
它能检查应用提交节拍，但不能代替光电二极管测量显示器实际发光。
"""

import argparse
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np
import pygame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config


def _windows_display_modes():
    """读取连接到桌面的 Windows 显示器模式，按 SDL 屏幕序号排列。"""
    modes = []
    try:
        import win32api
        device_index = 0
        while device_index < 16:
            try:
                device = win32api.EnumDisplayDevices(None, device_index)
            except Exception:
                break
            device_index += 1
            if not int(device.StateFlags) & 0x1:
                continue
            try:
                settings = win32api.EnumDisplaySettings(device.DeviceName, -1)
            except Exception:
                continue
            modes.append({
                "device": str(device.DeviceName),
                "name": str(device.DeviceString),
                "refresh_rate": float(settings.DisplayFrequency),
                "width": int(settings.PelsWidth),
                "height": int(settings.PelsHeight),
            })
    except Exception:
        return []
    return modes


def _estimate_frequency(times, luminance, expected_hz):
    """根据每次提交的灰度样本拟合闪烁频率，仅作软件侧估算。"""
    times = np.asarray(times, dtype=np.float64)
    luminance = np.asarray(luminance, dtype=np.float64)
    if times.size < 20 or float(np.ptp(luminance)) < 5:
        return float("nan")
    times = times - times[0]
    centered = luminance - np.mean(luminance)
    span = min(max(0.75, expected_hz * 0.12), 3.0)
    low = max(0.1, expected_hz - span)
    high = expected_hz + span
    best_frequency, best_error = float("nan"), float("inf")
    for frequency in np.linspace(low, high, 401):
        phase = 2.0 * np.pi * frequency * times
        design = np.column_stack((np.sin(phase), np.cos(phase), np.ones_like(phase)))
        coefficients, _, _, _ = np.linalg.lstsq(design, luminance, rcond=None)
        residual = luminance - design @ coefficients
        error = float(np.dot(residual, residual))
        if error < best_error:
            best_error = error
            best_frequency = float(frequency)
    return best_frequency


def _measure_frequency(renderer, screen_size, frequency, root, duration,
                       refresh_rate, clock):
    """通过 SDL2 硬件渲染器显示刺激并记录同步 present 时间。"""
    width, height = screen_size
    patch_size = max(180, min(width, height) // 3)
    patch = pygame.Rect(0, 0, patch_size, patch_size)
    patch.center = (width // 2, height // 2)
    expected_period = 1.0 / refresh_rate
    timestamps = []
    luminance_values = []
    flip_durations = []
    start_ns = None
    end_ns = None
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False

        if not running:
            break

        before_flip_ns = time.perf_counter_ns()
        if start_ns is None:
            start_ns = before_flip_ns
        elapsed = (before_flip_ns - start_ns) / 1e9
        if elapsed >= duration:
            break

        level = int(round(127.5 + 127.5 * math.sin(2.0 * math.pi * frequency * elapsed)))
        renderer.draw_color = (18, 18, 18, 255)
        renderer.clear()
        renderer.draw_color = (level, level, level, 255)
        renderer.fill_rect(patch)

        call_start_ns = time.perf_counter_ns()
        renderer.present()
        call_end_ns = time.perf_counter_ns()
        if start_ns is None:
            start_ns = call_end_ns
        timestamps.append(call_end_ns)
        luminance_values.append(level)
        flip_durations.append((call_end_ns - call_start_ns) / 1e6)
        end_ns = call_end_ns

        # 上限设为目标屏幕刷新率的四倍，避免无同步时测试循环无限占用 CPU，
        # 同时避免软件限速把“没有垂直同步”伪装成刷新率匹配。
        clock.tick_busy_loop(max(1000, int(round(refresh_rate * 4.0))))

    if len(timestamps) < 2:
        return None

    times = (np.asarray(timestamps, dtype=np.float64) - timestamps[0]) / 1e9
    intervals = np.diff(times)
    slots = np.maximum(1, np.rint(intervals / expected_period).astype(int))
    missed = int(np.sum(np.maximum(0, slots - 1)))
    elapsed_seconds = max((end_ns - timestamps[0]) / 1e9, 1e-9)
    measured_hz = (len(timestamps) - 1) / elapsed_seconds
    estimated_hz = _estimate_frequency(times, luminance_values, frequency)
    missed_ratio = missed / max(1, len(intervals) + missed)
    period_error_pct = (measured_hz - refresh_rate) / refresh_rate * 100.0
    result = {
        "root": root,
        "target_hz": float(frequency),
        "estimated_hz": estimated_hz,
        "refresh_hz": float(refresh_rate),
        "measured_frame_hz": float(measured_hz),
        "frame_rate_error_pct": float(period_error_pct),
        "frames": len(timestamps),
        "missed_refreshes": missed,
        "missed_ratio_pct": missed_ratio * 100.0,
        "interval_mean_ms": float(np.mean(intervals) * 1000.0),
        "interval_p95_ms": float(np.percentile(intervals, 95) * 1000.0),
        "interval_max_ms": float(np.max(intervals) * 1000.0),
        "flip_call_mean_ms": float(np.mean(flip_durations)),
    }
    result["samples"] = [
        (index, float(times[index]), int(luminance_values[index]),
         None if index == 0 else float(intervals[index - 1] * 1000.0))
        for index in range(len(timestamps))
    ]
    return result


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-rate", type=float,
        help="指定目标屏幕刷新率 Hz；会优先选择刷新率匹配的屏幕",
    )
    parser.add_argument("--display", type=int,
                        help="指定 SDL 屏幕序号（从 0 开始）；省略时按刷新率自动选择")
    parser.add_argument(
        "--frequency", type=float, action="append",
        help="只测指定刺激频率；可重复传入，默认测 config.py 的七个钢琴频率",
    )
    parser.add_argument("--duration", type=float, default=3.0,
                        help="每个刺激频率的测量秒数，默认 3 秒")
    parser.add_argument("--windowed", action="store_true",
                        help="使用窗口模式；默认全屏测试")
    parser.add_argument("--output", help="CSV 输出路径；默认写入 results/ 并使用时间戳")
    args = parser.parse_args(argv)
    if args.duration < 1.0:
        parser.error("--duration 至少为 1 秒")

    display_modes = _windows_display_modes()
    display_index = args.display if args.display is not None else 0
    if args.display is None and args.refresh_rate is not None:
        matched = next((index for index, mode in enumerate(display_modes)
                       if abs(mode["refresh_rate"] - args.refresh_rate) <= 1.0),
                       None)
        if matched is not None:
            display_index = matched
    detected_refresh = (
        display_modes[display_index]["refresh_rate"]
        if 0 <= display_index < len(display_modes) else None
    )
    refresh_rate = args.refresh_rate or detected_refresh or float(
        config.PIANO_DISPLAY_REFRESH_RATE_HZ
    )
    if refresh_rate <= 0:
        parser.error("刷新率必须大于 0")
    frequencies = args.frequency or list(config.PIANO_SSVEP_TARGET_FREQUENCIES_HZ)
    if any(value <= 0 or value >= refresh_rate / 2 for value in frequencies):
        parser.error("测试频率必须大于 0 且低于屏幕刷新率的一半（奈奎斯特限制）")

    pygame.init()
    display_count = pygame.display.get_num_displays()
    if not 0 <= display_index < display_count:
        parser.error("屏幕序号 {} 无效；当前 pygame 检测到 {} 个屏幕".format(
            display_index, display_count
        ))
    from pygame._sdl2.video import Renderer, Window, WINDOWPOS_CENTERED

    if args.windowed:
        display_size = (1280, 800)
        fullscreen_desktop = False
    else:
        desktop_sizes = pygame.display.get_desktop_sizes()
        display_size = tuple(max(1, int(value))
                             for value in desktop_sizes[display_index])
        fullscreen_desktop = True
    centered = WINDOWPOS_CENTERED | display_index
    window = Window(
        "YuEEG 刺激刷新节拍检查", size=display_size,
        position=(centered, centered), fullscreen_desktop=fullscreen_desktop,
    )
    try:
        renderer = Renderer(window, accelerated=1, vsync=True)
        vsync_requested = True
    except (TypeError, pygame.error) as error:
        vsync_requested = False
        try:
            renderer = Renderer(window, accelerated=1, vsync=False)
        except pygame.error as fallback_error:
            window.destroy()
            pygame.quit()
            raise RuntimeError(
                "无法建立 SDL2 硬件渲染器：{}；无垂直同步备用路径也失败：{}".format(
                    error, fallback_error
                )
            )

    output_path = (Path(args.output).expanduser().resolve() if args.output else
                   ROOT / "results" / "stimulus_timing_{}.csv".format(
                       time.strftime("%Y%m%d_%H%M%S")
                   ))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clock = pygame.time.Clock()
    actual_display_index = int(window.display_index)
    actual_size = tuple(int(value) for value in window.size)
    print("SDL 窗口实际所在屏幕序号：{}；窗口尺寸：{}×{}。".format(
        actual_display_index, actual_size[0], actual_size[1]
    ))
    if actual_display_index != display_index:
        print("警告：SDL 窗口未放到请求的屏幕，本次不能用于判断目标屏幕刷新率。")
    if detected_refresh is None:
        print("无法读取所选屏幕的 Windows 刷新率；本次按 {:.3f} Hz 计算。".format(
            refresh_rate
        ))
    else:
        mode = display_modes[display_index]
        print("测试屏幕：SDL 序号 {} / {}，Windows 模式 {}×{} @ {:.3f} Hz。".format(
            display_index, mode["device"], mode["width"], mode["height"],
            detected_refresh,
        ))
    print("垂直同步请求：{}；测量期间不要切换窗口或运行重负载程序。".format(
        "已请求" if vsync_requested else "不可用"
    ))
    print("按 Esc 或 Q 可提前退出。CSV：{}".format(output_path))

    results = []
    try:
        for index, frequency in enumerate(frequencies):
            root = (config.PIANO_SSVEP_TARGET_ROOTS[index]
                    if hasattr(config, "PIANO_SSVEP_TARGET_ROOTS") and
                    index < len(config.PIANO_SSVEP_TARGET_ROOTS)
                    else "目标{}".format(index + 1))
            print("测量 {} {:.3f} Hz...".format(root, frequency), flush=True)
            result = _measure_frequency(
                renderer, actual_size, float(frequency), root, args.duration,
                refresh_rate, clock,
            )
            if result is None:
                break
            results.append(result)
            print(
                "  估算刺激 {:.3f} Hz；画面提交 {:.2f} Hz（目标 {:.2f} Hz）；"
                "漏周期 {}（{:.2f}%）；间隔 P95 {:.3f} ms，最大 {:.3f} ms".format(
                    result["estimated_hz"], result["measured_frame_hz"],
                    refresh_rate, result["missed_refreshes"],
                    result["missed_ratio_pct"], result["interval_p95_ms"],
                    result["interval_max_ms"],
                ),
                flush=True,
            )
    finally:
        window.destroy()
        pygame.quit()

    if not results:
        print("没有取得足够的画面样本，未写入结果。")
        return 1

    fields = (
        "root", "target_hz", "estimated_hz", "refresh_hz",
        "measured_frame_hz", "frame_rate_error_pct", "frames",
        "missed_refreshes", "missed_ratio_pct", "interval_mean_ms",
        "interval_p95_ms", "interval_max_ms", "flip_call_mean_ms",
    )
    with output_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result[field] for field in fields})
    with output_path.with_name(output_path.stem + "_frames.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("root", "target_hz", "frame_index", "elapsed_seconds",
                         "luminance", "interval_ms"))
        for result in results:
            for frame_index, elapsed, luminance, interval_ms in result["samples"]:
                writer.writerow((result["root"], result["target_hz"], frame_index,
                                 elapsed, luminance, interval_ms))
    print("汇总结果已保存：{}".format(output_path))
    print("逐帧结果已保存：{}".format(
        output_path.with_name(output_path.stem + "_frames.csv")
    ))
    print("注意：这是软件 flip() 节拍估算；不能确认显示器实际发光或扫描输出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
