# -*- coding: utf-8 -*-
"""SSVEP 视觉刺激后端。"""

from abc import ABC, abstractmethod
import math

import numpy as np


class StimulusBackend(ABC):
    """提供统一的刺激生命周期；每个目标共享试次起点和帧编号。"""

    def __init__(self):
        self.targets = {}
        self.refresh_rate = 60.0
        self.started_at = None
        self.duration = None

    def setup(self, targets, refresh_rate):
        self.targets = {item["id"]: dict(item) for item in targets}
        self.refresh_rate = float(refresh_rate)

    def start(self, target, freq, phase, duration):
        if target not in self.targets:
            raise KeyError("未知刺激目标：{}".format(target))
        self.targets[target].update(
            frequency=float(freq), phase=float(phase), duration=float(duration)
        )
        self.started_at = 0.0
        self.duration = float(duration)
        self.on_trigger(target, "start")

    def stop(self):
        if self.started_at is not None:
            for target in self.targets:
                self.on_trigger(target, "stop")
        self.started_at = None
        self.duration = None

    def on_trigger(self, target, event):
        """刺激事件钩子，供实验记录器扩展。"""

    @abstractmethod
    def next_frame(self, target, frame_index, elapsed_seconds, size):
        """返回 0–255 的灰度标量或二维 uint8 灰度帧。"""


class FlickerBlockBackend(StimulusBackend):
    """原有整块正弦/方波刺激，保持既有逐帧灰度计算。"""

    def __init__(self, square_wave=False, square_wave_modulo=False):
        super().__init__()
        self.square_wave = bool(square_wave)
        self.square_wave_modulo = bool(square_wave_modulo)

    def next_frame(self, target, frame_index, elapsed_seconds, size):
        config = self.targets[target]
        frequency = config["frequency"]
        phase = config["phase"]
        if self.square_wave:
            # 相位按周计时移：phase 是该目标正弦基本分量的初相（弧度）。
            offset_seconds = phase / (2 * math.pi * frequency)
            if self.square_wave_modulo:
                cycles = ((elapsed_seconds + offset_seconds) * frequency) % 1.0
                return 255 if cycles < 0.5 else 0
            half_period = 0.5 / frequency
            cycles = int((elapsed_seconds + offset_seconds) / half_period)
            return 255 if cycles % 2 == 0 else 0
        value = 1 + math.sin(2 * math.pi * frequency * elapsed_seconds + phase)
        return int(255 * value * 0.5)


class NewtonRingBackend(StimulusBackend):
    """按离散显示帧生成黑白等面积同心环及中心注视点。"""

    def __init__(self, rm=5.3, grid_step=0.01, spatial_scale=6.0,
                 contrast=1.0, radius_fraction=0.44, phase_offset=0.0):
        super().__init__()
        self.rm = float(rm)
        self.grid_step = float(grid_step)
        self.spatial_scale = float(spatial_scale)
        self.contrast = float(contrast)
        self.radius_fraction = float(radius_fraction)
        self.phase_offset = float(phase_offset)
        if self.rm <= 0 or self.grid_step <= 0:
            raise ValueError("牛顿环 rm 和网格步长必须大于 0")
        if not 0.0 <= self.contrast <= 1.0:
            raise ValueError("牛顿环对比度必须在 0 到 1 之间")
        if not 0.0 < self.radius_fraction <= 0.5:
            raise ValueError("牛顿环半径比例必须在 0 到 0.5 之间")
        self._coordinates = {}

    def next_frame(self, target, frame_index, elapsed_seconds, size):
        width, height = map(int, size)
        width, height = max(1, width), max(1, height)
        yy, xx = self._coordinate_grid(width, height)
        config = self.targets[target]
        frequency = config["frequency"]
        phase = (np.pi / 2 + np.pi / 2 * np.sin(
            2 * np.pi * frequency * float(elapsed_seconds) - np.pi / 2
        ) + config["phase"] + self.phase_offset)
        radial = np.hypot(xx, yy)
        radial = np.floor(radial / self.grid_step) * self.grid_step
        inside = radial <= 1.0
        # cos(k*r²+φ) 使相邻明暗边界的半径平方近似等距。
        # spatial_scale 控制环对数；默认约 5 组黑白环。
        phase_field = 2.0 * np.pi * self.spatial_scale * radial ** 2 + phase
        pattern = 127.5 + 127.5 * self.contrast * np.cos(phase_field)
        frame = np.full((height, width), 128, dtype=np.uint8)
        frame[inside] = np.rint(
            np.clip(pattern[inside], 0.0, 255.0)
        ).astype(np.uint8)

        # 中心小注视点采用黑白反色边缘，保持在明暗中心上都清晰可见。
        dot_radius = max(1.0, min(width, height) * 0.025)
        dot = (xx * self.radius_fraction * min(width, height)) ** 2
        dot += (yy * self.radius_fraction * min(width, height)) ** 2
        dot_mask = dot <= dot_radius ** 2
        frame[dot_mask] = 255 - frame[dot_mask]
        return frame

    def _coordinate_grid(self, width, height):
        key = (width, height)
        if key not in self._coordinates:
            radius_px = max(1.0, min(width, height) * self.radius_fraction)
            y = (np.arange(height, dtype=np.float32) - (height - 1) / 2) / radius_px
            x = (np.arange(width, dtype=np.float32) - (width - 1) / 2) / radius_px
            self._coordinates[key] = np.meshgrid(x, y)
        return self._coordinates[key]

