# -*- coding: utf-8 -*-
"""兼容旧导入路径；协议和串口实现现集中于仓库根目录 core.py。"""

from config import (
    BAUD_RATE,
    CHANNEL_COUNT,
    CMD_CONTINUOUS,
    CMD_IMPEDANCE,
    CMD_SELFTEST,
    DEFAULT_PORT,
    FRAME_SIZE,
    HEADER,
    PAYLOAD_FORMAT,
    SAMPLE_RATE,
    TAIL,
)
from core import (
    FrameDecoder,
    capture,
    open_stream,
    parse_frames,
    send_command,
    wait_for_first_frame,
)

__all__ = [
    "BAUD_RATE", "CHANNEL_COUNT", "CMD_CONTINUOUS", "CMD_IMPEDANCE",
    "CMD_SELFTEST", "DEFAULT_PORT", "FRAME_SIZE", "HEADER",
    "PAYLOAD_FORMAT", "SAMPLE_RATE", "TAIL", "FrameDecoder", "capture",
    "open_stream", "parse_frames", "send_command", "wait_for_first_frame",
]
