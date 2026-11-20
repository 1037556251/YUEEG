# -*- coding: utf-8 -*-
"""钢琴块三范式对比采集数据记录。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np


class PianoCompareRecorder:
    """缓存一轮连续 EEG 与事件，并以可供离线重切窗的 NPZ 格式保存。"""

    def __init__(self, output_directory, session_id, paradigm, start_index,
                 metadata):
        self.output_directory = Path(output_directory)
        self.session_id = str(session_id)
        self.paradigm = str(paradigm)
        self.start_index = int(start_index)
        self.next_sample_index = self.start_index
        self.metadata = dict(metadata)
        self.sample_chunks = []
        self.raw_sample_chunks = []
        self.events = []
        self.saved_path = None

    def add_event(self, event_type, sample_index, **details):
        event = {
            "event": str(event_type),
            "sample_index": int(sample_index),
        }
        event.update(details)
        self.events.append(event)

    def append_samples(self, start_index, raw_data, filtered_data):
        """追加连续的原始及陷波后 (通道数, 时间点数) EEG 样本。"""
        raw_values = np.asarray(raw_data, dtype=np.float64)
        filtered_values = np.asarray(filtered_data, dtype=np.float64)
        if (raw_values.ndim != 2 or filtered_values.ndim != 2 or
                raw_values.shape != filtered_values.shape):
            raise ValueError("对比采集 EEG 必须为 (通道数, 时间点数) 二维数组")
        start_index = int(start_index)
        if start_index != self.next_sample_index:
            raise ValueError(
                "EEG 记录采样序号不连续：期望 {}，收到 {}".format(
                    self.next_sample_index, start_index
                )
            )
        if raw_values.shape[1]:
            self.raw_sample_chunks.append(raw_values.copy())
            self.sample_chunks.append(filtered_values.copy())
            self.next_sample_index += raw_values.shape[1]

    def save(self, end_index, stop_reason):
        if self.saved_path is not None:
            return self.saved_path

        self.add_event("recording_end", end_index, reason=str(stop_reason))
        self.output_directory.mkdir(parents=True, exist_ok=True)
        safe_session = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.session_id).strip("._")
        if not safe_session:
            safe_session = "session"
        if safe_session.isdigit():
            dataset_index = int(safe_session)
            if dataset_index < 1:
                raise ValueError("数据集编号必须是大于 0 的整数")
        else:
            index_pattern = re.compile(
                r"^piano_{}_([1-9][0-9]*)\.npz$".format(
                    re.escape(self.paradigm)
                )
            )
            existing_indices = [
                int(match.group(1))
                for path in self.output_directory.glob(
                    "piano_{}_*.npz".format(self.paradigm)
                )
                for match in [index_pattern.match(path.name)]
                if match is not None
            ]
            dataset_index = max(existing_indices, default=0) + 1

        self.saved_path = self.output_directory / "piano_{}_{}.npz".format(
            self.paradigm, dataset_index
        )
        if self.saved_path.exists():
            raise FileExistsError(
                "数据集文件已存在：{}；请使用新的 --compare-session 编号".format(
                    self.saved_path
                )
            )

        if self.sample_chunks:
            eeg = np.concatenate(self.sample_chunks, axis=1)
            eeg_raw = np.concatenate(self.raw_sample_chunks, axis=1)
        else:
            channel_count = len(self.metadata.get("channel_indices", ()))
            eeg = np.empty((channel_count, 0), dtype=np.float64)
            eeg_raw = np.empty((channel_count, 0), dtype=np.float64)
        metadata = dict(self.metadata)
        metadata.update({
            "session_id": self.session_id,
            "dataset_index": dataset_index,
            "paradigm": self.paradigm,
            "sample_start_index": self.start_index,
            "sample_end_index": int(end_index),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": str(stop_reason),
            "eeg_unit": "V",
        })
        np.savez_compressed(
            self.saved_path,
            eeg=eeg,
            eeg_raw=eeg_raw,
            events_json=np.asarray(json.dumps(self.events, ensure_ascii=False)),
            metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
            sample_rate=np.asarray(float(metadata["sample_rate"])),
            channel_indices=np.asarray(metadata.get("channel_indices", ()), dtype=np.int64),
            target_roots=np.asarray(metadata.get("target_roots", ()), dtype="U32"),
            target_frequencies_hz=np.asarray(
                metadata.get("target_frequencies_hz", ()), dtype=np.float64
            ),
        )
        self.sample_chunks.clear()
        self.raw_sample_chunks.clear()
        return self.saved_path
