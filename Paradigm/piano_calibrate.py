# -*- coding: utf-8 -*-
"""频率校准模式：7 键同时呈现，逐个槽位试选，定表后再整体验收。

与三范式采集完全分开：
- 参数来自 ``config_calib``（不 import 采集的 ``config``）；
- 数据落 ``data_save/piano_calibration/``；
- 控制器是独立类，不复用 ``PianoCompareController`` 的状态机；
- 只借用渲染（``SSVEP_Piano``）与串口接口（``SerialThread``）。

流程（详见 docs/频率校准方案.md）：
    槽位 0..6 逐个填：候选闪 TRIALS_PER_CANDIDATE 次 → 判 → 锁定/补测/换下一个；
    还没定的槽位用占位频率，保证 7 键始终同时闪；
    7 个都定下后跑总验收，不达标就换掉最差的键再验一轮。
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
from PyQt5 import QtCore
from PyQt5.QtCore import QTimer


from config_calib import (
    ACCEPT_PER_KEY,
    ALPHA_BAND_HZ,
    BANDPASS_HZ,
    CIRCLES_SIZE_SCALE,
    DATA_DIR,
    EXTRA_TRIALS,
    FREQ_POOL,
    HIGH_CUTOFF_HZ,
    KEEP_REJECTED,
    LINE_GUARD_HZ,
    LOCK_MIN_ACC,
    LOW_CUTOFF_HZ,
    MARGIN_EXTRA,
    MARGIN_LOCK,
    MARGIN_MAJORITY,
    MIN_HITS,
    MAX_CANDIDATES,
    MIN_SPACING_HZ,
    PREFERRED_SPACING_HZ,
    NUM_FILTERBANKS,
    NUM_HARMONICS,
    PAUSE_ON_ANOMALY,
    PLACEHOLDER_FREQS,
    SAMPLE_RATE_HZ,
    SLOT_ORDER,
    STALL_PAUSE_SECONDS,
    STIM_LATENCY_S,
    SUB_BAND_HIGH_HZ,
    SUB_BANDS_HZ,
    TRIAL_SECONDS,
    TRIALS_PER_CANDIDATE,
)
from src.FBCCA2 import fbcca_realtime_features, jfpm_scores
from piano_compare_data import PianoCompareRecorder

CAPTURE_INTERVAL_MS = 100
DATA_WAIT_TIMEOUT_S = 3.0


def _now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


class CalibrationWorker(QtCore.QThread):
    """在后台用与采集相同的 FBCCA 设置给一段 3 s 数据打分。"""

    result_ready = QtCore.pyqtSignal(object)

    def __init__(self, data, channels, frequencies, sample_rate,
                 phases_rad=None, latency_seconds=0.0, num_harms=None,
                 parent=None):
        super().__init__(parent)
        self.data = np.array(data, copy=True)
        self.channels = list(channels)
        self.frequencies = list(frequencies)
        self.sample_rate = float(sample_rate)
        self.phases_rad = None if phases_rad is None else np.asarray(
            phases_rad, dtype=float)
        self.latency_seconds = float(latency_seconds or 0.0)
        self.num_harms = int(num_harms) if num_harms else NUM_HARMONICS

    def run(self):
        try:
            selected = self.data[self.channels, :]
            if self.phases_rad is not None and len(self.phases_rad) == len(self.frequencies):
                index, fused = jfpm_scores(
                    selected, self.frequencies, self.sample_rate,
                    self.phases_rad, num_harms=self.num_harms,
                    num_fbs=NUM_FILTERBANKS,
                    sub_bands_hz=SUB_BANDS_HZ,
                    latency_seconds=self.latency_seconds)
            else:
                index, fused, _ = fbcca_realtime_features(
                    selected, self.frequencies, self.sample_rate,
                    num_harms=self.num_harms, num_fbs=NUM_FILTERBANKS,
                    sub_bands_hz=SUB_BANDS_HZ)
            self.result_ready.emit({
                "index": int(index),
                "scores": np.asarray(fused, dtype=float).tolist(),
            })
        except Exception as error:  # noqa: BLE001 - 线程里必须兜住
            logging.exception("校准打分失败")
            self.result_ready.emit({"error": str(error)})


def load_latest_result(directory=None):
    """返回最近一次完成（7 槽全锁定）的校准结果；没有就返回 None。"""
    folder = (Path(directory) if directory
              else Path(__file__).resolve().parent / DATA_DIR)
    if not folder.is_dir():
        return None
    # 校准结果写在 <session_id>/piano_*.json 子目录里，必须递归找，
    # 只扫顶层永远找不到，采集也就永远沿用 config 的频率表。
    candidates = sorted(folder.rglob("*.json"),
                        key=lambda item: item.stat().st_mtime, reverse=True)
    for item in candidates:
        try:
            payload = json.loads(item.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("locked_count") != len(SLOT_ORDER):
            continue
        if any(value is None for value in payload.get("frequencies_hz") or []):
            continue
        payload["result_path"] = str(item)
        return payload
    return None


class PianoCalibrationController(QtCore.QObject):
    """独立的校准状态机。"""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.recorder = None
        self.session_id = None
        self.phase = "idle"          # idle / select / accept / done
        self.fixed = [None] * len(SLOT_ORDER)
        self.lock_hits = {}   # 槽位 → 锁定时的命中次数（3=一次没失手，2=多数表决边缘）
        self.pool = []
        self.current = None
        self.slot = None
        self.current_trials = []
        self.tried = 0
        self.trials = []             # 全部试次（含失败候选）
        self.rejected = []
        self.accept_plan = []
        self.accept_results = []
        self.locked_note = None   # 已锁槽位的裕度摘要，后续预览不清掉
        self.last_accept_line = None  # 验收阶段最近一次结果（带裕度）
        self.worker = None
        self.busy = False
        self.paused = False
        self.pause_reason = ""
        self.stim_start_index = None
        self.stall_since = None
        self.last_write_index = None
        self.result_path = None
        self.on_finished = None
        self._last_capture_index = None
        # 记录用的谐波数：JFPM 打开时与采集端一致，否则用本模块默认值。
        self.num_harms = NUM_HARMONICS
        try:
            import config as _acq_config
            if getattr(_acq_config, "PIANO_USE_JFPM_DECODER", False):
                self.num_harms = int(
                    getattr(_acq_config, "PIANO_JFPM_NUM_HARMONICS",
                            NUM_HARMONICS))
        except Exception:  # noqa: BLE001
            logging.exception("读取采集端谐波数失败，沿用默认值")

        self.trial_timer = QTimer(self)
        self.trial_timer.setSingleShot(True)
        self.trial_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.trial_timer.timeout.connect(self._on_stimulus_end)

        self.capture_timer = QTimer(self)
        self.capture_timer.setInterval(CAPTURE_INTERVAL_MS)
        self.capture_timer.timeout.connect(self.capture_samples)

    # ------------------------------------------------------------ 对外接口
    @property
    def active(self) -> bool:
        return self.phase in ("select", "accept")

    def start(self):
        """首次空格：建记录器、排候选、开始第一个试次。"""
        if self.recorder is not None:
            self.request_trial()
            return
        app = self.app
        if app.serial_thread is None or not app.serial_thread.isRunning():
            self._status("串口未就绪，无法开始校准")
            return
        self.session_id = "calib_" + _now_tag()
        start_index = app.serial_thread.get_write_index()
        self._last_capture_index = start_index
        self.recorder = PianoCompareRecorder(
            Path(__file__).resolve().parent / DATA_DIR,
            self.session_id, app.paradigm, start_index,
            {
                "purpose": "frequency-calibration",
                "config_source": "config_calib.py",
                "freq_pool": list(FREQ_POOL),
                "placeholder_freqs": list(PLACEHOLDER_FREQS),
                "min_spacing_hz": MIN_SPACING_HZ,
                "alpha_band_hz": list(ALPHA_BAND_HZ),
                "trials_per_candidate": TRIALS_PER_CANDIDATE,
                "extra_trials": EXTRA_TRIALS,
                "min_hits": MIN_HITS,
                "margin_majority": MARGIN_MAJORITY,
                "margin_lock": MARGIN_LOCK,
                "margin_extra": MARGIN_EXTRA,
                "accept_per_key": ACCEPT_PER_KEY,
                "lock_min_acc": LOCK_MIN_ACC,
                "trial_seconds": TRIAL_SECONDS,
                "stim_latency_seconds": STIM_LATENCY_S,
                "sample_rate": SAMPLE_RATE_HZ,
                "bandpass_hz": list(BANDPASS_HZ),
                "sub_bands_hz": [list(band) for band in SUB_BANDS_HZ],
                "num_harms": self.num_harms,
                "num_fbs": NUM_FILTERBANKS,
                "stimulus_size_scale": CIRCLES_SIZE_SCALE,
                "eeg": "50 Hz notch + {:.1f}-{:.1f} Hz bandpass (from serial thread)".format(
                    BANDPASS_HZ[0], BANDPASS_HZ[1]),
                "eeg_raw": "unfiltered float32 -> float64 volts",
            },
        )
        self.recorder.add_event("calibration_start", start_index,
                                session_id=self.session_id)
        self.capture_timer.start()
        self.phase = "select"
        self.tried = 0
        self.pool = self._build_pool()
        self._advance_candidate(first=True)

    def request_trial(self):
        """空格：继续下一个试次（选中/验收通用）。"""
        if self.paused:
            self.paused = False
            self._status("已恢复，按空格继续")
            return
        if self.phase == "done":
            self._status("校准已完成；按空格重看结果")
            return
        if self.busy or self.trial_timer.isActive():
            return
        if self.phase == "select" and self.current is None:
            self._advance_candidate(first=True)
            return
        self._begin_trial()

    # ------------------------------------------------------------ 候选管理
    def _allowed(self, freq: float, slot: int) -> bool:
        if not LOW_CUTOFF_HZ <= freq <= HIGH_CUTOFF_HZ:
            return False
        if 2.0 * freq > SUB_BAND_HIGH_HZ + 0.5:
            return False
        if ALPHA_BAND_HZ[0] <= freq <= ALPHA_BAND_HZ[1]:
            return False
        # 只挡工频族前 4 个（50 / 25 / 16.67 / 12.5）：参考只用 1f/2f、带通 40 Hz，
        # 更高次倒数谐波实测没有预测力（7.111 距 50/7 仅 0.032，却是最好的键）。
        for k in range(1, 5):
            if abs(freq - 50.0 / k) < LINE_GUARD_HZ:
                return False
        for index, locked in enumerate(self.fixed):
            if index == slot or locked is None:
                continue
            if abs(freq - locked) < MIN_SPACING_HZ:
                return False
        return True

    def _build_pool(self) -> list[float]:
        ordered = sorted(FREQ_POOL, key=lambda f: (abs(f - 9.5), f))
        return [float(f) for f in ordered]

    def composition(self) -> list[float]:
        """当前 7 个槽位实际要闪的频率。

        候选频率可能恰好等于某个占位频率（如候选 9.231 与占位第 3 键相同），
        两个键同频闪烁会让参考矩阵完全一样、两个分数精确相等（裕度 0），
        既污染判定又白白浪费试次；这里把冲突的占位换成池内最近的合法频率。
        """
        freqs = []
        pinned = set()
        for index in range(len(SLOT_ORDER)):
            locked = self.fixed[index]
            if locked is not None:
                freqs.append(float(locked))
                pinned.add(index)
            elif index == self.slot and self.current is not None:
                freqs.append(float(self.current))
                pinned.add(index)
            else:
                freqs.append(float(PLACEHOLDER_FREQS[index]))
        return self._avoid_duplicates(freqs, pinned)

    def _avoid_duplicates(self, freqs, pinned) -> list[float]:
        """未定槽位的占位频率不许和任何槽位\撞车，也不许挤到 MIN_SPACING_HZ 以内。"""
        result = list(freqs)
        for index in range(len(result)):
            if index in pinned:
                continue
            for other in range(len(result)):
                if other == index:
                    continue
                if abs(result[index] - result[other]) < MIN_SPACING_HZ:
                    replacement = self._replacement_for(index, result)
                    if replacement is None:
                        logging.warning(
                            "校准占位与槽位 %d 同频 %.3f Hz，且池内无可用替代；"
                            "本试次裕度判定不可靠", index, result[index])
                    else:
                        result[index] = replacement
                    break
        rounded = [round(value, 6) for value in result]
        if len(set(rounded)) != len(rounded):
            logging.warning("校准组合仍有同频槽位（%s）；该试次裕度不可用", result)
        return result

    def _replacement_for(self, index, values):
        """给占位槽找一个不与任何槽位冲突的合法频率（优先间隔大的）。"""
        fallback = None
        for freq in FREQ_POOL:
            if abs(freq - values[index]) < 1e-9:
                continue
            if not self._allowed(freq, index):
                continue
            gaps = [abs(freq - value) for other, value in enumerate(values)
                    if other != index]
            if not gaps:
                return float(freq)
            if min(gaps) >= PREFERRED_SPACING_HZ:
                return float(freq)
            if min(gaps) >= MIN_SPACING_HZ and fallback is None:
                fallback = float(freq)
        return fallback

    def _next_free_slot(self):
        for slot in SLOT_ORDER:
            if self.fixed[slot] is None:
                return slot
        return None

    def _advance_candidate(self, first: bool = False):
        """给下一个空槽位取一个候选；没有可用候选就停。"""
        self.slot = self._next_free_slot()
        if self.slot is None:
            self._start_acceptance()
            return
        self.current_trials = []
        self.tried = 0
        self.current = None
        # 每个槽位重新从全池挑：某个频率在 A 槽被淘汰，不代表它在 B 槽也不行，
        # 之前全局消耗池子会导致"9 个候选试完就池空退出"。
        self.pool = [float(f) for f in self._build_pool()
                     if self._allowed(float(f), self.slot)]
        self._pick_candidate(first)

    def _gap_to_locked(self, freq: float, slot: int) -> float:
        """候选与已锁频率之间最小的间隔；没有已锁频率时返回无穷大。"""
        gaps = [abs(float(freq) - float(value))
                for index, value in enumerate(self.fixed)
                if value is not None and index != slot]
        return min(gaps) if gaps else float("inf")

    def _remaining(self) -> tuple[int, int]:
        """(本槽位合法候选总数, 还没试过的个数)，给界面显示用。"""
        if self.slot is None:
            return 0, 0
        legal = [f for f in self._build_pool() if self._allowed(f, self.slot)]
        left = [f for f in self.pool if self._allowed(f, self.slot)]
        return len(legal), len(left)

    def _pick_candidate(self, first: bool = False):
        legal = [float(f) for f in self.pool if self._allowed(f, self.slot)]
        self.pool = [f for f in self.pool if f in legal]
        # 尽量不让两个挨得近的频率同时进 7 表：先挑与已锁频率间隔够大的，
        # 都够不上 PREFERRED_SPACING_HZ 时再退到只满足 MIN_SPACING_HZ 的。
        preferred = [f for f in legal
                     if self._gap_to_locked(f, self.slot) >= PREFERRED_SPACING_HZ]
        for freq in (preferred or legal):
            self.current = freq
            self.pool.remove(freq)
            self.tried += 1
            self._apply_composition()
            self._preview_target()
            total, left = self._remaining()
            self._status("槽位 {}（第 {} 键）候选 {:.3f} Hz（粉色键）· 本槽位还剩 {} 个"
                         "——按空格开始".format(
                             self.slot + 1, self.slot + 1, freq, left))
            return
        # 池子耗尽
        missing = [i + 1 for i, v in enumerate(self.fixed) if v is None]
        self._status("候选池耗尽（已锁 {}/7），仍缺槽位：{}；请放宽约束或人工指定".format(
            sum(1 for v in self.fixed if v is not None), missing))
        self.phase = "done"
        self.finish("pool_exhausted")

    # ------------------------------------------------------------ 试次
    def _apply_composition(self):
        refresh = getattr(self.app, "_apply_calibration_composition", None)
        if callable(refresh):
            # 校准窗口负责把 7 个槽位同步到刺激后端与钢琴键
            refresh()
            return
        freqs = self.composition()
        piano = getattr(self.app, "piano", None)
        if piano is None:
            return
        for position, key in enumerate(piano.keys):
            if position < len(freqs):
                key.frequency_hz = float(freqs[position])
        piano.comparison_target_index = self.slot

    def _preview_target(self):
        """把当前候选/待测键的粉色高亮同步到钢琴并立刻重绘。

        刺激还没开始（要等空格），但指向必须先在屏幕上出现，
        否则被试不知道要盯哪一个。
        """
        piano = getattr(self.app, "piano", None)
        if piano is None:
            return
        try:
            piano.comparison_target_index = self.slot
            total, left = self._remaining()
            piano.calibration_status_text = (
                "槽位 {}（第 {} 键）候选 {:.3f} Hz · 本槽位还剩 {} 个"
                " · 已锁 {}/7 — 按空格开始".format(
                    (self.slot or 0) + 1, (self.slot or 0) + 1,
                    float(self.current or 0.0), left,
                    sum(1 for v in self.fixed if v is not None)))
            piano.calibration_result_text = self.locked_note
            piano.calibration_result_ok = True if self.locked_note else None
            update = getattr(piano, "update_frame", None)
            if callable(update):
                update()
            piano.update()
        except Exception:  # noqa: BLE001
            logging.exception("同步粉色高亮失败")

    def _show_result(self, freq, record_hit, predicted, margin, trial_no, hits):
        """把本试次的判定结果推到钢琴屏幕上，被试和主试都能看见。"""
        piano = getattr(self.app, "piano", None)
        if piano is None:
            return
        if self.phase == "accept":
            total = len(self.accept_plan)
            line = (
                "验收 第 {}/{} 次：试 {:.3f} Hz → 判 {:.3f} Hz {} · 裕度 {:.3f}"
                " · 累计 {}/{}".format(
                    trial_no, total, float(freq), float(predicted),
                    "✓" if record_hit else "✗", float(margin), hits, trial_no))
            self.last_accept_line = line
        else:
            line = "第 {} 次：试 {:.3f} Hz → 判 {:.3f} Hz {} · 裕度 {:.3f}（{}/{}）".format(
                trial_no, float(freq), float(predicted),
                "✓" if record_hit else "✗", float(margin), hits,
                max(TRIALS_PER_CANDIDATE, trial_no))
        piano.calibration_result_text = line
        piano.calibration_result_ok = bool(record_hit)
        try:
            update = getattr(piano, "update_frame", None)
            if callable(update):
                update()
            piano.update()
        except Exception:  # noqa: BLE001
            logging.exception("刷新校准结果文字失败")

    def _preview_accept(self, trial_no: int, total: int):
        """验收阶段：只高亮目标、不自闪，等空格再闪一个试次。"""
        if trial_no > total:
            self._finish_acceptance()
            return
        self.slot = self.accept_plan[trial_no - 1]
        self.current = self.fixed[self.slot]
        self._apply_composition()
        piano = getattr(self.app, "piano", None)
        if piano is not None:
            try:
                piano.comparison_target_index = self.slot
                piano.calibration_status_text = (
                    "总验收 第 {}/{} 次：槽位 {}（{:.3f} Hz）已 {}/{}，达标线 {:.0%}"
                    " — 按空格开始".format(
                        trial_no, total, self.slot + 1, float(self.current),
                        trial_no - 1, total, LOCK_MIN_ACC))
                last = getattr(self, "last_accept_line", None)
                piano.calibration_result_text = last or self.locked_note
                piano.calibration_result_ok = True if (last or self.locked_note) else None
                update = getattr(piano, "update_frame", None)
                if callable(update):
                    update()
                piano.update()
            except Exception:  # noqa: BLE001
                logging.exception("同步验收高亮失败")
        self._status(
            "总验收 第 {}/{} 次：槽位 {}（{:.3f} Hz）——按空格开始".format(
                trial_no, total, self.slot + 1, float(self.current)))

    def _begin_trial(self):
        app = self.app
        if app.serial_thread is None or not app.serial_thread.isRunning():
            self.pause("串口未运行")
            return
        self._apply_composition()
        self.busy = True
        self.stim_start_index = int(app.serial_thread.get_write_index())
        piano = getattr(app, "piano", None)
        if piano is not None:
            piano.start_hosted_stimulation()
        self.recorder.add_event(
            "trial_start", self.stim_start_index,
            phase=self.phase, slot=self.slot,
            candidate_hz=self.current,
            composition_hz=self.composition(),
            accept_index=len(self.accept_results),
        )
        piano = getattr(app, "piano", None)
        if piano is not None:
            piano.calibration_status_text = (
                "刺激中：槽位 {}（第 {} 键）候选 {:.3f} Hz，请注视".format(
                    (self.slot or 0) + 1, (self.slot or 0) + 1,
                    self.current or 0.0))
        self._status("刺激中：槽位 {}，候选 {:.3f} Hz，请注视".format(
            (self.slot or 0) + 1, self.current or 0.0))
        self.trial_timer.start(int(round((TRIAL_SECONDS + STIM_LATENCY_S) * 1000)))

    def _on_stimulus_end(self):
        piano = getattr(self.app, "piano", None)
        if piano is not None:
            try:
                piano.stop_hosted_stimulation()
            except Exception:  # noqa: BLE001
                logging.exception("停止刺激失败")
        self._wait_for_data()

    def _wait_for_data(self, started_at=None):
        app = self.app
        if app.serial_thread is None or not app.serial_thread.isRunning():
            self._finish_trial_failed("串口中断")
            return
        need = int(round((STIM_LATENCY_S + TRIAL_SECONDS) * float(app.orgFs)))
        write_index = int(app.serial_thread.get_write_index())
        if write_index - int(self.stim_start_index) < need:
            if started_at is None:
                started_at = time.monotonic()
            if time.monotonic() - started_at > DATA_WAIT_TIMEOUT_S:
                self._finish_trial_failed("等数据超时")
                return
            QTimer.singleShot(50, lambda: self._wait_for_data(started_at))
            return
        self._evaluate()

    def _evaluate(self):
        app = self.app
        try:
            offset = int(round(STIM_LATENCY_S * float(app.orgFs)))
            start = int(self.stim_start_index) + offset
            count = int(round(TRIAL_SECONDS * float(app.orgFs)))
            data = app.serial_thread.get_data_range(start, count)
            phases = None
            key_phr = getattr(app, "key_phr", None)
            if key_phr and getattr(app, "piano_decode_jfpm", False):
                phases = [float(value) * math.pi for value in key_phr[0]]
            # 相位敏感解码必须和采集端用同一个谐波数，所以按需从采集的
            # config 里取（校准模块本身不 import config）。
            jfpm_harms = NUM_HARMONICS
            if phases is not None:
                try:
                    from config import PIANO_JFPM_NUM_HARMONICS
                except Exception:  # noqa: BLE001
                    logging.exception("读取 PIANO_JFPM_NUM_HARMONICS 失败，用 %s", NUM_HARMONICS)
                else:
                    jfpm_harms = int(PIANO_JFPM_NUM_HARMONICS)
            self.worker = CalibrationWorker(
                data, app._channel, self.composition(), app.orgFs,
                phases_rad=phases,
                latency_seconds=float(getattr(
                    app, "piano_jfpm_latency_seconds", 0.0)),
                num_harms=jfpm_harms,
                parent=self)
            self.worker.result_ready.connect(self._on_result)
            self.worker.finished.connect(self.worker.deleteLater)
            self.worker.start()
        except Exception as error:  # noqa: BLE001
            logging.exception("读取校准窗口失败")
            self._finish_trial_failed("读窗口失败：{}".format(error))

    def _on_result(self, payload):
        self.worker = None
        if "error" in payload:
            self._finish_trial_failed("打分失败：{}".format(payload["error"]))
            return
        scores = np.asarray(payload["scores"], dtype=float)
        index = int(payload["index"])
        order = np.argsort(scores)[::-1]
        top, second = order[0], order[1]
        margin = float(scores[top] - scores[second])
        freq = float(self.current) if self.phase == "select" else None
        if self.phase == "select":
            hit = abs(float(self.composition()[self.slot]) - self.composition()[index]) < 1e-9
        else:
            hit = int(index) == int(self.slot)
        if self.phase == "select":
            shown = float(freq) if freq is not None else float(
                self.composition()[self.slot])
            hits = sum(1 for item in self.current_trials if item["hit"]) + int(hit)
            trial_no = len(self.current_trials) + 1
        else:
            shown = float(self.composition()[self.slot])
            hits = sum(1 for item in self.accept_results if item["hit"]) + int(hit)
            trial_no = len(self.accept_results) + 1
        self._show_result(shown, record_hit=bool(hit), predicted=float(
            self.composition()[index]), margin=margin,
            trial_no=trial_no, hits=hits)
        record = {
            "phase": self.phase,
            "slot": self.slot,
            "frequency_hz": freq,
            "composition_hz": self.composition(),
            "predicted_index": index,
            "predicted_hz": float(self.composition()[index]),
            "hit": bool(hit),
            "margin": margin,
            "scores": [float(v) for v in scores],
            "sample_index": int(self.stim_start_index),
        }
        self.trials.append(record)
        self.recorder.add_event(
            "trial_result", int(self.stim_start_index),
            phase=self.phase, slot=self.slot,
            frequency_hz=freq, hit=bool(hit), margin=margin,
            predicted_index=index,
            predicted_hz=record["predicted_hz"],
            composition_hz=list(record["composition_hz"]),
            scores=record["scores"],
        )
        self.busy = False
        if self.phase == "select":
            self.current_trials.append(record)
            self._decide()
        else:
            self.accept_results.append(record)
            self._on_accept_trial()

    def _finish_trial_failed(self, reason):
        self.busy = False
        self.recorder.add_event("trial_failed", int(self.stim_start_index or 0),
                                reason=str(reason), slot=self.slot)
        self._status("试次作废：{}；按空格重试".format(reason))
        self.paused = True

    # ------------------------------------------------------------ 判定
    @staticmethod
    def judge(trials):
        """纯判定：3 次里命中 >=MIN_HITS 且命中平均裕度够门槛就锁，否则换候选。

        多数表决替代原来的"两次全中且两次裕度都过线"：单次命中约 0.85、
        命中且裕度过线约 0.69，旧规则单候选通过率只有 0.67（实测 210 试次
        模拟），候选池会在填满 7 槽前用光；改 2/3 + 平均裕度 0.05 后通过率
        0.84，七槽全锁概率从 69% 提到约 99%。
        """
        n = len(trials)
        if n < TRIALS_PER_CANDIDATE:
            return "extra"
        hits = [t for t in trials if t["hit"]]
        if len(hits) >= MIN_HITS and float(np.mean(
                [t["margin"] for t in hits])) >= MARGIN_MAJORITY:
            return "lock"
        return "reject"

    def _decide(self):
        verdict = self.judge(self.current_trials)
        if verdict == "lock":
            self._lock()
        elif verdict == "extra":
            self._status("边界：{} 次，补测第 {} 次——按空格开始".format(
                len(self.current_trials), len(self.current_trials) + 1))
        else:
            self._reject()

    def _lock(self):
        freq = float(self.current)
        self.lock_hits[self.slot] = sum(
            1 for item in self.current_trials if item["hit"])
        self.fixed[self.slot] = freq
        self.recorder.add_event(
            "candidate_locked", int(self.stim_start_index or 0),
            slot=self.slot, frequency_hz=freq,
            trials=len(self.current_trials))
        hits = [item for item in self.current_trials if item["hit"]]
        basis = "{}/{} 中，裕度 {}（命中平均 {:.3f} ≥ {:.3f}）".format(
            len(hits), len(self.current_trials),
            " / ".join("{:.3f}".format(float(item["margin"])) for item in hits),
            float(np.mean([float(item["margin"]) for item in hits]))
            if hits else 0.0, MARGIN_MAJORITY)
        self.locked_note = "✓ 槽位 {} 已锁 {:.3f} Hz · 裕度 {}".format(
            self.slot + 1, freq, basis)
        self._status("锁定槽位 {}：{:.3f} Hz（{}）".format(
            self.slot + 1, freq, basis))
        self.current = None
        self.current_trials = []
        self._advance_candidate()

    def _reject(self):
        freq = float(self.current)
        self.rejected.append({
            "slot": self.slot, "frequency_hz": freq,
            "trials": list(self.current_trials),
        })
        if KEEP_REJECTED:
            self.recorder.add_event(
                "candidate_rejected", int(self.stim_start_index or 0),
                slot=self.slot, frequency_hz=freq,
                trials=self.current_trials)
        total, left = self._remaining()
        self._status("淘汰 {:.3f} Hz（{}）；本槽位还剩 {} 个候选".format(
            freq, "未稳定" if not self.current_trials else "未达门槛", left))
        self.current = None
        self.current_trials = []
        if self.tried >= MAX_CANDIDATES:
            self._status("槽位 {} 已试满 {} 个候选仍不稳，暂停".format(
                (self.slot or 0) + 1, MAX_CANDIDATES))
            self.phase = "done"
            self.finish("max_candidates")
            return
        self._pick_candidate()

    # ------------------------------------------------------------ 总验收
    def _start_acceptance(self):
        self.phase = "accept"
        self.accept_results = []
        self.last_accept_line = None
        plan = []
        for slot in SLOT_ORDER:
            plan.extend([slot] * ACCEPT_PER_KEY)
        rng = np.random.default_rng(20261210)
        rng.shuffle(plan)
        self.accept_plan = plan
        self._status("7 键已定：{}；开始总验收 {} 次".format(
            ["{:.2f}".format(v) for v in self.fixed], len(plan)))
        self.recorder.add_event(
            "acceptance_start", int(self.stim_start_index or 0),
            fixed_hz=self.fixed, trials=len(plan))
        self._preview_accept(len(self.accept_results) + 1, len(plan))

    def _on_accept_trial(self):
        done = len(self.accept_results)
        if done >= len(self.accept_plan):
            self._finish_acceptance()
            return
        self._preview_accept(done + 1, len(self.accept_plan))

    def _finish_acceptance(self):
        per_key = {}
        for slot in SLOT_ORDER:
            rows = [r for r in self.accept_results if r["slot"] == slot]
            if rows:
                per_key[slot] = sum(1 for r in rows if r["hit"]) / len(rows)
        overall = sum(1 for r in self.accept_results if r["hit"]) / max(
            1, len(self.accept_results))
        self.recorder.add_event(
            "acceptance_result", int(self.stim_start_index or 0),
            overall_accuracy=overall, per_key=per_key,
            fixed_hz=self.fixed, passed=overall >= LOCK_MIN_ACC)
        if overall >= LOCK_MIN_ACC:
            self.phase = "done"
            self._status("验收通过：总体 {:.1%}；定表 {}".format(
                overall, ["{:.3f}".format(v) for v in self.fixed]))
            self.finish("accepted")
            return
        worst = min(per_key, key=lambda slot: (per_key[slot], self.lock_hits.get(slot, 3)))
        self._status("验收 {:.1%} 未达 {:.0%}，换掉最弱槽位 {}（{:.3f} Hz）再验".format(
            overall, LOCK_MIN_ACC, worst + 1, self.fixed[worst]))
        self.fixed[worst] = None
        self.lock_hits.pop(worst, None)
        self.slot = worst
        self.current = None
        self.last_accept_line = None
        self.current_trials = []
        self.tried = 0
        self.phase = "select"
        self._pick_candidate()

    # ------------------------------------------------------------ 数据落盘
    def capture_samples(self):
        app = self.app
        if self.recorder is None or app.serial_thread is None:
            return
        if not app.serial_thread.isRunning():
            if PAUSE_ON_ANOMALY:
                self.pause("串口断开")
            return
        end_index = int(app.serial_thread.get_write_index())
        if self.last_write_index is not None and end_index == self.last_write_index:
            if self.stall_since is None:
                self.stall_since = time.monotonic()
            elif (PAUSE_ON_ANOMALY and not self.paused and
                  time.monotonic() - self.stall_since > STALL_PAUSE_SECONDS):
                self.pause("数据流停走 >{:.0f}s".format(STALL_PAUSE_SECONDS))
            return
        self.stall_since = None
        self.last_write_index = end_index
        count = end_index - self._last_capture_index
        if count <= 0:
            return
        try:
            raw = app.serial_thread.get_raw_data_range(self._last_capture_index, count)
            filtered = app.serial_thread.get_data_range(self._last_capture_index, count)
            self.recorder.append_samples(
                self._last_capture_index,
                raw[app._channel, :], filtered[app._channel, :])
            self._last_capture_index = end_index
        except Exception:  # noqa: BLE001
            logging.exception("校准数据追加失败")

    def _build_pool(self) -> list[float]:
        ordered = sorted(FREQ_POOL, key=lambda f: (abs(f - 9.5), f))
        return [float(f) for f in ordered]

    def composition(self) -> list[float]:
        """当前 7 个槽位实际要闪的频率。

        候选频率可能恰好等于某个占位频率（如候选 9.231 与占位第 3 键相同），
        两个键同频闪烁会让参考矩阵完全一样、两个分数精确相等（裕度 0），
        既污染判定又白白浪费试次；这里把冲突的占位换成池内最近的合法频率。
        """
        freqs = []
        pinned = set()
        for index in range(len(SLOT_ORDER)):
            locked = self.fixed[index]
            if locked is not None:
                freqs.append(float(locked))
                pinned.add(index)
            elif index == self.slot and self.current is not None:
                freqs.append(float(self.current))
                pinned.add(index)
            else:
                freqs.append(float(PLACEHOLDER_FREQS[index]))
        return self._avoid_duplicates(freqs, pinned)

    def _avoid_duplicates(self, freqs, pinned) -> list[float]:
        """未定槽位的占位频率不许和任何槽位\撞车，也不许挤到 MIN_SPACING_HZ 以内。"""
        result = list(freqs)
        for index in range(len(result)):
            if index in pinned:
                continue
            for other in range(len(result)):
                if other == index:
                    continue
                if abs(result[index] - result[other]) < MIN_SPACING_HZ:
                    replacement = self._replacement_for(index, result)
                    if replacement is None:
                        logging.warning(
                            "校准占位与槽位 %d 同频 %.3f Hz，且池内无可用替代；"
                            "本试次裕度判定不可靠", index, result[index])
                    else:
                        result[index] = replacement
                    break
        rounded = [round(value, 6) for value in result]
        if len(set(rounded)) != len(rounded):
            logging.warning("校准组合仍有同频槽位（%s）；该试次裕度不可用", result)
        return result

    def _replacement_for(self, index, values):
        """给占位槽找一个不与任何槽位冲突的合法频率（优先间隔大的）。"""
        fallback = None
        for freq in FREQ_POOL:
            if abs(freq - values[index]) < 1e-9:
                continue
            if not self._allowed(freq, index):
                continue
            gaps = [abs(freq - value) for other, value in enumerate(values)
                    if other != index]
            if not gaps:
                return float(freq)
            if min(gaps) >= PREFERRED_SPACING_HZ:
                return float(freq)
            if min(gaps) >= MIN_SPACING_HZ and fallback is None:
                fallback = float(freq)
        return fallback

    def _next_free_slot(self):
        for slot in SLOT_ORDER:
            if self.fixed[slot] is None:
                return slot
        return None

    def _advance_candidate(self, first: bool = False):
        """给下一个空槽位取一个候选；没有可用候选就停。"""
        self.slot = self._next_free_slot()
        if self.slot is None:
            self._start_acceptance()
            return
        self.current_trials = []
        self.tried = 0
        self.current = None
        # 每个槽位重新从全池挑：某个频率在 A 槽被淘汰，不代表它在 B 槽也不行，
        # 之前全局消耗池子会导致"9 个候选试完就池空退出"。
        self.pool = [float(f) for f in self._build_pool()
                     if self._allowed(float(f), self.slot)]
        self._pick_candidate(first)

    def _gap_to_locked(self, freq: float, slot: int) -> float:
        """候选与已锁频率之间最小的间隔；没有已锁频率时返回无穷大。"""
        gaps = [abs(float(freq) - float(value))
                for index, value in enumerate(self.fixed)
                if value is not None and index != slot]
        return min(gaps) if gaps else float("inf")

    def _remaining(self) -> tuple[int, int]:
        """(本槽位合法候选总数, 还没试过的个数)，给界面显示用。"""
        if self.slot is None:
            return 0, 0
        legal = [f for f in self._build_pool() if self._allowed(f, self.slot)]
        left = [f for f in self.pool if self._allowed(f, self.slot)]
        return len(legal), len(left)

    def _pick_candidate(self, first: bool = False):
        legal = [float(f) for f in self.pool if self._allowed(f, self.slot)]
        self.pool = [f for f in self.pool if f in legal]
        # 尽量不让两个挨得近的频率同时进 7 表：先挑与已锁频率间隔够大的，
        # 都够不上 PREFERRED_SPACING_HZ 时再退到只满足 MIN_SPACING_HZ 的。
        preferred = [f for f in legal
                     if self._gap_to_locked(f, self.slot) >= PREFERRED_SPACING_HZ]
        for freq in (preferred or legal):
            self.current = freq
            self.pool.remove(freq)
            self.tried += 1
            self._apply_composition()
            self._preview_target()
            total, left = self._remaining()
            self._status("槽位 {}（第 {} 键）候选 {:.3f} Hz（粉色键）· 本槽位还剩 {} 个"
                         "——按空格开始".format(
                             self.slot + 1, self.slot + 1, freq, left))
            return
        # 池子耗尽
        missing = [i + 1 for i, v in enumerate(self.fixed) if v is None]
        self._status("候选池耗尽（已锁 {}/7），仍缺槽位：{}；请放宽约束或人工指定".format(
            sum(1 for v in self.fixed if v is not None), missing))
        self.phase = "done"
        self.finish("pool_exhausted")

    # ------------------------------------------------------------ 试次
    def _apply_composition(self):
        refresh = getattr(self.app, "_apply_calibration_composition", None)
        if callable(refresh):
            # 校准窗口负责把 7 个槽位同步到刺激后端与钢琴键
            refresh()
            return
        freqs = self.composition()
        piano = getattr(self.app, "piano", None)
        if piano is None:
            return
        for position, key in enumerate(piano.keys):
            if position < len(freqs):
                key.frequency_hz = float(freqs[position])
        piano.comparison_target_index = self.slot

    def _preview_target(self):
        """把当前候选/待测键的粉色高亮同步到钢琴并立刻重绘。

        刺激还没开始（要等空格），但指向必须先在屏幕上出现，
        否则被试不知道要盯哪一个。
        """
        piano = getattr(self.app, "piano", None)
        if piano is None:
            return
        try:
            piano.comparison_target_index = self.slot
            total, left = self._remaining()
            piano.calibration_status_text = (
                "槽位 {}（第 {} 键）候选 {:.3f} Hz · 本槽位还剩 {} 个"
                " · 已锁 {}/7 — 按空格开始".format(
                    (self.slot or 0) + 1, (self.slot or 0) + 1,
                    float(self.current or 0.0), left,
                    sum(1 for v in self.fixed if v is not None)))
            piano.calibration_result_text = self.locked_note
            piano.calibration_result_ok = True if self.locked_note else None
            update = getattr(piano, "update_frame", None)
            if callable(update):
                update()
            piano.update()
        except Exception:  # noqa: BLE001
            logging.exception("同步粉色高亮失败")

    def _show_result(self, freq, record_hit, predicted, margin, trial_no, hits):
        """把本试次的判定结果推到钢琴屏幕上，被试和主试都能看见。"""
        piano = getattr(self.app, "piano", None)
        if piano is None:
            return
        if self.phase == "accept":
            total = len(self.accept_plan)
            line = (
                "验收 第 {}/{} 次：试 {:.3f} Hz → 判 {:.3f} Hz {} · 裕度 {:.3f}"
                " · 累计 {}/{}".format(
                    trial_no, total, float(freq), float(predicted),
                    "✓" if record_hit else "✗", float(margin), hits, trial_no))
            self.last_accept_line = line
        else:
            line = "第 {} 次：试 {:.3f} Hz → 判 {:.3f} Hz {} · 裕度 {:.3f}（{}/{}）".format(
                trial_no, float(freq), float(predicted),
                "✓" if record_hit else "✗", float(margin), hits,
                max(TRIALS_PER_CANDIDATE, trial_no))
        piano.calibration_result_text = line
        piano.calibration_result_ok = bool(record_hit)
        try:
            update = getattr(piano, "update_frame", None)
            if callable(update):
                update()
            piano.update()
        except Exception:  # noqa: BLE001
            logging.exception("刷新校准结果文字失败")

    def _preview_accept(self, trial_no: int, total: int):
        """验收阶段：只高亮目标、不自闪，等空格再闪一个试次。"""
        if trial_no > total:
            self._finish_acceptance()
            return
        self.slot = self.accept_plan[trial_no - 1]
        self.current = self.fixed[self.slot]
        self._apply_composition()
        piano = getattr(self.app, "piano", None)
        if piano is not None:
            try:
                piano.comparison_target_index = self.slot
                piano.calibration_status_text = (
                    "总验收 第 {}/{} 次：槽位 {}（{:.3f} Hz）已 {}/{}，达标线 {:.0%}"
                    " — 按空格开始".format(
                        trial_no, total, self.slot + 1, float(self.current),
                        trial_no - 1, total, LOCK_MIN_ACC))
                last = getattr(self, "last_accept_line", None)
                piano.calibration_result_text = last or self.locked_note
                piano.calibration_result_ok = True if (last or self.locked_note) else None
                update = getattr(piano, "update_frame", None)
                if callable(update):
                    update()
                piano.update()
            except Exception:  # noqa: BLE001
                logging.exception("同步验收高亮失败")
        self._status(
            "总验收 第 {}/{} 次：槽位 {}（{:.3f} Hz）——按空格开始".format(
                trial_no, total, self.slot + 1, float(self.current)))

    def _begin_trial(self):
        app = self.app
        if app.serial_thread is None or not app.serial_thread.isRunning():
            self.pause("串口未运行")
            return
        self._apply_composition()
        self.busy = True
        self.stim_start_index = int(app.serial_thread.get_write_index())
        piano = getattr(app, "piano", None)
        if piano is not None:
            piano.start_hosted_stimulation()
        self.recorder.add_event(
            "trial_start", self.stim_start_index,
            phase=self.phase, slot=self.slot,
            candidate_hz=self.current,
            composition_hz=self.composition(),
            accept_index=len(self.accept_results),
        )
        piano = getattr(app, "piano", None)
        if piano is not None:
            piano.calibration_status_text = (
                "刺激中：槽位 {}（第 {} 键）候选 {:.3f} Hz，请注视".format(
                    (self.slot or 0) + 1, (self.slot or 0) + 1,
                    self.current or 0.0))
        self._status("刺激中：槽位 {}，候选 {:.3f} Hz，请注视".format(
            (self.slot or 0) + 1, self.current or 0.0))
        self.trial_timer.start(int(round((TRIAL_SECONDS + STIM_LATENCY_S) * 1000)))

    def _on_stimulus_end(self):
        piano = getattr(self.app, "piano", None)
        if piano is not None:
            try:
                piano.stop_hosted_stimulation()
            except Exception:  # noqa: BLE001
                logging.exception("停止刺激失败")
        self._wait_for_data()

    def _wait_for_data(self, started_at=None):
        app = self.app
        if app.serial_thread is None or not app.serial_thread.isRunning():
            self._finish_trial_failed("串口中断")
            return
        need = int(round((STIM_LATENCY_S + TRIAL_SECONDS) * float(app.orgFs)))
        write_index = int(app.serial_thread.get_write_index())
        if write_index - int(self.stim_start_index) < need:
            if started_at is None:
                started_at = time.monotonic()
            if time.monotonic() - started_at > DATA_WAIT_TIMEOUT_S:
                self._finish_trial_failed("等数据超时")
                return
            QTimer.singleShot(50, lambda: self._wait_for_data(started_at))
            return
        self._evaluate()

    def _evaluate(self):
        app = self.app
        try:
            offset = int(round(STIM_LATENCY_S * float(app.orgFs)))
            start = int(self.stim_start_index) + offset
            count = int(round(TRIAL_SECONDS * float(app.orgFs)))
            data = app.serial_thread.get_data_range(start, count)
            phases = None
            key_phr = getattr(app, "key_phr", None)
            if key_phr and getattr(app, "piano_decode_jfpm", False):
                phases = [float(value) * math.pi for value in key_phr[0]]
            # 相位敏感解码必须和采集端用同一个谐波数，所以按需从采集的
            # config 里取（校准模块本身不 import config）。
            jfpm_harms = NUM_HARMONICS
            if phases is not None:
                try:
                    from config import PIANO_JFPM_NUM_HARMONICS
                except Exception:  # noqa: BLE001
                    logging.exception("读取 PIANO_JFPM_NUM_HARMONICS 失败，用 %s", NUM_HARMONICS)
                else:
                    jfpm_harms = int(PIANO_JFPM_NUM_HARMONICS)
            self.worker = CalibrationWorker(
                data, app._channel, self.composition(), app.orgFs,
                phases_rad=phases,
                latency_seconds=float(getattr(
                    app, "piano_jfpm_latency_seconds", 0.0)),
                num_harms=jfpm_harms,
                parent=self)
            self.worker.result_ready.connect(self._on_result)
            self.worker.finished.connect(self.worker.deleteLater)
            self.worker.start()
        except Exception as error:  # noqa: BLE001
            logging.exception("读取校准窗口失败")
            self._finish_trial_failed("读窗口失败：{}".format(error))

    def _on_result(self, payload):
        self.worker = None
        if "error" in payload:
            self._finish_trial_failed("打分失败：{}".format(payload["error"]))
            return
        scores = np.asarray(payload["scores"], dtype=float)
        index = int(payload["index"])
        order = np.argsort(scores)[::-1]
        top, second = order[0], order[1]
        margin = float(scores[top] - scores[second])
        freq = float(self.current) if self.phase == "select" else None
        if self.phase == "select":
            hit = abs(float(self.composition()[self.slot]) - self.composition()[index]) < 1e-9
        else:
            hit = int(index) == int(self.slot)
        if self.phase == "select":
            shown = float(freq) if freq is not None else float(
                self.composition()[self.slot])
            hits = sum(1 for item in self.current_trials if item["hit"]) + int(hit)
            trial_no = len(self.current_trials) + 1
        else:
            shown = float(self.composition()[self.slot])
            hits = sum(1 for item in self.accept_results if item["hit"]) + int(hit)
            trial_no = len(self.accept_results) + 1
        self._show_result(shown, record_hit=bool(hit), predicted=float(
            self.composition()[index]), margin=margin,
            trial_no=trial_no, hits=hits)
        record = {
            "phase": self.phase,
            "slot": self.slot,
            "frequency_hz": freq,
            "composition_hz": self.composition(),
            "predicted_index": index,
            "predicted_hz": float(self.composition()[index]),
            "hit": bool(hit),
            "margin": margin,
            "scores": [float(v) for v in scores],
            "sample_index": int(self.stim_start_index),
        }
        self.trials.append(record)
        self.recorder.add_event(
            "trial_result", int(self.stim_start_index),
            phase=self.phase, slot=self.slot,
            frequency_hz=freq, hit=bool(hit), margin=margin,
            predicted_index=index,
            predicted_hz=record["predicted_hz"],
            composition_hz=list(record["composition_hz"]),
            scores=record["scores"],
        )
        self.busy = False
        if self.phase == "select":
            self.current_trials.append(record)
            self._decide()
        else:
            self.accept_results.append(record)
            self._on_accept_trial()

    def _finish_trial_failed(self, reason):
        self.busy = False
        self.recorder.add_event("trial_failed", int(self.stim_start_index or 0),
                                reason=str(reason), slot=self.slot)
        self._status("试次作废：{}；按空格重试".format(reason))
        self.paused = True

    # ------------------------------------------------------------ 判定
    @staticmethod
    def judge(trials):
        """纯判定：3 次里命中 >=MIN_HITS 且命中平均裕度够门槛就锁，否则换候选。

        多数表决替代原来的"两次全中且两次裕度都过线"：单次命中约 0.85、
        命中且裕度过线约 0.69，旧规则单候选通过率只有 0.67（实测 210 试次
        模拟），候选池会在填满 7 槽前用光；改 2/3 + 平均裕度 0.05 后通过率
        0.84，七槽全锁概率从 69% 提到约 99%。
        """
        n = len(trials)
        if n < TRIALS_PER_CANDIDATE:
            return "extra"
        hits = [t for t in trials if t["hit"]]
        if len(hits) >= MIN_HITS and float(np.mean(
                [t["margin"] for t in hits])) >= MARGIN_MAJORITY:
            return "lock"
        return "reject"

    def _decide(self):
        verdict = self.judge(self.current_trials)
        if verdict == "lock":
            self._lock()
        elif verdict == "extra":
            self._status("边界：{} 次，补测第 {} 次——按空格开始".format(
                len(self.current_trials), len(self.current_trials) + 1))
        else:
            self._reject()

    def _lock(self):
        freq = float(self.current)
        self.lock_hits[self.slot] = sum(
            1 for item in self.current_trials if item["hit"])
        self.fixed[self.slot] = freq
        self.recorder.add_event(
            "candidate_locked", int(self.stim_start_index or 0),
            slot=self.slot, frequency_hz=freq,
            trials=len(self.current_trials))
        hits = [item for item in self.current_trials if item["hit"]]
        basis = "{}/{} 中，裕度 {}（命中平均 {:.3f} ≥ {:.3f}）".format(
            len(hits), len(self.current_trials),
            " / ".join("{:.3f}".format(float(item["margin"])) for item in hits),
            float(np.mean([float(item["margin"]) for item in hits]))
            if hits else 0.0, MARGIN_MAJORITY)
        self.locked_note = "✓ 槽位 {} 已锁 {:.3f} Hz · 裕度 {}".format(
            self.slot + 1, freq, basis)
        self._status("锁定槽位 {}：{:.3f} Hz（{}）".format(
            self.slot + 1, freq, basis))
        self.current = None
        self.current_trials = []
        self._advance_candidate()

    def _reject(self):
        freq = float(self.current)
        self.rejected.append({
            "slot": self.slot, "frequency_hz": freq,
            "trials": list(self.current_trials),
        })
        if KEEP_REJECTED:
            self.recorder.add_event(
                "candidate_rejected", int(self.stim_start_index or 0),
                slot=self.slot, frequency_hz=freq,
                trials=self.current_trials)
        total, left = self._remaining()
        self._status("淘汰 {:.3f} Hz（{}）；本槽位还剩 {} 个候选".format(
            freq, "未稳定" if not self.current_trials else "未达门槛", left))
        self.current = None
        self.current_trials = []
        if self.tried >= MAX_CANDIDATES:
            self._status("槽位 {} 已试满 {} 个候选仍不稳，暂停".format(
                (self.slot or 0) + 1, MAX_CANDIDATES))
            self.phase = "done"
            self.finish("max_candidates")
            return
        self._pick_candidate()

    # ------------------------------------------------------------ 总验收
    def _start_acceptance(self):
        self.phase = "accept"
        self.accept_results = []
        self.last_accept_line = None
        plan = []
        for slot in SLOT_ORDER:
            plan.extend([slot] * ACCEPT_PER_KEY)
        rng = np.random.default_rng(20261210)
        rng.shuffle(plan)
        self.accept_plan = plan
        self._status("7 键已定：{}；开始总验收 {} 次".format(
            ["{:.2f}".format(v) for v in self.fixed], len(plan)))
        self.recorder.add_event(
            "acceptance_start", int(self.stim_start_index or 0),
            fixed_hz=self.fixed, trials=len(plan))
        self._preview_accept(len(self.accept_results) + 1, len(plan))

    def _on_accept_trial(self):
        done = len(self.accept_results)
        if done >= len(self.accept_plan):
            self._finish_acceptance()
            return
        self._preview_accept(done + 1, len(self.accept_plan))

    def _finish_acceptance(self):
        per_key = {}
        for slot in SLOT_ORDER:
            rows = [r for r in self.accept_results if r["slot"] == slot]
            if rows:
                per_key[slot] = sum(1 for r in rows if r["hit"]) / len(rows)
        overall = sum(1 for r in self.accept_results if r["hit"]) / max(
            1, len(self.accept_results))
        self.recorder.add_event(
            "acceptance_result", int(self.stim_start_index or 0),
            overall_accuracy=overall, per_key=per_key,
            fixed_hz=self.fixed, passed=overall >= LOCK_MIN_ACC)
        if overall >= LOCK_MIN_ACC:
            self.phase = "done"
            self._status("验收通过：总体 {:.1%}；定表 {}".format(
                overall, ["{:.3f}".format(v) for v in self.fixed]))
            self.finish("accepted")
            return
        worst = min(per_key, key=lambda slot: (per_key[slot], self.lock_hits.get(slot, 3)))
        self._status("验收 {:.1%} 未达 {:.0%}，换掉最弱槽位 {}（{:.3f} Hz）再验".format(
            overall, LOCK_MIN_ACC, worst + 1, self.fixed[worst]))
        self.fixed[worst] = None
        self.lock_hits.pop(worst, None)
        self.slot = worst
        self.current = None
        self.last_accept_line = None
        self.current_trials = []
        self.tried = 0
        self.phase = "select"
        self._pick_candidate()

    # ------------------------------------------------------------ 数据落盘
    def capture_samples(self):
        app = self.app
        if self.recorder is None or app.serial_thread is None:
            return
        if not app.serial_thread.isRunning():
            if PAUSE_ON_ANOMALY:
                self.pause("串口断开")
            return
        end_index = int(app.serial_thread.get_write_index())
        if self.last_write_index is not None and end_index == self.last_write_index:
            if self.stall_since is None:
                self.stall_since = time.monotonic()
            elif (PAUSE_ON_ANOMALY and not self.paused and
                  time.monotonic() - self.stall_since > STALL_PAUSE_SECONDS):
                self.pause("数据流停走 >{:.0f}s".format(STALL_PAUSE_SECONDS))
            return
        self.stall_since = None
        self.last_write_index = end_index
        count = end_index - self._last_capture_index
        if count <= 0:
            return
        try:
            raw = app.serial_thread.get_raw_data_range(self._last_capture_index, count)
            filtered = app.serial_thread.get_data_range(self._last_capture_index, count)
            self.recorder.append_samples(
                self._last_capture_index,
                raw[app._channel, :], filtered[app._channel, :])
            self._last_capture_index = end_index
        except Exception:  # noqa: BLE001
            logging.exception("校准数据追加失败")

    def pause(self, reason: str):
        if not PAUSE_ON_ANOMALY:
            return
        self.paused = True
        self.busy = False
        self.trial_timer.stop()
        self.pause_reason = str(reason)
        self._status("已暂停：{}；检查后按空格继续".format(reason))
        logging.warning("校准暂停：%s", reason)

    def finish(self, reason: str):
        if self.recorder is None:
            return
        self.capture_timer.stop()
        self.trial_timer.stop()
        app = self.app
        end_index = (int(app.serial_thread.get_write_index())
                     if app.serial_thread is not None else self._last_capture_index)
        try:
            self.recorder.add_event(
                "calibration_summary", int(end_index or 0),
                fixed_hz=self.fixed, rejected=self.rejected,
                trials=len(self.trials),
                accepted=[t for t in self.trials if t.get("hit")],
                reason=str(reason))
            path = self.recorder.save(int(end_index or 0), reason)
        except Exception:  # noqa: BLE001
            logging.exception("校准数据保存失败")
            path = None
        result = {
            "session_id": self.session_id,
            "fixed_hz": self.fixed,
            "frequencies_hz": [
                None if value is None else float(value) for value in self.fixed
            ],
            "phases_rad": [
                float(2.0 * math.pi * ((3 * index) % 7) / 7)
                for index in range(len(SLOT_ORDER))
            ],
            "phase_rule": "2*pi*((3*i)%7)/7，与 config.PIANO_SSVEP_TARGET_PHASES_RAD 同式",
            "locked_count": sum(1 for value in self.fixed if value is not None),
            "min_gap_hz": min(
                (abs(a - b) for i, a in enumerate(self.fixed)
                 for j, b in enumerate(self.fixed)
                 if a is not None and b is not None and i < j),
                default=None),
            "stim_latency_seconds": float(STIM_LATENCY_S),
            "rejected": [
                {"slot": item["slot"], "frequency_hz": item["frequency_hz"]}
                for item in self.rejected
            ],
            "trials": len(self.trials),
            "accept_results": [
                {"slot": r["slot"], "hit": r["hit"], "margin": r["margin"]}
                for r in self.accept_results
            ],
            "reason": reason,
            "npz": str(path) if path else None,
        }
        try:
            target = (Path(path).with_suffix(".json") if path else
                      Path(__file__).resolve().parent / DATA_DIR /
                      "{}.json".format(self.session_id or "calib"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                              encoding="utf-8")
            self.result_path = target
        except Exception:  # noqa: BLE001
            logging.exception("校准结果 JSON 写入失败")
        self.recorder = None
        if self.on_finished is not None:
            payload = dict(result)
            payload["result_path"] = str(self.result_path) if self.result_path else None
            try:
                self.on_finished(payload)
            except Exception:  # noqa: BLE001
                logging.exception("校准完成回调失败")

    def _status(self, text: str):
        label = getattr(self.app, "labelStatus", None)
        if label is not None:
            label.setText(text)
        score = getattr(self.app, "labelScore", None)
        if score is not None:
            if self.fixed and any(v is not None for v in self.fixed):
                score.setText("当前表：{}".format(
                    ["{:.3f}".format(v) if v is not None else "…"
                     for v in self.fixed]))
            else:
                score.setText(text)
        logging.info("校准：%s", text)
