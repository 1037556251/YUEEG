# -*- coding: utf-8 -*-
"""在同一窗口显示 SSVEP 刺激/识别界面和实时频谱响应监视器。

运行：python tools/ssvep_waveform.py [--port COM7]

复用主程序的串口线程和刺激流程，因此只打开一个串口。
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PyQt5.QtCore import QTimer, Qt, QRectF
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import QApplication, QVBoxLayout, QWidget

from ssvep_paradigm import Config, SSVEPApp
from ui.ui import initUI


class SSVEPMonitorApp(SSVEPApp):
    """扩展 SSVEP 窗口，使用枕区 CH6–CH8 显示频谱响应趋势。"""

    def setup_response_monitor(self):
        self.setWindowTitle("YuEEG · SSVEP 检测与响应监视")
        self.resize(1600, 1000)
        center_layout = QVBoxLayout(self._monitor_container)
        center_layout.setContentsMargins(4, 4, 4, 4)
        center_layout.setSpacing(6)
        self.response_monitor = ResponseMonitorWidget(self)
        center_layout.addWidget(self.response_monitor)
        self._response_timer = QTimer(self)
        self._response_timer.setInterval(250)
        self._response_timer.timeout.connect(self._update_response_monitor)
        self._response_timer.start()

    def _update_response_monitor(self):
        thread = self.serial_thread
        if thread is None or not thread.isRunning():
            self.response_monitor.set_waiting("等待 EEG 数据流…")
            return

        end_index = thread.get_write_index()
        sample_count = min(int(Config.SAMPLE_RATE * 4.0), end_index)
        if sample_count < int(Config.SAMPLE_RATE * 2.0):
            self.response_monitor.set_waiting(
                "积累响应分析窗口：{:.1f}/2.0 秒".format(
                    sample_count / float(Config.SAMPLE_RATE)
                )
            )
            return
        try:
            data = thread.get_data_range(end_index - sample_count, sample_count)
        except (RuntimeError, ValueError):
            return

        # SerialThread 已做 50 Hz 陷波；监视器使用 O1/Oz/O2 三路。
        eeg = data[5:8, :]
        eeg = eeg - np.mean(eeg, axis=1, keepdims=True)
        window = np.hanning(sample_count)
        spectrum = np.abs(np.fft.rfft(eeg * window, axis=1)) ** 2
        power = np.mean(spectrum, axis=0)
        frequencies = np.fft.rfftfreq(sample_count, d=1.0 / Config.SAMPLE_RATE)
        scores = [self._spectral_snr(power, frequencies, target)
                  for target in self._frequencies]
        self.response_monitor.set_scores(scores)

    @staticmethod
    def _spectral_snr(power, bins, target_frequency):
        """基频与前三次谐波相对邻近频点噪声的平均 SNR（dB）。"""
        bin_width = bins[1] - bins[0]
        scores = []
        tiny = np.finfo(np.float64).tiny
        for harmonic in range(1, 5):
            target = target_frequency * harmonic
            if target >= bins[-1]:
                continue
            center = int(round(target / bin_width))
            signal_power = float(np.interp(target, bins, power))
            noise_indices = [center + offset for offset in (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6)
                             if 0 <= center + offset < len(power)]
            if not noise_indices:
                continue
            noise_power = float(np.mean(power[noise_indices]))
            scores.append(10.0 * np.log10(max(signal_power, tiny) / max(noise_power, tiny)))
        return float(np.mean(scores)) if scores else float("nan")

    def _begin_blink_timer(self):
        self.response_monitor.begin_trial()
        super()._begin_blink_timer()

    def end_blink(self):
        super().end_blink()
        self.response_monitor.finish_trial()

    def _stop_blink(self):
        super()._stop_blink()
        self.response_monitor.finish_trial()

    def closeEvent(self, event):
        self._response_timer.stop()
        super().closeEvent(event)


class ResponseMonitorWidget(QWidget):
    """显示目标频率 SNR 及相对刺激前静息基线的变化。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(178)
        self.setMaximumHeight(205)
        self.idle_history = [[] for _ in Config.TARGET_FREQUENCIES]
        self.current_scores = [float("nan")] * len(Config.TARGET_FREQUENCIES)
        self.display_scores = list(self.current_scores)
        self.baseline = None
        self.delta = None
        self.trial_active = False
        self.trial_complete = False
        self.wait_message = "等待 EEG 数据流…"

    def set_waiting(self, message):
        self.wait_message = message
        self.update()

    def set_scores(self, scores):
        self.current_scores = list(scores)
        if self.trial_active:
            self.display_scores = list(scores)
            if self.baseline is not None and all(value is not None for value in self.baseline):
                self.delta = [current - baseline
                              for current, baseline in zip(scores, self.baseline)]
        else:
            for history, score in zip(self.idle_history, scores):
                if np.isfinite(score):
                    history.append(float(score))
                    del history[:-20]
            if not self.trial_complete:
                self.display_scores = list(scores)
                self.delta = None
        self.wait_message = ""
        self.update()

    def begin_trial(self):
        self.baseline = [float(np.median(values[-8:])) if values else None
                         for values in self.idle_history]
        self.trial_active = True
        self.trial_complete = False
        self.display_scores = list(self.current_scores)
        if all(value is not None for value in self.baseline):
            self.delta = [score - base for score, base
                          in zip(self.current_scores, self.baseline)]
        else:
            self.delta = None
        self.update()

    def finish_trial(self):
        if self.trial_active:
            self.trial_active = False
            self.trial_complete = True
            self.display_scores = list(self.current_scores)
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151A20"))
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(QColor("#E6EAF0"))
        painter.drawText(QRectF(12, 8, self.width() - 24, 22),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         "SSVEP 响应监视 | O1 / Oz / O2 | 目标频率及前三次谐波")
        if self.wait_message:
            painter.setPen(QColor("#93A1B3"))
            painter.drawText(QRectF(12, 32, self.width() - 24, 24),
                             Qt.AlignLeft | Qt.AlignVCenter, self.wait_message)

        state = ("刺激中：Δ 相对刺激前基线" if self.trial_active else
                 "本轮结果" if self.trial_complete else
                 "静息基线采集中")
        painter.setPen(QColor("#AAB2BD"))
        painter.drawText(QRectF(12, 31, self.width() - 24, 20),
                         Qt.AlignRight | Qt.AlignVCenter, state)

        top = 57
        row_height = max(25.0, (self.height() - top - 10) / len(Config.TARGET_FREQUENCIES))
        label_width = 126
        value_width = 180
        bar_left = 12 + label_width
        bar_right = max(bar_left + 20, self.width() - value_width - 12)
        bar_width = bar_right - bar_left
        for index, target in enumerate(Config.TARGET_FREQUENCIES):
            y = top + index * row_height
            painter.setPen(QColor("#C9D3E0"))
            painter.drawText(QRectF(12, y, label_width - 8, row_height),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             "F{}  {:.2f} Hz".format(index + 1, target))
            painter.fillRect(QRectF(bar_left, y + 7, bar_width, row_height - 14),
                             QColor("#29313A"))
            score = self.display_scores[index]
            delta = self.delta[index] if self.delta is not None else None
            if np.isfinite(score):
                # 条形宽度以 0–15 dB 显示；数值仍显示原始 SNR。
                fill_width = bar_width * min(max(score, 0.0), 15.0) / 15.0
                color = QColor("#E8B04B" if delta is not None and delta > 0.0
                               else "#4CC2C4")
                painter.fillRect(QRectF(bar_left, y + 7, fill_width, row_height - 14), color)
                detail = "SNR {:.1f} dB".format(score)
                if delta is not None:
                    detail += "  Δ {:+.1f} dB".format(delta)
                elif self.trial_active:
                    detail += "  基线不足"
            else:
                detail = "等待有效数据"
            painter.setPen(QColor("#C9D3E0"))
            painter.drawText(QRectF(bar_right + 8, y, value_width, row_height),
                             Qt.AlignLeft | Qt.AlignVCenter, detail)
        painter.end()


def main(argv=None):
    parser = argparse.ArgumentParser(description="SSVEP 闪烁界面与实时响应监视")
    parser.add_argument("--port", default=None, help="串口号；留空时在界面下拉框选择")
    args = parser.parse_args(argv)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv)
    window = SSVEPMonitorApp()
    # initPara 的通道索引从 0 开始：索引 5、6、7 对应设备 CH6、CH7、CH8。
    window.initPara(serial_port=args.port, channel=[5, 6, 7])
    initUI(window, with_monitor=True)
    window.setup_response_monitor()
    window.initEvent()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
