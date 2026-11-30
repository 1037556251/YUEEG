# -*- coding: utf-8 -*-
"""独立的累计数据 SSVEP 程序。

刺激时长保持原配置不变。有效数据达到最小时长后，每增加指定数量的新样本，
就使用从有效起点到当前时刻的全部 EEG 数据重新运行 FBCCA。
"""

import argparse
import logging
import sys
import time

import numpy as np
from PyQt5 import QtCore
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from config import (
    FBCCA_NUM_FILTERBANKS, FBCCA_NUM_HARMONICS,
    CHANNEL_COUNT, SSVEP_ADAPTIVE_MIN_WINDOW_SECONDS,
    SSVEP_ADAPTIVE_UPDATE_INTERVAL_SECONDS, SSVEP_LATENCY_SECONDS,
    SSVEP_TAIL_SECONDS,
)
from src.FBCCA2 import fbcca_realtime_features
from ssvep import SSVEPApp
from ui.ui import initUI


class AdaptiveFBCCAWorker(QtCore.QThread):
    """在后台对一个累计前缀执行 FBCCA 并计算未校准的分数领先度。"""

    result_ready = QtCore.pyqtSignal(object)

    def __init__(self, eeg_data, channels, frequencies, sample_rate):
        super().__init__()
        self.eeg_data = np.array(eeg_data, dtype=np.float64, copy=True)
        self.channels = list(channels)
        self.frequencies = list(frequencies)
        self.sample_rate = sample_rate

    def run(self):
        try:
            selected = [i for i in self.channels if 0 <= i < self.eeg_data.shape[0]]
            if not selected:
                selected = list(range(min(CHANNEL_COUNT, self.eeg_data.shape[0])))
            index, scores, _ = fbcca_realtime_features(
                self.eeg_data[selected, :], self.frequencies, self.sample_rate,
                num_harms=FBCCA_NUM_HARMONICS,
                num_fbs=FBCCA_NUM_FILTERBANKS,
            )
            finite = np.asarray(scores, dtype=np.float64)
            finite = finite[np.isfinite(finite)]
            if finite.size < 2:
                raise ValueError("有效候选频率分数不足，无法计算分数领先度")
            top_two = np.sort(finite)[-2:]
            denominator = max(abs(float(top_two[-1])), np.finfo(float).eps)
            # 相对第一名与第二名的间隔，限制到 0–100%；它是区分度指标，
            # 并非经过实验校准的预测正确概率。
            margin = 100.0 * max(0.0, float(top_two[-1] - top_two[-2])) / denominator
            self.result_ready.emit({
                "index": int(index),
                "score": float(scores[index]),
                "scores": np.asarray(scores, dtype=np.float64).tolist(),
                "margin_percent": min(100.0, margin),
                "frequencies": self.frequencies,
                "sample_count": int(self.eeg_data.shape[1]),
                "window_seconds": self.eeg_data.shape[1] / float(self.sample_rate),
            })
        except Exception as error:
            logging.exception("累计前缀 FBCCA 识别失败")
            self.result_ready.emit({"error": str(error)})


class AdaptiveSSVEPApp(SSVEPApp):
    """复用现有刺激与串口界面的累计数据分类版本。"""

    def __init__(self):
        super().__init__()
        self._adaptive_active = False
        self._adaptive_cancelled = False
        self._adaptive_trial_ended = False
        self._adaptive_worker = None
        self._adaptive_min_samples = 0
        self._adaptive_step_samples = 0
        self._adaptive_max_samples = 0
        self._adaptive_last_processed_samples = 0
        self._adaptive_final_requested = False
        self._adaptive_last_result = None

    def initEvent(self):
        super().initEvent()
        self.buttonMode.setText("识别模式：累计 FBCCA")
        self.buttonMode.setEnabled(False)

    def _begin_blink_timer(self):
        super()._begin_blink_timer()
        self._adaptive_active = True
        self._adaptive_cancelled = False
        self._adaptive_trial_ended = False
        self._adaptive_final_requested = False
        self._adaptive_last_processed_samples = 0
        self._adaptive_last_result = None
        self._adaptive_min_samples = max(
            128, int(round(self.orgFs * SSVEP_ADAPTIVE_MIN_WINDOW_SECONDS))
        )
        self._adaptive_step_samples = max(
            1, int(round(self.orgFs * SSVEP_ADAPTIVE_UPDATE_INTERVAL_SECONDS))
        )
        self._adaptive_max_samples = max(
            0, int(round(self.orgFs * (self.tlen - SSVEP_LATENCY_SECONDS)))
        )
        if self._adaptive_step_samples <= 0:
            logging.warning("累计识别更新间隔无效，本轮将在结束时使用常规 FBCCA")

    def _stop_blink(self):
        self._adaptive_cancelled = True
        self._adaptive_active = False
        self._adaptive_trial_ended = False
        super()._stop_blink()
        self.buttonMode.setEnabled(False)

    def _finish_blink_processing(self):
        super()._finish_blink_processing()
        self.buttonMode.setText("识别模式：累计 FBCCA")
        self.buttonMode.setEnabled(False)

    def onTimerOut(self):
        if not self.timer.isActive():
            return
        self.count += 1
        if self.count == 1:
            self._blink_started_ns = time.perf_counter_ns()
            if self.serial_thread is not None:
                self._trial_start_index = self.serial_thread.get_write_index()

        elapsed = (time.perf_counter_ns() - self._blink_started_ns) / 1e9
        for index in range(len(self.key_fre[0])):
            self.buttons[index].changeColor(self.calculate_color(elapsed, index))

        if self._adaptive_active:
            self._try_start_cumulative_update()
        if elapsed >= self.tlen:
            self.end_blink()

    def _try_start_cumulative_update(self, force=False):
        if (self._adaptive_worker is not None or self._trial_start_index is None
                or self.serial_thread is None or not self.serial_thread.isRunning()):
            return False
        segment_start = self._trial_start_index + int(round(self.orgFs * SSVEP_LATENCY_SECONDS))
        available = self.serial_thread.get_write_index() - segment_start
        sample_count = min(max(0, available), self._adaptive_max_samples)
        if sample_count < self._adaptive_min_samples:
            return False
        if (not force and sample_count - self._adaptive_last_processed_samples
                < self._adaptive_step_samples):
            return False
        if sample_count <= self._adaptive_last_processed_samples:
            return False

        try:
            # 每次从同一个有效起点取到当前最新样本，输入是累计前缀而非滑动窗口。
            data = self.serial_thread.get_data_range(segment_start, sample_count)
        except (RuntimeError, ValueError) as error:
            logging.warning("暂不能读取累计 EEG 数据：%s", error)
            return False

        self._adaptive_last_processed_samples = sample_count
        worker = AdaptiveFBCCAWorker(
            data, self._channel, list(self.key_fre[0]), self.orgFs
        )
        self._adaptive_worker = worker
        worker.result_ready.connect(self._on_adaptive_result)
        worker.finished.connect(self._on_adaptive_worker_finished)
        worker.start()
        elapsed_seconds = sample_count / float(self.orgFs)
        self.labelScore.setText(
            "累计 FBCCA 计算中 · {:.2f}s 数据".format(elapsed_seconds)
        )
        return True

    def _on_adaptive_result(self, result):
        if self._adaptive_cancelled or not self._adaptive_active:
            return
        if "error" in result:
            self.labelScore.setText("本次累计数据无法分类：{}".format(result["error"]))
            return

        self._adaptive_last_result = result
        index = result["index"]
        frequency = result["frequencies"][index]
        self.labelFreq.setText("{:.2f} Hz".format(frequency))
        self.labelScore.setText(
            "暂定 F{} · 累计 {:.2f}s · 分数领先度 {:.1f}%（未校准）".format(
                index + 1, result["window_seconds"], result["margin_percent"]
            )
        )
        for position, button in enumerate(self.buttons):
            button.changeColor("#E8B04B" if position == index else "white")
        logging.info(
            "累计 FBCCA 暂定结果：%.2fs，F%d %.2fHz，分数领先度 %.1f%%（未校准）",
            result["window_seconds"], index + 1, frequency, result["margin_percent"],
        )

    def _on_adaptive_worker_finished(self):
        worker = self._adaptive_worker
        self._adaptive_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._adaptive_trial_ended:
            QtCore.QTimer.singleShot(0, self._finalize_adaptive_trial)
        elif self._adaptive_active:
            # 忙碌期间到达的新样本不排队逐个补算，完成后直接追到最新累计前缀。
            QtCore.QTimer.singleShot(0, self._try_start_cumulative_update)

    def end_blink(self):
        self.timer.stop()
        if self._processing_blink:
            return
        elapsed_ms = (time.perf_counter_ns() - self._blink_started_ns) / 1e6
        logging.info("累计识别刺激结束：目标 %.3fs，实测 %.1fms", self.tlen, elapsed_ms)
        for button in self.buttons:
            button.changeColor(255)
        self.count = 0
        self._processing_blink = True
        self._adaptive_trial_ended = True
        self.labelScore.setText("刺激结束，完成最后一次累计分类…")
        QtCore.QTimer.singleShot(
            int(SSVEP_TAIL_SECONDS * 1000), self._finalize_adaptive_trial
        )

    def _finalize_adaptive_trial(self):
        if not self._adaptive_trial_ended:
            return
        if self._adaptive_worker is not None:
            QtCore.QTimer.singleShot(30, self._finalize_adaptive_trial)
            return
        if not self._adaptive_final_requested:
            self._adaptive_final_requested = True
            if self._try_start_cumulative_update(force=True):
                return

        self._adaptive_active = False
        if self._adaptive_last_result is not None:
            result = self._adaptive_last_result
            self._on_blink_result(result)
            self.labelScore.setText(
                "最终 FBCCA · 累计 {:.2f}s · 分数领先度 {:.1f}%（未校准）".format(
                    result["window_seconds"], result["margin_percent"]
                )
            )
            self._save_training_trial_if_requested()
            self._finish_blink_processing()
            return

        # 有效数据不足或所有累计前缀均无法分类时，使用原程序的最终识别路径。
        super()._launch_blink_processing(list(self.key_fre[0]))

    def _save_training_trial_if_requested(self):
        if not self.buttonTraining.isChecked():
            return
        try:
            latency_samples = int(round(self.orgFs * SSVEP_LATENCY_SECONDS))
            sample_count = int(round(self.orgFs * (self.tlen - SSVEP_LATENCY_SECONDS)))
            segment_start = self._trial_start_index + latency_samples
            data = self.serial_thread.get_data_range(segment_start, sample_count)
            from src.svm_classifier import save_training_trial
            label = int(self.comboTrainingTarget.currentData())
            split = self.comboTrainingSplit.currentData()
            path, total = save_training_trial(
                data[list(self._channel), :], label, self.orgFs, dataset=split
            )
            self.labelStatus.setText(
                "{}已记录：{}（共 {} 轮）".format(
                    "留出测试数据" if split == "holdout" else "训练数据",
                    path.name, total,
                )
            )
        except Exception as error:
            logging.exception("保存累计识别训练试次失败")
            self.labelStatus.setText("训练试次未保存：{}".format(error))

    def closeEvent(self, event):
        if self._adaptive_worker is not None and self._adaptive_worker.isRunning():
            self._adaptive_worker.wait()
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description="YuEEG 累计数据 SSVEP 识别")
    parser.add_argument("--port", default=None, help="串口号；留空时在界面下拉框选择")
    args = parser.parse_args(argv)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv[:1] + (argv or []))
    window = AdaptiveSSVEPApp()
    window.initPara(serial_port=args.port, channel=[1, 2, 3, 5, 6, 7])
    initUI(window, with_monitor=False)
    window.initEvent()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
