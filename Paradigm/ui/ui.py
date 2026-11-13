
"""SSVEP 检测界面：4 个刺激目标 + 识别结果（频率 / 分数）。

只负责搭控件，闪烁与识别逻辑在 ssvep.SSVEPApp。
"""

import serial.tools.list_ports
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter
from PyQt5.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

BACKGROUND = "#101317"
PANEL = "#1B2027"
ACCENT = "#4CC2C4"
WIN_COLOR = "#E8B04B"
WINDOW_ICON = Path(__file__).resolve().parent / "mylogo.jpg"


class ColorButton(QPushButton):
    """闪烁按钮：背景色由刺激序列驱动。"""

    def __init__(self, initial_color, parent=None):
        super().__init__(parent)
        self._button_color = QColor(initial_color)

    def changeColor(self, new_color):
        if isinstance(new_color, (int, float)):
            shade = max(0, min(255, int(new_color)))
            self._button_color = QColor(shade, shade, shade)
        else:
            self._button_color = QColor(new_color)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self._button_color)
        painter.drawRoundedRect(self.rect(), 12, 12)
        painter.setPen(QColor("#101317"))
        painter.setFont(self.font())
        painter.drawText(self.rect(), Qt.AlignCenter, self.text())


def initUI(self, with_monitor=False):
    """按 4 个目标搭建界面（调用方是 SSVEPApp 实例）。"""
    self.setWindowTitle("YuEEG · SSVEP 检测（4 目标）")
    self.setWindowIcon(QIcon(str(WINDOW_ICON)))
    self.resize(720, 820)
    self.setStyleSheet(
        "QWidget {{ background-color: {}; color: #E6EAF0; "
        "font-family: '微软雅黑', 'Microsoft YaHei'; }}".format(BACKGROUND)
    )

    if with_monitor:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)
    else:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

    # ---------- 顶部：串口 + 控制 ----------
    top = QHBoxLayout()
    self.labelStatus = QLabel("串口未连接")
    self.labelStatus.setStyleSheet("color: #93A1B3; font-size: 13px;")

    self.comboPort = QComboBox()
    self.comboPort.setMinimumWidth(150)
    self.comboPort.setStyleSheet(
        "QComboBox {{ background: {}; border: 1px solid #2A313B; "
        "border-radius: 8px; padding: 6px 10px; }}".format(PANEL)
    )
    refresh_serial_ports(self)

    self.btnRefresh = QPushButton("刷新")
    self.btnRefresh.setCursor(Qt.PointingHandCursor)
    self.btnRefresh.setStyleSheet(
        "QPushButton {{ background: {}; border: 1px solid #2A313B; "
        "border-radius: 8px; padding: 6px 12px; }}".format(PANEL)
    )
    self.btnRefresh.clicked.connect(lambda: refresh_serial_ports(self))

    self.buttonAbove = QPushButton("开始")
    self.buttonAbove.setCursor(Qt.PointingHandCursor)
    self.buttonAbove.setMinimumWidth(130)
    self.buttonAbove.setStyleSheet(
        "QPushButton {{ background: {}; color: #0B0E11; font-weight: bold; "
        "border: none; border-radius: 10px; padding: 10px 18px; font-size: 15px; }}"
        "QPushButton:disabled {{ background: #3A424E; color: #8A94A2; }}".format(ACCENT)
    )

    self.buttonImpedance = QPushButton("观察阻抗")
    self.buttonImpedance.setCursor(Qt.PointingHandCursor)
    self.buttonImpedance.setStyleSheet(
        "QPushButton {{ background: {}; color: #0B0E11; font-weight: bold; "
        "border: none; border-radius: 10px; padding: 10px 14px; font-size: 14px; }}".format(ACCENT)
    )

    self.buttonMode = QPushButton("识别模式：FBCCA MAX")
    self.buttonMode.setCheckable(True)
    self.buttonMode.setCursor(Qt.PointingHandCursor)
    self.buttonMode.setStyleSheet(
        "QPushButton {{ background: {}; border: 1px solid #2A313B; "
        "border-radius: 8px; padding: 8px 10px; }}"
        "QPushButton:checked {{ background: #E8B04B; color: #101317; }}".format(PANEL)
    )

    self.buttonTraining = QPushButton("训练采集：关闭")
    self.buttonTraining.setCheckable(True)
    self.buttonTraining.setCursor(Qt.PointingHandCursor)
    self.comboTrainingTarget = QComboBox()
    for target_index, target_frequency in enumerate(self.target_frequencies()):
        self.comboTrainingTarget.addItem(
            "注视 F{} ({:.2f} Hz)".format(target_index + 1, target_frequency),
            target_index,
        )
    self.comboTrainingTarget.setEnabled(False)
    self.comboTrainingSplit = QComboBox()
    self.comboTrainingSplit.addItem("训练集", "train")
    self.comboTrainingSplit.addItem("留出测试集", "holdout")
    self.comboTrainingSplit.setEnabled(False)

    top.addWidget(self.comboPort)
    top.addWidget(self.btnRefresh)
    top.addWidget(self.labelStatus, 1)
    top.addWidget(self.buttonMode)
    top.addWidget(self.comboTrainingTarget)
    top.addWidget(self.comboTrainingSplit)
    top.addWidget(self.buttonTraining)
    top.addWidget(self.buttonImpedance)
    top.addWidget(self.buttonAbove)
    root.addLayout(top)

    # ---------- 中部：4 个刺激目标 ----------
    stimulus_area = QWidget(self)
    grid = QGridLayout(stimulus_area)
    grid.setContentsMargins(10, 8, 10, 8)
    grid.setHorizontalSpacing(26 if with_monitor else 36)
    grid.setVerticalSpacing(22 if with_monitor else 36)
    # 两种模式都把刺激位放在显示区域四角，中央保留间隔。
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    grid.setColumnStretch(2, 1)
    grid.setRowStretch(0, 1)
    grid.setRowStretch(1, 1)
    grid.setRowStretch(2, 1)
    if with_monitor:
        # 四个刺激位于整个主显示区四角；EEG 监视器位于中心。
        self._monitor_container = QWidget(stimulus_area)
        self._monitor_container.setMinimumSize(500, 205)
        grid.addWidget(self._monitor_container, 1, 1)

    frequencies = self.target_frequencies()
    for index, frequency in enumerate(frequencies):
        button = ColorButton("white", self)
        button.setText("F{}\n{:.2f} Hz".format(index + 1, frequency))
        font = QFont("微软雅黑", 20)
        font.setBold(True)
        button.setFont(font)
        # 固定按钮尺寸，在屏幕四角之间留出明显间隔。
        button.setFixedSize(180, 90)
        button.setFocusPolicy(Qt.NoFocus)
        self.buttons.append(button)
        corner_positions = ((0, 0), (0, 2), (2, 0), (2, 2))
        grid.addWidget(button, *corner_positions[index])

    root.addWidget(stimulus_area, 1)

    # ---------- 底部：识别结果 ----------
    result_panel = QWidget()
    result_panel.setStyleSheet(
        "background: {}; border-radius: 14px;".format(PANEL)
    )
    result_layout = QVBoxLayout(result_panel)
    result_layout.setContentsMargins(20, 16, 20, 16)
    result_layout.setSpacing(6)

    caption = QLabel("识别结果")
    caption.setStyleSheet("color: #93A1B3; font-size: 13px;")

    self.labelFreq = QLabel("—")
    self.labelFreq.setStyleSheet(
        "color: {}; font-size: 46px; font-weight: bold;".format(WIN_COLOR)
    )

    self.labelScore = QLabel("等待采集")
    self.labelScore.setStyleSheet("color: #C9D3E0; font-size: 16px;")

    self.labelImpedance = QLabel("阻抗观察：未开启")
    self.labelImpedance.setWordWrap(True)
    self.labelImpedance.setStyleSheet("color: #4CC2C4; font-size: 14px;")

    self.labelHistory = QLabel("历史：—")
    self.labelHistory.setWordWrap(True)
    self.labelHistory.setStyleSheet("color: #7F8B9C; font-size: 12px;")

    result_layout.addWidget(caption)
    result_layout.addWidget(self.labelFreq)
    result_layout.addWidget(self.labelScore)
    result_layout.addWidget(self.labelImpedance)
    result_layout.addWidget(self.labelHistory)
    root.addWidget(result_panel)

    self._result_panel = result_panel


def refresh_serial_ports(self):
    """重新扫描串口并刷新下拉框；顺带更新状态提示，便于排查连不上。"""
    current = self.comboPort.currentData() if self.comboPort.count() else None
    self.comboPort.clear()
    ports = [port.device for port in serial.tools.list_ports.comports()]
    for device in ports:
        self.comboPort.addItem(device, device)

    if current in ports:
        self.comboPort.setCurrentIndex(ports.index(current))
    elif "COM7" in ports:
        self.comboPort.setCurrentIndex(ports.index("COM7"))
    elif not ports:
        self.comboPort.addItem("未发现串口", None)

    if not hasattr(self, "labelStatus"):
        return
    if not ports:
        self.labelStatus.setText("未发现串口，请检查 USB 与驱动后点“刷新”")
        self.labelStatus.setStyleSheet("color: #E06C75; font-size: 13px;")
    elif not getattr(self, "_serial_connected", False):
        self.labelStatus.setText("已找到 {} 个串口，选择后点“开始”".format(len(ports)))
        self.labelStatus.setStyleSheet("color: #93A1B3; font-size: 13px;")
