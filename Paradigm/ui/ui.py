"""PyQt 界面组件：构建 SSVEP 目标、串口选择和结果显示等控件。

只负责界面搭建；刺激与识别逻辑由 ssvep.SSVEPApp 管理。
"""

import serial.tools.list_ports
from pathlib import Path

from PyQt5.QtCore import Qt
import numpy as np

from PyQt5.QtGui import QColor, QFont, QIcon, QImage, QPainter
from PyQt5.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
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
        self._ring_phase = 0.0
        self._stimulus_image = None

    def changeColor(self, new_color):
        self._stimulus_image = None
        if isinstance(new_color, (int, float)):
            shade = max(0, min(255, int(new_color)))
            self._button_color = QColor(shade, shade, shade)
        else:
            self._button_color = QColor(new_color)
        self.update()

    def setStimulusFrame(self, frame):
        """设置牛顿环灰度帧；原有 changeColor 绘制路径保持不变。"""
        image = np.ascontiguousarray(frame, dtype=np.uint8)
        height, width = image.shape
        self._stimulus_image = QImage(
            image.data, width, height, width, QImage.Format_Grayscale8
        ).copy()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        if self._stimulus_image is None:
            painter.setBrush(self._button_color)
            painter.drawRoundedRect(self.rect(), 12, 12)
        else:
            painter.setPen(Qt.NoPen)
            painter.drawImage(self.rect(), self._stimulus_image)
        painter.setPen(QColor("#101317"))
        painter.setFont(self.font())
        painter.drawText(self.rect(), Qt.AlignCenter, self.text())


def initUI(self, with_monitor=False):
    """按当前目标数量搭建 SSVEP 界面。"""
    target_count = len(self.target_frequencies())
    is_piano = bool(getattr(self, "piano_mode", False))
    is_piano_beta = bool(getattr(self, "beta_mode", False))
    is_piano_single_target = bool(getattr(self, "piano_single_target_mode", False))
    self.setWindowTitle(
        "YuEEG · 钢琴块随机单目标采集" if is_piano_single_target else
        "YuEEG · 钢琴块 Beta（连续识别）" if is_piano_beta else
        "YuEEG · 钢琴块 SSVEP（曲谱根音）" if is_piano
        else "YuEEG · SSVEP 检测（{} 目标）".format(target_count)
    )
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

    self.comboParadigm = QComboBox()
    self.comboParadigm.addItem("方块闪烁刺激", "block")
    self.comboParadigm.addItem("牛顿环收缩/扩张", "ring")
    self.comboParadigm.addItem("圆形加八点刺激", "circles")
    self.comboParadigm.setCurrentIndex(
        max(0, self.comboParadigm.findData(getattr(self, "paradigm", "block")))
    )
    self.comboParadigm.setToolTip("选择视觉刺激范式；识别目标与频率映射保持不变")

    self.comboMode = QComboBox()
    self.comboMode.addItem("七键采集", "acquire")
    self.comboMode.addItem("频率校准", "calibrate")
    self.comboMode.addItem("单目标随机", "single")
    self.comboMode.addItem("Beta 连续", "beta")
    self.comboMode.setCurrentIndex(
        max(0, self.comboMode.findData(getattr(self, "_mode_name", "acquire")))
    )
    self.comboMode.setToolTip("切换模式会重启程序（串口会自动重连）")
    if not is_piano:
        self.comboMode.hide()

    self.comboDecoder = QComboBox()
    self.comboDecoder.addItem("FBCCA", "fbcca")
    self.comboDecoder.addItem("JFPM（实验）", "jfpm")
    self.comboDecoder.setCurrentIndex(
        max(0, self.comboDecoder.findData(getattr(self, "_decoder_mode", "fbcca")))
    )
    self.comboDecoder.setToolTip(
        "JFPM 使用固定相位参考，需要先完成视觉潜伏期校准"
    )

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

    self.buttonWearCheck = QPushButton("佩戴检查")
    self.buttonWearCheck.setCursor(Qt.PointingHandCursor)
    self.buttonWearCheck.setToolTip("打开 EEG 实时波形、频谱和各通道目标频率 SNR 窗口")
    self.buttonWearCheck.setStyleSheet(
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
    if is_piano:
        self.buttonMode.hide()
        self.buttonTraining.hide()
    self.comboTrainingTarget = QComboBox()
    for target_index, target_frequency in enumerate(self.target_frequencies()):
        self.comboTrainingTarget.addItem(
            "注视 {} ({:.2f} Hz)".format(self.target_labels()[target_index], target_frequency),
            target_index,
        )
    self.comboTrainingTarget.setEnabled(False)
    if is_piano:
        self.comboTrainingTarget.hide()
    self.comboTrainingSplit = QComboBox()
    self.comboTrainingSplit.addItem("训练集", "train")
    self.comboTrainingSplit.addItem("留出测试集", "holdout")
    self.comboTrainingSplit.setEnabled(False)
    if is_piano:
        self.comboTrainingSplit.hide()

    top.addWidget(self.comboPort)
    top.addWidget(self.btnRefresh)
    top.addWidget(self.comboParadigm)
    top.addWidget(self.comboMode)
    top.addWidget(self.comboDecoder)
    top.addWidget(self.labelStatus, 1)
    top.addWidget(self.buttonMode)
    top.addWidget(self.comboTrainingTarget)
    top.addWidget(self.comboTrainingSplit)
    top.addWidget(self.buttonTraining)
    top.addWidget(self.buttonImpedance)
    top.addWidget(self.buttonWearCheck)
    top.addWidget(self.buttonAbove)
    root.addLayout(top)

    # ---------- 中部：刺激目标 ----------
    stimulus_area = QWidget(self)
    grid = QGridLayout(stimulus_area)
    grid.setContentsMargins(10, 8, 10, 8)
    grid.setHorizontalSpacing(26 if with_monitor else 36)
    grid.setVerticalSpacing(22 if with_monitor else 36)
    # 钢琴模式隐藏刺激网格；标准模式沿用四角布局。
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
    labels = self.target_labels()
    positions = ((0, 0), (0, 2), (2, 1)) if len(frequencies) == 3 else (
        (0, 0), (0, 2), (2, 0), (2, 2)
    )
    for index, frequency in enumerate(frequencies):
        button = ColorButton("white", self)
        button.setText("{}\n{:.2f} Hz".format(labels[index], frequency))
        font = QFont("微软雅黑", 20)
        font.setBold(True)
        button.setFont(font)
        # 固定按钮尺寸，在屏幕四角之间留出明显间隔。
        button.setFixedSize(180, 90)
        button.setFocusPolicy(Qt.NoFocus)
        self.buttons.append(button)
        grid.addWidget(button, *positions[index])

    if is_piano:
        # 钢琴模式不显示未加入主布局的 SSVEP 刺激网格，防止它浮在窗口左上角。
        stimulus_area.hide()
        # 钢琴原界面使用独立窗口；此窗口集中放串口、阻抗和 EEG 识别控制。
        piano_info = QWidget(self)
        piano_info.setStyleSheet("background: {}; border-radius: 14px;".format(PANEL))
        piano_info_layout = QVBoxLayout(piano_info)
        piano_info_layout.setContentsMargins(24, 24, 24, 24)
        piano_info_layout.setSpacing(12)
        piano_title = QLabel(
            "钢琴块随机单目标采集控制台" if is_piano_single_target else
            "钢琴块 Beta 实验控制台" if is_piano_beta else "钢琴块实验控制台"
        )
        self._piano_title_label = piano_title
        piano_title.setStyleSheet("font-size: 24px; font-weight: bold;")
        piano_help = QLabel(
            "七个目标各随机采集 10 次；每按一次空格完成一个试次，不因识别错误重采。"
            if is_piano_single_target else
            "钢琴键盘与曲谱在独立窗口中显示。请先导入曲谱；Beta 模式在稳定识别后延迟演奏，不匹配当前和弦时跳过。\n"
            "本窗口用于串口连接、阻抗观察和查看曲谱根音脑电识别结果。"
            if is_piano_beta else
            "钢琴键盘与曲谱在独立窗口中显示。请在钢琴窗口导入曲谱；\n"
            "本窗口用于串口连接、阻抗观察和查看曲谱根音脑电识别结果。"
        )
        piano_help.setWordWrap(True)
        self._piano_help_label = piano_help
        piano_help.setStyleSheet("color: #C9D3E0; font-size: 16px;")
        self.buttonBetaMode = QPushButton(
            "Beta 模式：已开启" if is_piano_beta else "启用 Beta 模式"
        )
        self.buttonBetaMode.setCheckable(True)
        self.buttonBetaMode.setChecked(is_piano_beta)
        self.buttonBetaMode.setMinimumHeight(48)
        self.buttonBetaMode.setStyleSheet(
            "QPushButton { background: #33434A; border: 1px solid #4CC2C4; "
            "border-radius: 8px; padding: 8px 16px; font-size: 16px; }"
            "QPushButton:checked { background: #2F6F63; }"
            "QPushButton:disabled { background: #3A3A3A; color: #999999; }"
        )

        self.buttonSingleTargetMode = QPushButton(
            "七频率同时闪烁采集：已开启" if is_piano_single_target
            else "七频率同时闪烁采集"
        )
        self.buttonSingleTargetMode.setCheckable(True)
        self.buttonSingleTargetMode.setChecked(is_piano_single_target)
        self.buttonSingleTargetMode.setMinimumHeight(48)
        self.buttonSingleTargetMode.setStyleSheet(
            "QPushButton { background: #33434A; border: 1px solid #4CC2C4; "
            "border-radius: 8px; padding: 8px 16px; font-size: 16px; }"
            "QPushButton:checked { background: #2F6F63; }"
            "QPushButton:disabled { background: #3A3A3A; color: #999999; }"
        )
        self.buttonSingleTargetMode.setToolTip(
            "七个目标频率同时闪烁，随机逐目标采集并记录首次连续三次相同判断"
        )
        self.editSessionId = QLineEdit()
        self.editSessionId.setPlaceholderText("受试者编号（支持中文，可留空自动生成）")
        self.editSessionId.setMaximumWidth(220)
        self.editSessionId.setMaxLength(64)
        piano_info_layout.addWidget(piano_title)
        piano_info_layout.addWidget(piano_help)
        piano_info_layout.addWidget(self.editSessionId)
        piano_info_layout.addWidget(self.buttonBetaMode)
        piano_info_layout.addWidget(self.buttonSingleTargetMode)
        piano_info_layout.addStretch(1)
        root.addWidget(piano_info, 1)
    else:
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

    self.labelTrial = QLabel("第 0 次")
    self.labelTrial.setStyleSheet(
        "color: #FFD166; font-size: 15px; font-weight: bold;"
    )

    caption_row = QHBoxLayout()
    caption_row.setContentsMargins(0, 0, 0, 0)
    caption_row.addWidget(caption)
    caption_row.addStretch(1)
    caption_row.addWidget(self.labelTrial)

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

    result_layout.addLayout(caption_row)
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

