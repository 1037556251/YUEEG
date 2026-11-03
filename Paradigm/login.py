'''
Author: ProtoDrive000
Date: 2023-04-01 14:06:58
LastEditTime: 2023-04-01 18:23:57
Description: 
FilePath: \BCI_Timer\login.py
Copyright © : 2021年 赛博智能车实验室. All rights reserved. 
'''

from ui.login_ui import Ui_MainWindow

import sys
import logging
import pandas as pd
import numpy as np
import serial
import serial.tools.list_ports
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt, QPropertyAnimation, QRect, QEasingCurve
from PyQt5.QtGui import QColor, QIcon, QCursor, QPixmap
from PyQt5.QtWidgets import QDesktopWidget, QMainWindow, QApplication, QPushButton
import time
import os
from src.paths import resource_path

class LOGIN(QMainWindow, Ui_MainWindow):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.access = False
        self.setupUi(self)
        self.start_x = None
        self.start_y = None
        self.anim = None
        self.Com_Dict = None
        self.setWindowTitle("BCI参数配置") # 改一下标题
        self.setWindowIcon(QIcon(str(resource_path("ui", "mylogo.jpg"))))
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setWindowFlags(Qt.FramelessWindowHint)

        try:
            df = pd.read_csv(resource_path("usr", "data.csv"))
            tmp_data = np.array(df)
            self.data = np.delete(tmp_data, 0, axis=1).tolist()
            self.data = [[str(i) for i in self.data[j]] for j in range(len(self.data))]
        except FileNotFoundError:
            self.data = []
        except (OSError, ValueError, pd.errors.ParserError):
            logging.exception("读取可选用户数据文件失败")
            self.data = []

        self.label_pix.setPixmap(QPixmap(str(resource_path("ui", "logo.png"))))
        self.label_pix.setScaledContents(True)
        self.e = 1
        self.init()

    def init(self):
        # 1. 只保留串口检测按钮的连接
        self.check.clicked.connect(self.port_check)

        # 2. 隐藏顶部 Tab 标签栏
        self.tabWidget.tabBar().setVisible(False)

        # 自动寻找“配置”页面的真实索引
        config_index = self.tabWidget.count() - 1
        self.tabWidget.setCurrentIndex(config_index)

        # 【新增点】：强制覆盖通道默认值！
        # 每次打开界面，自动把通道框填为 0,1,2,3,4,5,6,7
        self.plainTextEdit_channel.setPlainText("0,1,2,3,4,5,6,7")

        # 顺便把采样率 Fs 也默认改为 500（与你下位机一致），防止你忘了改
        self.lineEdit_Fs.setText("500")

        # 获取配置页面的 widget 对象
        config_widget = self.tabWidget.widget(config_index)

        # 串口必须由用户明确选择；存在多个设备时不预选任何设备。
        self.serial_port_label = QtWidgets.QLabel("脑电设备串口", config_widget)
        self.comboBox_serial_port = QtWidgets.QComboBox(config_widget)
        self.comboBox_serial_port.setObjectName("comboBox_serial_port")
        self.verticalLayout_5.addWidget(self.serial_port_label)
        self.verticalLayout_5.addWidget(self.comboBox_serial_port)
        self.refresh_serial_ports()

        # 动态创建“开始测试”按钮
        self.btn_start_test = QPushButton("开始测试", config_widget)
        self.btn_start_test.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_start_test.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold; font-size: 16px; border-radius: 5px; padding: 10px;"
        )

        # 动态添加到布局中
        if isinstance(config_widget.layout(), QtWidgets.QGridLayout):
            config_widget.layout().addWidget(
                self.btn_start_test,
                config_widget.layout().rowCount(),
                0,
                1,
                max(1, config_widget.layout().columnCount()),
            )
        elif config_widget.layout() is not None:
            config_widget.layout().addWidget(self.btn_start_test)
        else:
            self.btn_start_test.setGeometry(50, 550, 350, 50)

    def port_check(self):
        self.refresh_serial_ports()

    def refresh_serial_ports(self):
        """刷新串口列表；只有唯一设备时才自动选中。"""
        selected = self.comboBox_serial_port.currentData() if hasattr(self, "comboBox_serial_port") else None
        self.Com_Dict = {}
        port_list = list(serial.tools.list_ports.comports())
        for port in port_list:
            self.Com_Dict[port.device] = port.description or "未提供描述"

        self.comboBox_serial_port.blockSignals(True)
        self.comboBox_serial_port.clear()
        self.comboBox_serial_port.addItem("请选择串口" if port_list else "未检测到串口", None)
        for port in port_list:
            label = "{} — {}".format(port.device, port.description or "未知设备")
            self.comboBox_serial_port.addItem(label, port.device)

        if selected:
            index = self.comboBox_serial_port.findData(selected)
            if index >= 0:
                self.comboBox_serial_port.setCurrentIndex(index)
        elif len(port_list) == 1:
            self.comboBox_serial_port.setCurrentIndex(1)
        else:
            self.comboBox_serial_port.setCurrentIndex(0)
        self.comboBox_serial_port.blockSignals(False)

        self.check.setText("检测到 {} 个串口".format(len(port_list)) if port_list else "无串口")

    def keyPressEvent(self, QKeyEvent):
        """快捷键"""
        if QKeyEvent.key() == Qt.Key_Escape:  # esc
            if self.e == 1:
                self.animation_exit()
                self.close()
            elif self.e == 0:
                self.animation_start()

    def animation_start(self):
        self.e = 1
        self.show()
        self.anim = QPropertyAnimation(self, b'geometry')
        self.anim.setStartValue(QRect(QDesktopWidget().screenGeometry().width() / 2 - 230, QDesktopWidget().screenGeometry().height() / 2 - 338, 461, 676))
        self.anim.setEndValue(QRect(0, 0, QDesktopWidget().screenGeometry().width(), QDesktopWidget().screenGeometry().height()))
        self.anim.setDuration(400)
        self.anim.setEasingCurve(QEasingCurve.OutBounce)
        main_opacity = QPropertyAnimation(self, b"windowOpacity", self)
        main_opacity.setStartValue(0)
        main_opacity.setEndValue(1)
        main_opacity.setDuration(400)
        main_opacity.start()
        self.anim.start()

    def animation_exit(self):
        self.e = 0
        self.anim = QPropertyAnimation(self, b'geometry')
        self.anim.setStartValue(QRect(0, 0, self.width(), self.height()))
        self.anim.setEndValue(QRect(QDesktopWidget().screenGeometry().width() / 2 - 230, QDesktopWidget().screenGeometry().height() / 2 - 338, 461,676))
        self.anim.setDuration(400)
        self.anim.setEasingCurve(QEasingCurve.OutBounce)
        main_opacity = QPropertyAnimation(self, b"windowOpacity", self)
        main_opacity.setStartValue(1)
        main_opacity.setEndValue(0)
        main_opacity.setDuration(400)
        main_opacity.start()
        self.anim.start()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            super(LOGIN, self).mousePressEvent(event)
            self.start_x = event.x()
            self.start_y = event.y()

    def mouseReleaseEvent(self, event):
        self.start_x = None
        self.start_y = None

    def mouseMoveEvent(self, event):
        try:
            super(LOGIN, self).mouseMoveEvent(event)
            dis_x = event.x() - self.start_x
            dis_y = event.y() - self.start_y
            self.move(self.x() + dis_x, self.y() + dis_y)
        except:
            pass

    def effect_shadow_style(self, widget):
        effect_shadow = QtWidgets.QGraphicsDropShadowEffect(self)
        effect_shadow.setOffset(12, 12)
        effect_shadow.setBlurRadius(128)
        effect_shadow.setColor(QColor(155, 230, 237, 150))
        widget.setGraphicsEffect(effect_shadow)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    myWin = LOGIN()
    myWin.show()
    sys.exit(app.exec_())
