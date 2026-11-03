"""SSVEP 上位机程序入口。"""

import sys

import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox

from login import LOGIN
from ssvep_paradigm import SSVEPApp
from ui.ui import initUI


SUPPORTED_LANGUAGES = {
    "french", "german", "danish", "dutch", "english", "finnish",
    "greek", "italian", "portuguese", "spanish", "swedish",
}


def load_config_from_ui(config_window):
    """从参数界面读取配置，返回可直接传给 SSVEPApp.initPara() 的字典。"""
    waveform = 0 if config_window.bound_wave.currentText() == "正弦波" else 1

    # 参数页中按钮名称以逗号分隔并带单引号，保持与现有界面格式兼容。
    button_text = config_window.plainTextEdit_buttons.toPlainText().strip()
    button_names = [name.strip().strip("'") for name in button_text.split("', '")]

    selected_language = config_window.comboBox_ssvep_mode.currentText()
    pinyin_mode = selected_language if selected_language in SUPPORTED_LANGUAGES else "chinese"

    # Trigger 模式需要在线数据和算法分析；沿用原有行为同步这两个选项。
    if config_window.checkBox_tri.isChecked():
        config_window.checkBox_onlinedata.setChecked(True)
        config_window.checkBox_analysis.setChecked(True)

    channels = [
        int(channel.strip())
        for channel in config_window.plainTextEdit_channel.toPlainText().split(",")
        if channel.strip()
    ]

    config = {
        "Fs": int(config_window.lineEdit_Fs.text()),
        "fsc_flag": config_window.checkBox_fullscreen.isChecked(),
        "rec_flag": config_window.checkBox_onlinedata.isChecked(),
        "cal_flag": config_window.checkBox_analysis.isChecked(),
        "my_wave": waveform,
        "fre": int(config_window.lineEdit_screenflash.text()),
        "rows": int(config_window.lineEdit_rows.text()),
        "cols": int(config_window.lineEdit_cols.text()),
        "sta_fre": int(config_window.lineEdit_sta_fre.text()),
        "end_fre": int(config_window.lineEdit_end_fre.text()),
        "v_space": float(config_window.lineEdit_v_space.text()),
        "tlen": int(config_window.lineEdit_tlen.text()),
        "teeth": int(config_window.lineEdit_tooth.text()),
        "channel": channels,
        "buttonNames": button_names,
        "pinyin_mod": pinyin_mode,
        "serial_port": config_window.comboBox_serial_port.currentData(),
    }

    if config["Fs"] <= 0:
        raise ValueError("采样率必须大于 0。")
    if config["fre"] <= 0 or config["fre"] > 1000:
        raise ValueError("屏幕刷新频率必须在 1 到 1000 Hz 之间。")
    if config["rows"] <= 0 or config["cols"] <= 0:
        raise ValueError("行数和列数必须大于 0。")
    if config["tlen"] <= 0:
        raise ValueError("闪烁时长必须大于 0 秒。")
    if config["sta_fre"] <= 0 or config["end_fre"] <= 0:
        raise ValueError("刺激频率必须大于 0。")
    if not np.isfinite(config["v_space"]) or config["v_space"] < 0:
        raise ValueError("频率间隔必须是有限的非负数。")
    if config["rec_flag"] and not config["serial_port"]:
        raise ValueError("请在“脑电设备串口”中选择设备。")
    if config["cal_flag"] and not config["rec_flag"]:
        raise ValueError("启用算法分析时必须同时启用在线数据。")
    if (config["rec_flag"] or config["cal_flag"]) and config["Fs"] < 250:
        raise ValueError("当前 FBCCA 流程要求采样率不低于 250 Hz。")
    if len(set(channels)) != len(channels):
        raise ValueError("通道列表中不能包含重复通道。")
    if (config["rec_flag"] or config["cal_flag"]) and not channels:
        raise ValueError("请至少选择一个 EEG 通道。")
    if any(channel < 0 or channel >= 8 for channel in channels):
        raise ValueError("通道编号必须在 0 到 7 之间。")
    if len(button_names) < config["rows"] * config["cols"]:
        raise ValueError("按钮名称数量不能少于行数与列数的乘积。")

    frequencies = [
        frequency
        for col in range(config["cols"])
        for frequency in np.linspace(
            config["sta_fre"] + col * config["v_space"],
            config["end_fre"] + col * config["v_space"],
            config["rows"],
        )
    ]
    if not np.isfinite(frequencies).all() or min(frequencies) <= 0:
        raise ValueError("生成的刺激频率必须是有限的正数。")
    if config["cal_flag"] and max(frequencies) * 4 >= 125:
        raise ValueError("FBCCA 的最高刺激谐波必须低于 125 Hz。")
    return config


def start_experiment(config_window, app_window):
    """读取参数并启动 SSVEP 主窗口。"""
    try:
        config = load_config_from_ui(config_window)
        app_window.initPara(**config)
        initUI(app_window)
        app_window.initEvent()
        app_window.show()
        config_window.close()
    except (TypeError, ValueError, RuntimeError) as error:
        QMessageBox.warning(config_window, "配置无效", str(error))


def main():
    app = QApplication(sys.argv)
    config_window = LOGIN()
    app_window = SSVEPApp()

    # LOGIN 在这里仅作为现有的参数配置界面，不执行账号注册或登录校验。
    config_window.btn_start_test.clicked.connect(
        lambda: start_experiment(config_window, app_window)
    )
    config_window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
