"""SSVEP 检测程序入口。

启动后直接进入检测界面：4 个 SSVEP 刺激目标，选择串口后点“开始”，
一轮刺激结束会显示识别到的频率与相关系数；不再有拼音输入与登录窗口。
"""

import sys

from ssvep import main

if __name__ == "__main__":
    sys.exit(main())
