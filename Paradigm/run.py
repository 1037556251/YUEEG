"""SSVEP 检测程序入口。

默认启动四目标 SSVEP 检测；添加 --piano 可启动 C/F/G 钢琴块模式。
选择串口后点“开始”，一轮刺激结束会显示识别结果。
"""

import sys

from ssvep import main

if __name__ == "__main__":
    sys.exit(main())
po