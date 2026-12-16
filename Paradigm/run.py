"""钢琴块 SSVEP 实验程序入口。

直接运行 `python run.py` 就进钢琴块窗口，模式（七键采集 / 频率校准 /
单目标随机 / Beta 连续）在窗口顶部的「模式」下拉里切，不用再回控制台选。

命令行参数仍然透传给 ssvep.py：

    python run.py --piano-calibrate        # 直接进频率校准（单独模式，不自动切采集）
    python run.py --piano --paradigm block # 先校准；可点「跳过校准，直接采集」，校准完自动进采集
    python run.py --piano-single-target-random
    python run.py --piano-single-target-random
    python run.py --piano-beta
    python run.py --with-monitor           # 四目标 + 响应监视器

git add .
git commit -m "更新说明"
git push
"""

import sys

from ssvep import main

if __name__ == "__main__":
    sys.exit(main())
