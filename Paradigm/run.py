"""钢琴块 SSVEP 实验程序入口。

默认启动 C/F/G 钢琴块模式；也可使用 --piano-beta 或 --piano-single-target-random。
选择串口后点“开始”，一轮刺激结束会显示识别结果。

git add .
git commit -m "更新说明"
git push

"""

import sys

from ssvep import main

if __name__ == "__main__":
    sys.exit(main())
