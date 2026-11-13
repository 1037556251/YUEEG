# -*- coding: utf-8 -*-
"""兼容旧启动路径；SSVEP 实现已合并到 ``ssvep.py``。"""

from ssvep import *  # noqa: F401,F403


if __name__ == "__main__":
    import sys

    sys.exit(main())
