# conftest.py — 让 pytest 能正确 import 项目模块
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
