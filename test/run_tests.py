#!/usr/bin/env python3
"""
run_tests.py — 极简测试运行器（不依赖 pytest）

真实使用时推荐 pytest：
    pip install pytest
    pytest tests/ -v
"""
import sys
import os
import traceback
import inspect

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 禁用 ChromaDB 的 import（测试只需要 extraction 和 keyword filter 部分）
# knowledge_base.apply_keyword_filter 是纯函数，不碰 ChromaDB，这部分能跑
# knowledge_base 模块顶层 import ChromaDB 相关的是懒加载，所以 import 本身没问题

from tests import test_extraction as t


def run():
    total = 0
    passed = 0
    failures = []

    for name, cls in inspect.getmembers(t, inspect.isclass):
        if not name.startswith("Test"):
            continue
        instance = cls()
        for mname, method in inspect.getmembers(instance, inspect.ismethod):
            if not mname.startswith("test_"):
                continue
            total += 1
            full_name = f"{name}.{mname}"
            try:
                method()
                passed += 1
                print(f"  ✓ {full_name}")
            except Exception as e:
                failures.append((full_name, traceback.format_exc()))
                print(f"  ✗ {full_name}  —  {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print(f"测试结果: {passed}/{total} 通过")
    if failures:
        print()
        print("失败详情:")
        for name, tb in failures:
            print(f"\n--- {name} ---")
            print(tb)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(run())
