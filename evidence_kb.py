#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evidence_kb.py — 学术证据知识库系统（主入口）
==============================================

本文件为向后兼容入口。实际实现已拆分至以下模块：

    extraction.py       — 证据-引文对抽取引擎（纯函数）
    knowledge_base.py   — ChromaDB 证据知识库封装
    formatters.py       — 结果格式化与 CSV 导出
    cli.py              — 命令行接口
    llm_providers.py    — 多厂商 LLM 与 Embedding API 统一接口

用法与旧版完全一致，例如:
    python evidence_kb.py init
    python evidence_kb.py ingest -i paper.txt -s "Author (Year)"
    python evidence_kb.py query -t "..." --keywords "however,contrast"
    python evidence_kb.py query -f article.txt --split --csv result.csv

主要变化（相对旧版）:
    1. 移除了启发式的"引用类型"字段（evidence_type）。
       查询时改用 --keywords / --exclude-keywords 参数做关键词二次筛选，
       或在交互终端按提示直接键入。
    2. 代码按职责拆分到多个模块，便于单独测试和维护。
    3. 修复了参考文献索引的 O(引文 × 参考文献) 复杂度问题。
    4. 合并了原 main() 中重复的 CSV 导出逻辑。
"""

from cli import main

if __name__ == "__main__":
    main()
