#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
formatters.py — 结果格式化与 CSV 导出
======================================

集中处理所有展示层逻辑，供 CLI 使用：
    - format_query_results:   单条查询结果的文本报告
    - format_article_results: 文章级拆句查询的文本报告
    - format_stats:           知识库统计信息
    - export_query_csv:       统一的查询结果 CSV 导出
    - export_article_csv:     文章级查询的 CSV 导出

将导出逻辑集中在此，替代原 main() 中两处近乎重复的 CSV 写入代码。
"""

from typing import Optional

# 阈值常量在此处也引用一次，便于单独测试 formatters
# （真正生效的阈值以 knowledge_base.SIMILARITY_THRESHOLD_* 为准）
from knowledge_base import (
    SIMILARITY_THRESHOLD_STRONG,
    SIMILARITY_THRESHOLD_WEAK,
)


# ============================================================
# 文本报告
# ============================================================

def format_query_results(results: list[dict], query_text: str) -> str:
    """将单条查询结果格式化为可读文本。"""
    lines = [
        f"查询文本: {query_text}",
        f"匹配结果: {len(results)} 条",
        "=" * 70,
    ]
    for r in results:
        lines.append(f"\n#{r['rank']}  [{r['strength']}]  相似度: {r['similarity']}")
        lines.append(f"  证据原文: {r['evidence_text']}")
        lines.append(f"  引文标记: {r['citation_key']}")
        lines.append(f"  完整文献: {r['citation_full'][:120]}...")
        lines.append(f"  来源文献: {r['source_document']}")
    if not results:
        lines.append("\n  未找到相关证据。建议扩充知识库或调整查询文本。")
    return "\n".join(lines)


def format_stats(stats: dict) -> str:
    """格式化知识库统计信息。"""
    lines = [
        f"知识库路径: {stats['kb_dir']}",
        f"创建时间: {stats['created_at']}",
        f"证据总数: {stats['total_records']}",
    ]
    if "by_source" in stats:
        lines.append("\n按来源文献统计:")
        for src, count in stats["by_source"].items():
            lines.append(f"  {src}: {count} 条")
    return "\n".join(lines)


def format_article_results(article_results: list[dict], original_text: str) -> str:
    """将文章级查询结果格式化为可读文本报告。"""
    lines = ["文章级证据核实报告", "=" * 70]

    total_claims = len(article_results)
    strong_matches = sum(1 for r in article_results if r["has_strong_match"])
    weak_or_none = total_claims - strong_matches
    lines.append(f"原文长度: {len(original_text)} 字符")
    lines.append(f"拆分论断数: {total_claims}")
    lines.append(f"有强匹配证据: {strong_matches} 条")
    lines.append(f"缺乏强匹配: {weak_or_none} 条")
    lines.append("=" * 70)

    for i, item in enumerate(article_results, 1):
        claim = item["claim"]
        matches = item["matches"]
        best_sim = item["best_similarity"]

        if item["has_strong_match"]:
            status = "✓ 有证据支撑"
        elif best_sim >= SIMILARITY_THRESHOLD_WEAK:
            status = "△ 部分相关"
        else:
            status = "✗ 缺乏证据"

        lines.append(f"\n论断 [{i}/{total_claims}] {status}")
        lines.append(f"  「{claim}」")

        if matches:
            for m in matches[:3]:
                lines.append(
                    f"  → [{m['strength']}] 相似度 {m['similarity']} | "
                    f"{m['citation_key']} | {m['evidence_text'][:80]}..."
                )
        else:
            lines.append("  → 未找到相关证据")
    return "\n".join(lines)


# ============================================================
# CSV 导出（集中实现，替代原 main() 里两处重复的写入代码）
# ============================================================

def _write_csv(rows: list[dict], output_path: str) -> bool:
    """内部工具：将行数据写入 CSV，缺少 pandas 时打印警告并返回 False。"""
    try:
        import pandas as pd
    except ImportError:
        print("[警告] 导出 CSV 需要 pandas，请先 pip install pandas")
        return False
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    return True


def export_query_csv(
    query_result_pairs: list[tuple[str, dict]],
    output_path: str,
) -> bool:
    """
    导出传统逐条查询的结果。

    参数:
        query_result_pairs: [(查询文本, 匹配记录), ...]
    """
    if not query_result_pairs:
        return False
    rows = []
    for q_text, r in query_result_pairs:
        rows.append({
            "查询文本": q_text,
            "匹配排名": r["rank"],
            "相似度": r["similarity"],
            "匹配强度": r["strength"],
            "证据原文": r["evidence_text"],
            "引文标记": r["citation_key"],
            "完整参考文献": r["citation_full"],
            "来源文献": r["source_document"],
        })
    ok = _write_csv(rows, output_path)
    if ok:
        print(f"[信息] 查询结果已导出到 {output_path}")
    return ok


def export_article_csv(article_results: list[dict], output_path: str) -> bool:
    """
    导出文章级查询的结果（每个论断的所有匹配记录）。
    """
    if not article_results:
        return False
    rows = []
    for item in article_results:
        if item["matches"]:
            for m in item["matches"]:
                rows.append({
                    "原子论断": item["claim"],
                    "有强匹配": "是" if item["has_strong_match"] else "否",
                    "匹配排名": m["rank"],
                    "相似度": m["similarity"],
                    "匹配强度": m["strength"],
                    "证据原文": m["evidence_text"],
                    "引文标记": m["citation_key"],
                    "完整参考文献": m["citation_full"],
                    "来源文献": m["source_document"],
                })
        else:
            rows.append({
                "原子论断": item["claim"],
                "有强匹配": "否",
                "匹配排名": "",
                "相似度": "",
                "匹配强度": "",
                "证据原文": "(无匹配)",
                "引文标记": "",
                "完整参考文献": "",
                "来源文献": "",
            })
    ok = _write_csv(rows, output_path)
    if ok:
        print(f"\n[信息] 核实结果已导出到 {output_path}")
    return ok
