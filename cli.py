#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cli.py — 命令行接口
====================

对外入口 main()。负责参数解析、交互式提示与命令分发，
不包含业务逻辑（业务逻辑在 knowledge_base.py 与 extraction.py）。

子命令:
    init     — 初始化配置文件
    config   — 查看配置或列出支持的厂商
    ingest   — 入库（支持 -i 单文件 / -d 文件夹）
    query    — 语义检索（支持 --split 文章级拆句与 --keywords 二次筛选）
    enrich   — LLM 生成语义解释
    export   — 导出知识库为 CSV
    stats    — 查看统计
    remove   — 按来源删除条目

关于 --keywords:
    由于已移除启发式的"引用类型"字段，用户可通过 --keywords 在查询阶段
    自由指定想要包含的关键词（OR 关系，可叠加 --require-all-keywords 变 AND），
    也可用 --exclude-keywords 排除不想要的词。未提供这两个参数时，
    若处于交互式终端会弹出简短提示，供用户直接键入（无需打开记事本）。
"""

import os
import sys
import json
import argparse

from llm_providers import (
    load_config, create_default_config, list_providers,
    DEFAULT_CONFIG_PATH,
)
from knowledge_base import EvidenceKnowledgeBase, DEFAULT_KB_DIR, DEFAULT_TOP_K
import formatters as fmt


# ============================================================
# 关键词筛选的交互式提示
# ============================================================

def _parse_keyword_arg(raw: str) -> list[str]:
    """把逗号或中文逗号分隔的关键词字符串解析为列表。"""
    if not raw:
        return []
    parts = []
    for chunk in raw.replace("，", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            parts.append(chunk)
    return parts


def prompt_keywords_if_needed(args) -> tuple[list[str], list[str]]:
    """
    根据命令行参数决定是否需要交互式询问关键词。

    返回:
        (keywords, exclude_keywords)

    规则:
        - 若用户已通过 --keywords / --exclude-keywords 指定，则直接采用
        - 若用户指定了 --no-prompt，则跳过交互
        - 若标准输入不是 tty（如管道、重定向），不打扰用户
        - 其余情况下打印简短提示，让用户直接键入
    """
    keywords = _parse_keyword_arg(args.keywords or "")
    exclude = _parse_keyword_arg(args.exclude_keywords or "")

    if keywords or exclude:
        return keywords, exclude
    if getattr(args, "no_prompt", False):
        return keywords, exclude
    if not sys.stdin.isatty():
        return keywords, exclude

    # 交互式提示
    print()
    print("─" * 60)
    print("[可选] 关键词二次筛选")
    print("─" * 60)
    print("您可以输入关键词对检索结果做进一步过滤。常见用法：")
    print("  对比性证据: however, contrast, unlike, challenged")
    print("  方法性证据: framework, validated, instrument, method")
    print("  背景性证据: review, extensive, established")
    print("  主题限定:   dementia, primary care, multimorbidity")
    print()
    print("多个关键词用逗号分隔；任一命中即保留（需全部命中请加 --require-all-keywords）。")
    print("直接回车跳过。")
    try:
        kw_in = input("需要包含的关键词 > ").strip()
        ex_in = input("需要排除的关键词（可选） > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return [], []

    keywords = _parse_keyword_arg(kw_in)
    exclude = _parse_keyword_arg(ex_in)
    if keywords or exclude:
        print(f"[信息] 将对结果做关键词筛选："
              f"包含={keywords or '无'}，排除={exclude or '无'}"
              f"{'，要求全部命中' if args.require_all_keywords else ''}")
    print("─" * 60)
    return keywords, exclude


# ============================================================
# argparse 构建
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="学术证据知识库系统（支持多厂商 API）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
首次使用:
  python evidence_kb.py init
  # 编辑 ~/.evidence_kb/config.json 填入 API 密钥
  python evidence_kb.py ingest -i paper.txt -s "Author (Year)"
  python evidence_kb.py query -t "需要找证据的论断"

批量入库:
  python evidence_kb.py ingest -d ./papers/
  python evidence_kb.py ingest -d ./papers/ --workers 4

文章级核实:
  python evidence_kb.py query -f article.txt --split --csv result.csv

关键词二次筛选（替代原 --type 字段）:
  python evidence_kb.py query -t "..." --keywords "however,contrast"
  python evidence_kb.py query -t "..." --exclude-keywords "pilot"
  不提供时，交互式终端会给出提示。

更多:
  python evidence_kb.py config --providers
  python evidence_kb.py stats
  python evidence_kb.py remove -s "Author (Year)"
        """
    )
    parser.add_argument("--kb-dir", default=DEFAULT_KB_DIR,
                        help=f"知识库存储路径 (默认: {DEFAULT_KB_DIR})")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                        help=f"配置文件路径 (默认: {DEFAULT_CONFIG_PATH})")
    sub = parser.add_subparsers(dest="command", help="可用命令")

    # init
    sub.add_parser("init", help="初始化配置文件（首次使用前运行一次）")

    # config
    pc = sub.add_parser("config", help="查看配置信息")
    pc.add_argument("--providers", action="store_true", help="列出所有支持的 API 厂商")
    pc.add_argument("--show", action="store_true", help="显示当前配置（隐藏密钥）")

    # ingest
    pi = sub.add_parser("ingest", help="从文献文本提取证据并入库")
    grp = pi.add_mutually_exclusive_group(required=True)
    grp.add_argument("-i", "--input", help="输入单个文本文件")
    grp.add_argument("-d", "--dir",
                     help="输入文件夹路径（批量处理其中所有匹配文件）")
    pi.add_argument("-s", "--source", default="",
                    help="来源标签（如 'Smith (2023)'），留空用文件名")
    pi.add_argument("--encoding", default="utf-8", help="文件编码")
    pi.add_argument("--style", default="auto",
                    choices=["auto", "apa", "numeric"], help="引文风格")
    pi.add_argument("--markdown", default="auto",
                    choices=["auto", "yes", "no"],
                    help="Markdown 预处理（auto=根据扩展名自动判断）")
    pi.add_argument("--workers", type=int, default=1,
                    help="并发线程数（默认 1 = 串行，建议 ≤ 4）")
    pi.add_argument("--extensions", default=".txt,.md,.markdown",
                    help="批量模式下处理的文件扩展名，逗号分隔")

    # query
    pq = sub.add_parser("query", help="语义检索匹配证据")
    pq.add_argument("-t", "--text", help="查询文本（单条论断或整段文字）")
    pq.add_argument("-f", "--file", help="查询文本文件（每行一条，或整篇文章）")
    pq.add_argument("-k", "--top-k", type=int, default=DEFAULT_TOP_K,
                    help=f"返回前 k 条 (默认: {DEFAULT_TOP_K})")
    pq.add_argument("--source", default=None, help="仅检索特定来源文献")
    pq.add_argument("--keywords", default=None,
                    help="关键词二次筛选（逗号分隔，OR 关系），"
                         "证据或上下文需包含任一关键词")
    pq.add_argument("--exclude-keywords", default=None,
                    help="关键词排除（逗号分隔），任一命中即剔除该证据")
    pq.add_argument("--require-all-keywords", action="store_true",
                    help="与 --keywords 配合，要求所有关键词同时出现（AND 关系）")
    pq.add_argument("--no-prompt", action="store_true",
                    help="禁用交互式关键词提示（适用于脚本批处理场景）")
    pq.add_argument("--csv", default=None, help="将结果输出为 CSV 文件")
    pq.add_argument("--split", action="store_true",
                    help="文章级拆句模式：将输入拆分为原子论断后逐句检索")
    pq.add_argument("--no-llm-split", action="store_true",
                    help="与 --split 配合，强制使用基础标点拆句（不调用 LLM）")

    # enrich
    pe = sub.add_parser("enrich", help="调用 LLM 为证据生成语义解释")
    pe.add_argument("-s", "--source", default=None, help="仅处理特定来源文献")
    pe.add_argument("--batch-size", type=int, default=5)
    pe.add_argument("--retry-rounds", type=int, default=2)
    pe.add_argument("--request-timeout", type=int, default=120)
    pe.add_argument("--overall-timeout", type=int, default=0)

    # export
    px = sub.add_parser("export", help="导出知识库为 CSV")
    px.add_argument("-o", "--output", default="evidence_library.csv")

    # stats
    sub.add_parser("stats", help="查看知识库统计")

    # remove
    pr = sub.add_parser("remove", help="删除指定来源的证据")
    pr.add_argument("-s", "--source", required=True)

    return parser


# ============================================================
# 命令处理器
# ============================================================

def _handle_init(args):
    create_default_config(args.config)
    print("\n请编辑配置文件，至少完成以下设置:")
    print("  1. embedding.provider — 选择 Embedding 方案")
    print("     推荐 'local_embedding'（本地运行，无需 API 密钥）")
    print("     或 'siliconflow_embedding'（云端，需 API 密钥）")
    print("  2. api_keys — 填入对应厂商的 API 密钥")
    print("  3. llm.provider — 选择 LLM 厂商（enrich 或低置信度 fallback 使用）")


def _handle_config(args):
    if args.providers:
        list_providers()
        return
    if args.show:
        config = load_config(args.config)
        safe_config = json.loads(json.dumps(config))
        for key in safe_config.get("api_keys", {}):
            val = safe_config["api_keys"][key]
            if val:
                safe_config["api_keys"][key] = val[:6] + "..." + val[-4:]
        print(json.dumps(safe_config, ensure_ascii=False, indent=2))
        return
    print(f"配置文件路径: {args.config}")
    if os.path.exists(args.config):
        print("状态: 已创建")
        config = load_config(args.config)
        print(f"Embedding 厂商: {config.get('embedding', {}).get('provider', '未设置')}")
        print(f"LLM 厂商: {config.get('llm', {}).get('provider', '未设置')}")
    else:
        print("状态: 未创建（请先运行 init 命令）")


def _handle_ingest(kb: EvidenceKnowledgeBase, args):
    if args.dir:
        extensions = tuple(
            e.strip() if e.strip().startswith('.') else f".{e.strip()}"
            for e in args.extensions.split(',')
        )
        kb.ingest_dir(
            dir_path=args.dir, encoding=args.encoding, style=args.style,
            markdown=args.markdown, workers=args.workers, extensions=extensions,
        )
    else:
        kb.ingest_file(
            input_path=args.input, source_label=args.source,
            encoding=args.encoding, style=args.style, markdown=args.markdown,
        )


def _handle_query(kb: EvidenceKnowledgeBase, args):
    # 获取查询文本
    if args.text:
        raw_text = args.text
    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            raw_text = f.read()
    else:
        print("[错误] 请提供 -t (文本) 或 -f (文件) 参数")
        return

    keywords, exclude_keywords = prompt_keywords_if_needed(args)

    if args.split:
        # 文章级拆句模式
        use_llm = not args.no_llm_split
        article_results = kb.query_article(
            text=raw_text, top_k=args.top_k, filter_source=args.source,
            keywords=keywords, exclude_keywords=exclude_keywords,
            require_all_keywords=args.require_all_keywords,
            use_llm_split=use_llm,
        )
        print(fmt.format_article_results(article_results, raw_text))
        if args.csv:
            fmt.export_article_csv(article_results, args.csv)
        return

    # 传统逐条查询模式
    if args.file:
        queries = [line.strip() for line in raw_text.split('\n') if line.strip()]
    else:
        queries = [raw_text]

    all_result_pairs = []
    for q in queries:
        results = kb.query(
            q, top_k=args.top_k, filter_source=args.source,
            keywords=keywords, exclude_keywords=exclude_keywords,
            require_all_keywords=args.require_all_keywords,
        )
        print(fmt.format_query_results(results, q))
        print()
        all_result_pairs.extend([(q, r) for r in results])

    if args.csv and all_result_pairs:
        fmt.export_query_csv(all_result_pairs, args.csv)


def _handle_enrich(kb: EvidenceKnowledgeBase, args):
    kb.enrich_with_llm(
        source_filter=args.source, batch_size=args.batch_size,
        retry_rounds=args.retry_rounds,
        request_timeout=args.request_timeout,
        overall_timeout=args.overall_timeout,
    )


def _handle_export(kb: EvidenceKnowledgeBase, args):
    kb.export_csv(args.output)


def _handle_stats(kb: EvidenceKnowledgeBase, args):
    stats = kb.get_stats()
    print(fmt.format_stats(stats))


def _handle_remove(kb: EvidenceKnowledgeBase, args):
    count = kb.remove_by_source(args.source)
    print(f"[信息] 已删除 {count} 条来自 '{args.source}' 的记录")


# ============================================================
# 入口
# ============================================================

def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # 不需要初始化知识库的命令
    if args.command == "init":
        _handle_init(args)
        return
    if args.command == "config":
        _handle_config(args)
        return

    # 需要初始化知识库的命令
    config = load_config(args.config)
    kb = EvidenceKnowledgeBase(kb_dir=args.kb_dir, config=config)

    dispatch = {
        "ingest": _handle_ingest,
        "query":  _handle_query,
        "enrich": _handle_enrich,
        "export": _handle_export,
        "stats":  _handle_stats,
        "remove": _handle_remove,
    }
    handler = dispatch.get(args.command)
    if handler:
        handler(kb, args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
