#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extraction.py — 证据-引文对抽取引擎
====================================

纯函数模块，与数据库、CLI 解耦。职责是从学术文献原文中识别引文、
定位对应证据片段、解析参考文献，并在低置信度时调用 LLM 兜底修复。

主要导出:
    EvidenceRecord                        — 证据记录数据类
    strip_markdown(text)                  — Markdown 清洗（保护引文标记）
    detect_citation_style(text)           — 识别引文风格（apa / numeric / mixed）
    extract_reference_section(text)       — 分离正文与参考文献
    extract_evidence_pairs(...)           — 提取证据-引文对
    split_sentences_basic(text)           — 基础标点拆句
    split_claims_with_llm(text, llm)      — LLM 智能拆句（含主语补全）
    repair_low_confidence_records(...)    — 低置信度记录的 LLM 兜底修复
    is_low_confidence_sentence(...)       — 低置信度判定（供外部诊断）

设计说明:
    本模块不再维护启发式的引用类型分类（原 _classify_citation_type）。
    用户可在查询阶段通过关键词参数做二次筛选（见 knowledge_base.query）。
"""

import re
import json
import hashlib
from datetime import datetime
from dataclasses import dataclass
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# 正则常量
# ============================================================

# APA / Harvard 风格
_AUTHOR_FRAGMENT = r"[A-Z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff''\-]+(?:\s+[A-Z][A-Za-z''\-]+)*"
_ET_AL = r"(?:\s+et\s+al\.?|等)"
_YEAR = r"\d{4}[a-z]?"
_AND = r"(?:\s*[&,;]\s*|\s+and\s+)"
_SINGLE_APA = (
    rf"{_AUTHOR_FRAGMENT}(?:{_ET_AL})?"
    rf"(?:{_AND}{_AUTHOR_FRAGMENT}(?:{_ET_AL})?)*"
    rf",?\s*{_YEAR}"
)
PATTERN_APA = re.compile(
    rf"[（(]({_SINGLE_APA}(?:\s*;\s*{_SINGLE_APA})*)[）)]",
    re.UNICODE
)

# 温哥华 / 数字风格
PATTERN_NUMERIC = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")


# ============================================================
# 参考文献索引所用的魔数（抽出为命名常量，便于后续调整）
# ============================================================

# 段落相似度匹配中，各信号的加权分值
PARAGRAPH_SCORE_CITATION_HIT = 10   # 段落包含目标引文键
PARAGRAPH_SCORE_CONTEXT_HIT = 4     # 段落包含现有 source_context 的前缀片段
PARAGRAPH_SCORE_EVIDENCE_HIT = 3    # 段落包含现有 evidence_text 的前缀片段
PARAGRAPH_SCORE_LONG_ENOUGH = 1     # 段落达到一定长度，作为弱先验

# 低置信度判定的默认权重（0.0-1.0）
# 设计说明：
#   * min_sentence_length 是硬性下限，低于该长度直接判为低置信度（权重 ∞）
#   * leading_punctuation / abbreviation_tail / trailing_separator 几乎肯定是截断，权重较高
#   * unbalanced_brackets 权重略低于前三者（偶有正常数学表达含单括号）
#   * non_sentence_start 权重最低：英文段落中常见科学缩写开头（如 mRNA、pH、iPSC），
#     单条命中不应触发 LLM 修复；只有与其他信号叠加时才计入
_DEFAULT_LOW_CONF_RULES = {
    "min_sentence_length": 20,
    "check_leading_punctuation": 0.8,
    "check_non_sentence_start": 0.3,
    "check_unbalanced_brackets": 0.8,
    "check_abbreviation_tail": 0.9,
    "check_trailing_separator": 0.9,
}

# 加权总分达到此阈值即判为低置信度。默认 0.75 的含义：
#   * 任一高权重规则单独命中即触发（≥0.8）
#   * 多条低权重规则累加也能触发（例如 0.3 + 0.8 = 1.1）
_DEFAULT_LOW_CONF_THRESHOLD = 0.75

# 修复阶段并发 LLM 调用的默认线程数
_DEFAULT_REPAIR_WORKERS = 3


# ============================================================
# 数据结构
# ============================================================

@dataclass
class EvidenceRecord:
    """
    一条证据记录。

    与旧版相比移除了启发式 evidence_type 字段。如需按引用类型筛选，
    请在查询阶段使用 keywords / exclude_keywords 参数。
    """
    evidence_text: str        # 证据原文（引文前的最近分句）
    citation_key: str         # 行内引文标记，如 "Smith, 2023" 或 "[12]"
    citation_full: str        # 完整参考文献条目
    source_document: str      # 来源文献的标签（通常是文件名或自定义）
    source_context: str       # 证据所在的完整句
    ingested_at: str = ""     # 入库时间（ISO 格式）
    record_id: str = ""       # 基于内容的确定性 ID

    def __post_init__(self):
        if not self.ingested_at:
            self.ingested_at = datetime.now().isoformat()
        if not self.record_id:
            content_hash = hashlib.md5(
                f"{self.evidence_text}|{self.citation_key}".encode()
            ).hexdigest()[:12]
            self.record_id = f"ev_{content_hash}"


def refresh_record_id(rec: EvidenceRecord) -> None:
    """证据文本被 LLM 修复后，同步刷新记录 ID。"""
    content_hash = hashlib.md5(
        f"{rec.evidence_text}|{rec.citation_key}".encode()
    ).hexdigest()[:12]
    rec.record_id = f"ev_{content_hash}"


# ============================================================
# Markdown 清洗（保留引文占位符）
# ============================================================

def strip_markdown(text: str) -> str:
    """将 Markdown 文本转为纯文本，处理顺序确保不会误伤 APA/数字引文标记。"""
    _placeholders = {}
    _counter = [0]

    def _protect_citation(match):
        key = f"__CITE_PH_{_counter[0]}__"
        _placeholders[key] = match.group(0)
        _counter[0] += 1
        return key

    text = PATTERN_APA.sub(_protect_citation, text)
    text = PATTERN_NUMERIC.sub(_protect_citation, text)

    # YAML front matter
    text = re.sub(r'^---\s*\n.*?\n---\s*\n', '', text, flags=re.DOTALL)
    # 代码块（保留内容，去除围栏）
    text = re.sub(r'```[\w]*\n(.*?)```', r'\1', text, flags=re.DOTALL)
    # 行内代码
    text = re.sub(r'`([^`]+)`', r'\1', text)
    # 图片与链接
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'^\s*\[[^\]]+\]:\s+\S+.*$', '', text, flags=re.MULTILINE)
    # 标题
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # 粗体、斜体（顺序重要：先 ***，再 **，再 *）
    text = re.sub(r'\*{3}([^*]+)\*{3}', r'\1', text)
    text = re.sub(r'\*{2}([^*]+)\*{2}', r'\1', text)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    text = re.sub(r'_{3}([^_]+)_{3}', r'\1', text)
    text = re.sub(r'_{2}([^_]+)_{2}', r'\1', text)
    text = re.sub(r'(?<!\w)_([^_]+)_(?!\w)', r'\1', text)
    # 删除线、高亮
    text = re.sub(r'~~([^~]+)~~', r'\1', text)
    text = re.sub(r'==([^=]+)==', r'\1', text)
    # 列表与引用块
    text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*>\s?', '', text, flags=re.MULTILINE)
    # 水平线
    text = re.sub(r'^\s*[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)
    # HTML 标签与脚注
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\[\^[^\]]+\]', '', text)
    # 表格
    text = re.sub(r'^\s*\|?[\s\-:|]+\|[\s\-:|]*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\|', ' ', text)

    for key, original in _placeholders.items():
        text = text.replace(key, original)

    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ============================================================
# 引文风格检测
# ============================================================

def detect_citation_style(text: str) -> str:
    """根据正则命中数量判断引文风格。"""
    apa_count = len(PATTERN_APA.findall(text))
    num_count = len(PATTERN_NUMERIC.findall(text))
    if apa_count > 0 and num_count == 0:
        return "apa"
    elif num_count > 0 and apa_count == 0:
        return "numeric"
    elif apa_count > 0 and num_count > 0:
        return "mixed"
    return "unknown"


# ============================================================
# 参考文献解析（优化版：APA 用 (姓, 年份) 元组做索引）
# ============================================================

def extract_reference_section(text: str) -> tuple[str, dict]:
    """
    分离正文与参考文献区，并构建参考文献索引。

    返回:
        (body_text, references_dict)
        - 数字风格: references 键为字符串如 "1", "2"
        - APA 风格: references 键为元组 (first_author_surname_lower, year)
          当解析失败时回退到 entry[:80] 作为键
    """
    headers = [
        r'References?\s*\n', r'REFERENCES?\s*\n',
        r'Bibliography\s*\n', r'BIBLIOGRAPHY\s*\n',
        r'参考文献\s*\n', r'引用文献\s*\n',
        r'Works?\s+Cited\s*\n',
    ]

    ref_start = None
    ref_section = ""
    for header in headers:
        match = re.search(header, text)
        if match:
            ref_start = match.start()
            ref_section = text[match.end():]
            break

    if ref_start is None:
        return text, {}

    body_text = text[:ref_start]
    references: dict = {}

    # 先尝试数字编号格式
    numbered = re.compile(r'(?:^\[(\d+)\]|^(\d+)[\.\)]\s)', re.MULTILINE)
    matches = list(numbered.finditer(ref_section))

    if matches:
        for i, m in enumerate(matches):
            num = m.group(1) or m.group(2)
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(ref_section)
            ref_text = re.sub(r'\s+', ' ', ref_section[start:end].strip())
            references[num] = ref_text
    else:
        # APA 格式：按段落分割并建立 (姓, 年份) 索引
        entries = re.split(r'\n\s*\n|\n(?=[A-Z\u4e00-\u9fff])', ref_section)
        for entry in entries:
            entry = re.sub(r'\s+', ' ', entry.strip())
            if len(entry) < 10:
                continue
            author_match = re.match(
                r'([A-Z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\'\'\-]+)',
                entry
            )
            year_match = re.search(r'\(?(\d{4}[a-z]?)\)?', entry)
            if author_match and year_match:
                key = (author_match.group(1).lower(), year_match.group(1))
                references[key] = entry
            else:
                references[entry[:80]] = entry

    return body_text, references


# ============================================================
# 句子切分与跨度定位
# ============================================================

def _merge_short_lines(lines: list[str], min_length: int = 40) -> list[str]:
    """将被换行符打断的段落合并回完整段。"""
    merged = []
    buf = ""
    for line in lines:
        line = line.strip()
        if not line:
            if buf:
                merged.append(buf)
                buf = ""
            continue
        buf = (buf + " " + line).strip() if buf else line
    if buf:
        merged.append(buf)
    return merged


def _protect_nonterminal_periods(text: str) -> str:
    """
    将学术英文中常见的缩写句点替换为占位符，防止被误判为句末。
    用等长替换，保证原文索引不变。
    """
    placeholder = "∯"
    protected = text

    abbreviations = [
        "et al.", "e.g.", "i.e.", "cf.", "etc.", "vs.",
        "p.", "pp.", "Fig.", "Figs.", "Dr.", "Prof.", "Mr.", "Mrs.", "Ms.",
        "Inc.", "Ltd.", "No."
    ]
    for abbr in abbreviations:
        pattern = re.compile(re.escape(abbr), re.IGNORECASE)
        protected = pattern.sub(lambda m: m.group(0).replace(".", placeholder), protected)

    # 作者或机构首字母缩写
    protected = re.sub(r'\b([A-Z])\.(?=\s*[A-Z][a-z])', rf'\1{placeholder}', protected)
    protected = re.sub(r'\b([A-Z])\.(?=\s*[A-Z]\b)', rf'\1{placeholder}', protected)
    # 数字中的小数点
    protected = re.sub(r'(?<=\d)\.(?=\d)', placeholder, protected)

    return protected


def split_sentences_with_spans(text: str) -> list[tuple[str, int, int]]:
    """按中英文句末标点切分句子，保留每句在原文中的跨度。"""
    spans = []
    start = 0
    i = 0
    n = len(text)
    sentence_end = set('.!?。！？')
    protected = _protect_nonterminal_periods(text)

    while i < n:
        ch = protected[i]
        if ch in sentence_end:
            end = i + 1
            while end < n and protected[end] in '\"”\'）)]】』」 ':
                end += 1
            sent = text[start:end].strip()
            if sent:
                real_start = start
                while real_start < end and text[real_start].isspace():
                    real_start += 1
                spans.append((sent, real_start, end))
            start = end
        i += 1

    tail = text[start:].strip()
    if tail:
        real_start = start
        while real_start < n and text[real_start].isspace():
            real_start += 1
        spans.append((tail, real_start, n))
    return spans


def _get_sentence_for_position(text: str, position: int) -> tuple[str, int, int]:
    """返回包含指定位置的完整句子及其跨度。"""
    spans = split_sentences_with_spans(text)
    for sent, start, end in spans:
        if start <= position < end:
            return sent, start, end
    stripped = text.strip()
    return stripped, 0, len(text)


# ============================================================
# 低置信度判定与配置
# ============================================================

def get_extraction_config(config: Optional[dict] = None) -> dict:
    """
    读取 extraction 配置，缺失字段补默认值。

    兼容性处理:
        * 旧配置中 check_* 字段是布尔值时，True 映射到默认权重、False 映射到 0.0
        * 新配置中 check_* 字段可直接为浮点数权重
    """
    defaults = {
        "enable_llm_fallback": True,
        "repair_workers": _DEFAULT_REPAIR_WORKERS,
        "low_confidence_threshold": _DEFAULT_LOW_CONF_THRESHOLD,
        "low_confidence_rules": dict(_DEFAULT_LOW_CONF_RULES),
    }
    if not isinstance(config, dict):
        return defaults

    ext = config.get("extraction", {}) if isinstance(config.get("extraction"), dict) else {}
    merged = {
        "enable_llm_fallback": ext.get("enable_llm_fallback", defaults["enable_llm_fallback"]),
        "repair_workers": int(
            ext.get("repair_workers", defaults["repair_workers"]) or _DEFAULT_REPAIR_WORKERS
        ),
        "low_confidence_threshold": float(
            ext.get("low_confidence_threshold", defaults["low_confidence_threshold"])
        ),
        "low_confidence_rules": dict(defaults["low_confidence_rules"]),
    }

    user_rules = ext.get("low_confidence_rules", {}) if isinstance(ext.get("low_confidence_rules"), dict) else {}
    for key, val in user_rules.items():
        if key == "min_sentence_length":
            try:
                merged["low_confidence_rules"][key] = int(val or 0)
            except (TypeError, ValueError):
                pass
            continue
        # check_* 规则：布尔值兼容浮点权重
        if isinstance(val, bool):
            merged["low_confidence_rules"][key] = (
                _DEFAULT_LOW_CONF_RULES.get(key, 1.0) if val else 0.0
            )
        else:
            try:
                merged["low_confidence_rules"][key] = max(0.0, float(val))
            except (TypeError, ValueError):
                pass
    return merged


def low_confidence_score(sentence: str, config: Optional[dict] = None) -> float:
    """
    计算句子的低置信度加权分数。

    返回值:
        0.0  表示完全正常
        正数 表示可疑程度（越高越可疑）
        inf  表示空句或低于最小长度（硬性低置信度）
    """
    rules = get_extraction_config(config).get("low_confidence_rules", {})
    s = sentence.strip()
    if not s:
        return float("inf")

    min_len = int(rules.get("min_sentence_length", 20) or 0)
    if min_len > 0 and len(s) < min_len:
        return float("inf")

    def _w(key: str) -> float:
        v = rules.get(key, 0)
        if isinstance(v, bool):
            return _DEFAULT_LOW_CONF_RULES.get(key, 1.0) if v else 0.0
        try:
            return max(0.0, float(v))
        except (TypeError, ValueError):
            return 0.0

    score = 0.0
    if re.match(r'^[,;:，；：)\]】]\s*', s):
        score += _w("check_leading_punctuation")
    if not re.match(r"^[A-Z\u4e00-\u9fff\"“'\(（\[]", s):
        score += _w("check_non_sentence_start")
    if s.count("(") != s.count(")") or s.count("（") != s.count("）"):
        score += _w("check_unbalanced_brackets")
    if re.search(r'(?:et\s+al|p|pp|e\.g|i\.e)\.$', s, flags=re.IGNORECASE):
        score += _w("check_abbreviation_tail")
    if re.search(r'[,;:,;:]\s*$', s):
        score += _w("check_trailing_separator")
    return score


def is_low_confidence_sentence(sentence: str, config: Optional[dict] = None) -> bool:
    """
    判断句子提取结果是否可疑（加权投票制）。

    每条规则贡献一个权重，总分达到阈值才判为低置信度。这样可以避免英文
    科学缩写开头（mRNA、pH、iPSC 等）被单条弱规则误伤，同时保留对明显
    截断场景（缺括号、逗号结尾、et al. 结尾等）的敏感度。

    权重与阈值可通过 config.extraction.low_confidence_rules 与
    config.extraction.low_confidence_threshold 调整。
    """
    ext_cfg = get_extraction_config(config)
    threshold = float(ext_cfg.get("low_confidence_threshold", _DEFAULT_LOW_CONF_THRESHOLD))
    return low_confidence_score(sentence, config) >= threshold


# ============================================================
# 证据片段定位
# ============================================================

def _clean_clause_prefix(clause: str) -> str:
    """清理证据片段开头的连接词与多余标点。"""
    clause = clause.strip()
    clause = re.sub(r'^[—–\-,:;，。：；\s]+', '', clause).strip()
    clause = re.sub(r'^(?:and|but|or|so|yet|nor)\s+', '', clause, flags=re.IGNORECASE)
    clause = re.sub(r'^(?:以及|而且|并且|并|且|但|但是|然而|于是|因此)\s*', '', clause)
    return clause.strip()


def _extract_preceding_clause(sentence: str, relative_position: int) -> str:
    """在包含引文的完整句子内部，提取引文前最近的证据分句。"""
    before = sentence[:relative_position].rstrip()
    if not before:
        return ''

    # 优先：上一个引文括号之后
    cite_end_matches = list(re.finditer(r'[）)\]]', before))
    if cite_end_matches:
        last = cite_end_matches[-1]
        clause = _clean_clause_prefix(before[last.end():])
        if len(clause) >= 5:
            return clause

    # 其次：分号等强边界
    strong = list(re.finditer(r'[；;]', before))
    if strong:
        clause = _clean_clause_prefix(before[strong[-1].end():])
        if len(clause) >= 5:
            return clause

    # 再次：逗号、冒号等弱边界
    weak = list(re.finditer(r'[，,:：]', before))
    if weak:
        clause = _clean_clause_prefix(before[weak[-1].end():])
        if len(clause) >= 5:
            return clause

    return _clean_clause_prefix(before[-300:])


# ============================================================
# 主抽取流程
# ============================================================

def extract_evidence_pairs(
    text: str,
    references: dict,
    source_document: str = "",
    style: str = "auto",
    precomputed_style: Optional[str] = None
) -> list[EvidenceRecord]:
    """
    从正文中提取所有证据-引文对。

    参数:
        text: 正文文本（不含参考文献区）
        references: 参考文献索引（由 extract_reference_section 返回）
        source_document: 来源标签
        style: "auto" / "apa" / "numeric"
        precomputed_style: 已由上层计算的风格，可避免重复调用 detect_citation_style
    """
    if style == "auto":
        detected_style = precomputed_style if precomputed_style is not None else detect_citation_style(text)
    else:
        detected_style = style

    candidate_modes = []
    if detected_style in ("apa", "mixed"):
        candidate_modes.append("apa")
    if detected_style in ("numeric", "mixed"):
        candidate_modes.append("numeric")
    if not candidate_modes:
        candidate_modes = ["apa", "numeric"]

    results = []
    paragraphs = _merge_short_lines(text.split('\n'))

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph or len(paragraph) < 20:
            continue

        if "apa" in candidate_modes:
            results.extend(_extract_apa(paragraph, references, source_document))
        if "numeric" in candidate_modes:
            results.extend(_extract_numeric(paragraph, references, source_document))

    # 去重
    seen = set()
    unique = []
    for r in results:
        key = (r.evidence_text, r.citation_key)
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique


def _extract_apa(paragraph: str, references: dict, source_document: str) -> list[EvidenceRecord]:
    results = []
    for match in PATTERN_APA.finditer(paragraph):
        citation_content = match.group(1)
        cite_start = match.start()
        sentence, sent_start, _ = _get_sentence_for_position(paragraph, cite_start)
        relative_position = max(0, cite_start - sent_start)
        evidence = _extract_preceding_clause(sentence, relative_position)
        if not evidence or len(evidence.strip()) < 5:
            continue

        for cite in re.split(r'\s*;\s*', citation_content):
            cite = cite.strip()
            if not cite:
                continue
            resolved = _resolve_apa(cite, references)
            results.append(EvidenceRecord(
                evidence_text=evidence.strip(),
                citation_key=cite,
                citation_full=resolved,
                source_document=source_document,
                source_context=sentence.strip(),
            ))
    return results


def _extract_numeric(paragraph: str, references: dict, source_document: str) -> list[EvidenceRecord]:
    results = []
    for match in PATTERN_NUMERIC.finditer(paragraph):
        numbers_str = match.group(1)
        cite_start = match.start()
        sentence, sent_start, _ = _get_sentence_for_position(paragraph, cite_start)
        relative_position = max(0, cite_start - sent_start)
        evidence = _extract_preceding_clause(sentence, relative_position)
        if not evidence or len(evidence.strip()) < 5:
            continue

        numbers = _expand_range(numbers_str)
        for num in numbers:
            num_str = str(num)
            resolved = references.get(num_str, f"[{num_str}] (未找到)")
            results.append(EvidenceRecord(
                evidence_text=evidence.strip(),
                citation_key=f"[{num_str}]",
                citation_full=resolved,
                source_document=source_document,
                source_context=sentence.strip(),
            ))
    return results


def _resolve_apa(cite: str, references: dict) -> str:
    """
    使用 (姓, 年份) 元组索引做 O(1) 查询，失败时回退到线性扫描。

    说明: 首作者姓取正则匹配到的第一个词，这样既能正确处理单作者
    (如 "Smith, 2023")，也能正确处理 "et al." (如 "Prince et al., 2015"
    的姓取 "Prince" 而非 "al") 与多作者 ("Smith and Jones, 2020" 取 "Smith")。
    """
    author_m = re.match(r"([A-Z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff''\- ]+)", cite)
    year_m = re.search(r'(\d{4}[a-z]?)', cite)
    if not author_m or not year_m:
        return cite

    author_words = author_m.group(1).strip().split()
    # 取首作者姓（第一个词），与参考文献索引的构造方式保持一致
    author_first = author_words[0] if author_words else author_m.group(1)
    year = year_m.group(1)

    # 优化路径：元组键直接命中
    key = (author_first.lower(), year)
    if key in references:
        return references[key]

    # 回退：线性扫描字符串键（兼容解析失败的条目）
    for k, full_ref in references.items():
        if isinstance(k, tuple):
            continue
        if author_first in full_ref and year in full_ref:
            return full_ref

    return f"{cite} (未在参考文献区找到完整条目)"


def _expand_range(s: str) -> list[int]:
    """将 "1,3-5" 展开为 [1,3,4,5]。"""
    numbers = []
    for part in re.split(r'\s*,\s*', s):
        if re.search(r'[-–]', part):
            bounds = re.split(r'\s*[-–]\s*', part)
            try:
                numbers.extend(range(int(bounds[0]), int(bounds[1]) + 1))
            except (ValueError, IndexError):
                pass
        else:
            try:
                numbers.append(int(part.strip()))
            except ValueError:
                pass
    return numbers


# ============================================================
# 低置信度记录的 LLM 兜底修复
# ============================================================

def _find_best_paragraph_for_record(body_text: str, rec: EvidenceRecord) -> str:
    """
    在正文中寻找最可能对应当前记录的段落。评分基于引文键命中、
    上下文片段匹配、证据片段匹配与段落长度这几项加权。
    """
    paragraphs = _merge_short_lines(body_text.split('\n'))
    if not paragraphs:
        return rec.source_context or rec.evidence_text

    best_para = rec.source_context or rec.evidence_text
    best_score = -1
    context_hint = (rec.source_context or "")[:120]
    evidence_hint = (rec.evidence_text or "")[:80]

    for para in paragraphs:
        score = 0
        if rec.citation_key and rec.citation_key in para:
            score += PARAGRAPH_SCORE_CITATION_HIT
        if context_hint[:40] and context_hint[:40] in para:
            score += PARAGRAPH_SCORE_CONTEXT_HIT
        if evidence_hint[:30] and evidence_hint[:30] in para:
            score += PARAGRAPH_SCORE_EVIDENCE_HIT
        if len(para) > 80:
            score += PARAGRAPH_SCORE_LONG_ENOUGH
        if score > best_score:
            best_score = score
            best_para = para

    return best_para


def extract_first_json_object(text: str) -> Optional[dict]:
    """从 LLM 返回文本中抓取第一个合法的 JSON 对象。"""
    if not text:
        return None

    text = text.strip()
    candidates = [text]
    fenced = re.findall(r'```json\s*(\{.*?\})\s*```', text, flags=re.DOTALL)
    candidates.extend(fenced)
    brace = re.search(r'(\{.*\})', text, flags=re.DOTALL)
    if brace:
        candidates.append(brace.group(1))

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


# 保留旧名以兼容内部其他调用
_extract_first_json_object = extract_first_json_object


def repair_low_confidence_records(
    records: list[EvidenceRecord],
    body_text: str,
    llm_client,
    config: Optional[dict] = None,
    verbose: bool = True,
    workers: Optional[int] = None,
) -> list[EvidenceRecord]:
    """
    对规则抽取后仍"像是被截断"的低置信度记录，尝试用 LLM 修复句边界。

    参数:
        records: 待检查的记录列表（原地修改）
        body_text: 原文正文
        llm_client: llm_providers.LLMClient 实例（可为 None）
        config: 全局配置字典
        verbose: 是否打印诊断信息
        workers: 并发线程数；默认从 config.extraction.repair_workers 读取（默认 3）

    返回:
        修复后的记录列表（与入参同一对象）
    """
    ext_cfg = get_extraction_config(config)
    low_conf = [r for r in records if is_low_confidence_sentence(r.source_context, config)]

    if not low_conf:
        return records

    if not ext_cfg.get("enable_llm_fallback", True):
        if verbose:
            print(f"[诊断] 发现 {len(low_conf)} 条低置信度上下文，但 config 已关闭 LLM fallback。")
        return records

    if verbose:
        print(f"[诊断] 发现 {len(low_conf)} 条低置信度上下文，尝试修复句边界。")

    if llm_client is None or not llm_client.is_configured():
        if verbose:
            print("[诊断] 未配置可用 LLM，保留规则结果。")
        return records

    # 决定并发数
    effective_workers = workers if workers is not None else ext_cfg.get("repair_workers", _DEFAULT_REPAIR_WORKERS)
    try:
        effective_workers = max(1, int(effective_workers))
    except (TypeError, ValueError):
        effective_workers = _DEFAULT_REPAIR_WORKERS

    system_prompt = (
        "你是学术写作中的引文定位助手。\n"
        "任务：给定一个段落和一个目标引文键，只做定位，不做总结。\n"
        "请返回 JSON 对象，格式固定为："
        "{\"citation_sentence\": \"...\", \"evidence_span\": \"...\"}\n"
        "其中：citation_sentence 必须是包含目标引文的完整句子；"
        "evidence_span 必须是该引文在该句中直接对应的最小证据片段。\n"
        "不要返回 JSON 以外的任何文字。"
    )

    def _repair_one(rec: EvidenceRecord) -> bool:
        paragraph = _find_best_paragraph_for_record(body_text, rec)
        if not paragraph:
            return False
        user_prompt = (
            f"目标引文键：{rec.citation_key}\n"
            f"段落：\n{paragraph}\n\n"
            "请只返回 JSON。"
        )
        try:
            result = llm_client.chat(user_prompt, system_prompt)
        except Exception:
            return False

        parsed = extract_first_json_object(result)
        if not parsed:
            return False
        citation_sentence = str(parsed.get("citation_sentence", "")).strip()
        evidence_span = str(parsed.get("evidence_span", "")).strip()
        if not citation_sentence or not evidence_span:
            return False
        if rec.citation_key and rec.citation_key not in citation_sentence:
            return False
        if len(evidence_span) < 5:
            return False

        # 原地修改；不同 rec 对象之间互不影响，线程安全
        rec.source_context = citation_sentence
        rec.evidence_text = evidence_span
        refresh_record_id(rec)
        return True

    repaired = 0
    if effective_workers <= 1:
        # 串行路径，便于调试与日志阅读
        for rec in low_conf:
            if _repair_one(rec):
                repaired += 1
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_rec = {executor.submit(_repair_one, rec): rec for rec in low_conf}
            for future in as_completed(future_to_rec):
                try:
                    if future.result():
                        repaired += 1
                except Exception:
                    continue

    if verbose:
        if repaired:
            print(f"[诊断] 低置信度修复成功 {repaired}/{len(low_conf)} 条"
                  f"（并发线程: {effective_workers}）。")
        else:
            print("[诊断] 低置信度修复未产生可用更新，保留规则结果。")

    return records


# ============================================================
# 拆句（用于文章级查询）
# ============================================================

def split_sentences_basic(text: str) -> list[str]:
    """
    基础标点拆句。按中英文句末标点切分，对较长分句再按逗号二次切分。
    不做主语补全。
    """
    text = text.strip()
    if not text:
        return []

    major_splits = re.split(r'(?<=[。；;！!？?\.])\s*', text)
    major_splits = [s.strip() for s in major_splits if s.strip()]

    MIN_CLAUSE_LEN = 15
    results = []
    for sent in major_splits:
        sub_clauses = re.split(r'(?<=[，,])\s*', sent)
        sub_clauses = [c.strip() for c in sub_clauses if c.strip()]
        if len(sub_clauses) <= 1:
            results.append(sent)
            continue
        if all(len(c) >= MIN_CLAUSE_LEN for c in sub_clauses):
            results.extend(sub_clauses)
        else:
            results.append(sent)
    return results


def split_claims_with_llm(text: str, llm_client) -> list[str]:
    """
    调用 LLM 把文本拆分为独立的原子论断，自动补全省略的主语。
    通过严格 JSON 协议返回，避免解析脆弱。LLM 不可用时退化为基础标点拆句。
    """
    if llm_client is None or not llm_client.is_configured():
        print("[信息] LLM 未配置，使用基础标点拆句（无主语补全）")
        return split_sentences_basic(text)

    system_prompt = (
        "你是一位学术文本分析专家。请将用户输入的文本拆分为独立的、语义完整的"
        "原子论断（atomic claims）。\n\n"
        "规则：\n"
        "1. 每个论断必须是一个可独立理解的完整句子。\n"
        "2. 如果原文中某个分句省略了主语、宾语或其他关键成分，"
        "必须根据上下文自动补全，使其成为独立可理解的句子。\n"
        "3. 不要改变原文的事实含义，不要添加原文没有的信息。\n"
        "4. 纯粹的过渡性语句（如'如下所述''综上所述'）可以丢弃。\n"
        "5. 保留数字、比例、年份等具体信息。\n\n"
        "输出格式：严格返回 JSON 对象，格式为 {\"claims\": [\"论断1\", \"论断2\", ...]}\n"
        "示例输入：癌症是世界上最主要的致死性疾病，每年有超过2000万人罹患。\n"
        "示例输出：{\"claims\": [\"癌症是世界上最主要的致死性疾病\", "
        "\"每年有超过2000万人罹患癌症\"]}\n"
        "不要返回 JSON 以外的任何文字。"
    )

    MAX_CHARS_PER_CALL = 3000
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

    all_claims: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) + 1 > MAX_CHARS_PER_CALL and buffer:
            all_claims.extend(_call_llm_split(buffer, llm_client, system_prompt))
            buffer = para
        else:
            buffer = (buffer + "\n" + para).strip() if buffer else para
    if buffer:
        all_claims.extend(_call_llm_split(buffer, llm_client, system_prompt))

    if not all_claims:
        print("[警告] LLM 拆句返回空结果，退化为基础拆句")
        return split_sentences_basic(text)
    return all_claims


def _call_llm_split(text: str, llm_client, system_prompt: str) -> list[str]:
    """
    单次 LLM 拆句调用。优先按 JSON 协议解析，失败时回退到行分割，
    再失败则使用基础标点拆句。
    """
    try:
        result = llm_client.chat(text, system_prompt)
    except Exception as e:
        print(f"  [警告] LLM 拆句调用失败: {e}")
        return split_sentences_basic(text)

    # 路径一：严格 JSON 解析
    parsed = extract_first_json_object(result)
    if parsed and isinstance(parsed.get("claims"), list):
        cleaned = [str(c).strip() for c in parsed["claims"] if str(c).strip()]
        cleaned = [c for c in cleaned if len(c) >= 5]
        if cleaned:
            return cleaned

    # 路径二：旧的行分割作为兼容兜底（应对 LLM 偶尔不遵守 JSON 格式）
    lines = [line.strip() for line in result.strip().split('\n') if line.strip()]
    cleaned = []
    for line in lines:
        line = re.sub(r'^\d+[\.\)、]\s*', '', line)
        line = re.sub(r'^[-—·•]\s*', '', line)
        line = re.sub(r'^[\"\'\{\}\[\],]+|[\"\'\{\}\[\],]+$', '', line)
        line = line.strip()
        if line and len(line) >= 5 and not line.startswith("{") and not line.startswith("}"):
            cleaned.append(line)
    if cleaned:
        return cleaned

    # 路径三：完全失败，交给基础拆句
    return split_sentences_basic(text)
