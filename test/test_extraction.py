#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_extraction.py — 证据抽取引擎的回归测试
==============================================

覆盖场景：
    * APA 单引、并列引、et al.、中文作者
    * 数字引用与区间展开
    * 中英缩写干扰（et al., e.g., i.e., Dr., 小数点）
    * 句子跨度定位
    * 证据片段前向提取（分号、逗号、上一引文边界）
    * 参考文献索引（元组键、数字键、fallback）
    * Markdown 清洗保留引文标记
    * 低置信度判定
    * 基础拆句

运行:  pytest tests/ -v
"""

import extraction as ex

try:
    import pytest  # noqa: F401
except ImportError:
    pass  # 没有 pytest 时仍可用 run_tests.py 跑


# ============================================================
# 引文风格检测
# ============================================================

class TestDetectCitationStyle:
    def test_apa_only(self):
        assert ex.detect_citation_style("Text (Smith, 2023).") == "apa"

    def test_numeric_only(self):
        assert ex.detect_citation_style("Text [1].") == "numeric"

    def test_mixed(self):
        assert ex.detect_citation_style("A (Smith, 2023) and B [1].") == "mixed"

    def test_unknown(self):
        assert ex.detect_citation_style("No citation here.") == "unknown"


# ============================================================
# APA 正则
# ============================================================

class TestApaPattern:
    def test_single_author(self):
        matches = ex.PATTERN_APA.findall("Study shows X (Smith, 2023).")
        assert matches == ["Smith, 2023"]

    def test_et_al(self):
        matches = ex.PATTERN_APA.findall("Prior work (Smith et al., 2023).")
        assert "Smith et al., 2023" in matches

    def test_two_authors_and(self):
        matches = ex.PATTERN_APA.findall("Result (Smith and Jones, 2020).")
        assert matches and "Smith" in matches[0] and "Jones" in matches[0]

    def test_two_authors_ampersand(self):
        matches = ex.PATTERN_APA.findall("Finding (Smith & Jones, 2020).")
        assert matches and "2020" in matches[0]

    def test_semicolon_joined(self):
        matches = ex.PATTERN_APA.findall(
            "Multiple sources (Smith, 2020; Jones, 2021)."
        )
        # 外层匹配一次，里面分号分隔
        assert len(matches) == 1
        assert "Smith" in matches[0] and "Jones" in matches[0]

    def test_chinese_author(self):
        matches = ex.PATTERN_APA.findall("研究表明 (张三, 2023)。")
        assert matches and "2023" in matches[0]

    def test_chinese_parens(self):
        matches = ex.PATTERN_APA.findall("Text（Smith, 2023）。")
        assert matches == ["Smith, 2023"]


# ============================================================
# 数字引用
# ============================================================

class TestNumericPattern:
    def test_single(self):
        assert ex.PATTERN_NUMERIC.findall("See [1].") == ["1"]

    def test_range(self):
        assert ex.PATTERN_NUMERIC.findall("See [1-3].") == ["1-3"]

    def test_list(self):
        assert ex.PATTERN_NUMERIC.findall("See [1,3,5].") == ["1,3,5"]

    def test_mixed_range_list(self):
        assert ex.PATTERN_NUMERIC.findall("See [1,3-5,7].") == ["1,3-5,7"]


class TestExpandRange:
    def test_single(self):
        assert ex._expand_range("1") == [1]

    def test_range(self):
        assert ex._expand_range("1-3") == [1, 2, 3]

    def test_list(self):
        assert ex._expand_range("1,3,5") == [1, 3, 5]

    def test_mixed(self):
        assert ex._expand_range("1,3-5,7") == [1, 3, 4, 5, 7]


# ============================================================
# 缩写保护与句子切分
# ============================================================

class TestProtectNonterminalPeriods:
    def test_et_al(self):
        # "et al." 后的句点应被保护，不作为句末
        protected = ex._protect_nonterminal_periods("Smith et al. reported.")
        assert "et al∯" in protected or "et al." not in protected.replace("∯", ".")[:-1]

    def test_eg(self):
        protected = ex._protect_nonterminal_periods("See e.g. this work.")
        assert "e∯g∯" in protected

    def test_decimal(self):
        protected = ex._protect_nonterminal_periods("Value is 3.14 here.")
        assert "3∯14" in protected

    def test_initials(self):
        protected = ex._protect_nonterminal_periods("Author J. K. Smith wrote.")
        assert "J∯" in protected


class TestSplitSentencesWithSpans:
    def test_basic(self):
        text = "First sentence. Second one. Third."
        spans = ex.split_sentences_with_spans(text)
        assert len(spans) == 3

    def test_preserves_position(self):
        text = "Hello world. How are you?"
        spans = ex.split_sentences_with_spans(text)
        for sent, start, end in spans:
            assert text[start:end].strip() == sent.strip()

    def test_et_al_not_split(self):
        # "Smith et al. reported" 不应被切成两句
        text = "Smith et al. reported X (Smith et al., 2023). Next sentence."
        spans = ex.split_sentences_with_spans(text)
        # 应该正好 2 句
        assert len(spans) == 2

    def test_chinese_period(self):
        text = "第一句。第二句。"
        spans = ex.split_sentences_with_spans(text)
        assert len(spans) == 2


# ============================================================
# 证据片段前向提取
# ============================================================

class TestExtractPrecedingClause:
    def test_comma_boundary(self):
        sentence = "In contrast, studies show improved outcomes (Smith, 2023)."
        pos = sentence.index("(")
        clause = ex._extract_preceding_clause(sentence, pos)
        assert "improved outcomes" in clause

    def test_semicolon_boundary(self):
        sentence = "Results varied; outcomes were positive (Smith, 2023)."
        pos = sentence.index("(")
        clause = ex._extract_preceding_clause(sentence, pos)
        assert "outcomes were positive" in clause
        assert "Results varied" not in clause

    def test_previous_citation_boundary(self):
        # 前面有一个引文，应取其后到当前引文之间的内容
        sentence = ("Some prior work (Jones, 2020) showed Y, "
                    "but newer data indicate Z (Smith, 2023).")
        pos = sentence.rindex("(")
        clause = ex._extract_preceding_clause(sentence, pos)
        assert "newer data indicate Z" in clause
        assert "Jones" not in clause

    def test_cleans_leading_conjunction(self):
        sentence = "and this finding is reported (Smith, 2023)."
        pos = sentence.index("(")
        clause = ex._extract_preceding_clause(sentence, pos)
        assert not clause.lower().startswith("and ")


# ============================================================
# 参考文献解析
# ============================================================

class TestExtractReferenceSection:
    def test_numeric_format(self):
        text = (
            "Body text [1].\n\n"
            "References\n\n"
            "[1] Smith J. A study. J. 2023;1:1-10.\n"
            "[2] Jones B. Another. J. 2022;2:20-30.\n"
        )
        body, refs = ex.extract_reference_section(text)
        assert "[1]" in body
        assert "References" not in body
        assert "1" in refs and "2" in refs
        assert "Smith" in refs["1"]

    def test_apa_format_tuple_key(self):
        text = (
            "Body (Smith, 2023).\n\n"
            "References\n\n"
            "Smith, J. (2023). A study. Journal, 1, 1-10.\n"
            "Jones, B. (2022). Another. Journal, 2, 20-30.\n"
        )
        body, refs = ex.extract_reference_section(text)
        # 应该有元组键
        tuple_keys = [k for k in refs if isinstance(k, tuple)]
        assert len(tuple_keys) >= 1
        # (姓, 年份) 形式
        assert ("smith", "2023") in refs or any(
            k[0] == "smith" and k[1] == "2023" for k in tuple_keys
        )

    def test_no_reference_section(self):
        text = "Just body text with (Smith, 2023)."
        body, refs = ex.extract_reference_section(text)
        assert body == text
        assert refs == {}

    def test_chinese_header(self):
        text = "正文 (张三, 2023)。\n\n参考文献\n\n张三. (2023). 文章. 期刊.\n"
        body, refs = ex.extract_reference_section(text)
        assert "参考文献" not in body
        assert len(refs) >= 1


# ============================================================
# 端到端抽取
# ============================================================

class TestExtractEvidencePairs:
    def test_apa_basic(self):
        body = "Studies show improved outcomes (Smith, 2023)."
        refs = {("smith", "2023"): "Smith, J. (2023). A study. Journal, 1, 1."}
        records = ex.extract_evidence_pairs(body, refs, "test_doc", style="apa")
        assert len(records) == 1
        r = records[0]
        assert "improved outcomes" in r.evidence_text
        assert r.citation_key == "Smith, 2023"
        assert "Smith, J." in r.citation_full
        assert r.source_document == "test_doc"

    def test_numeric_basic(self):
        body = "Prior work confirms this [1]."
        refs = {"1": "[1] Smith J. Study. J. 2023."}
        records = ex.extract_evidence_pairs(body, refs, "test", style="numeric")
        assert len(records) == 1
        assert records[0].citation_key == "[1]"

    def test_numeric_range_expansion(self):
        body = "Multiple studies agree [1-3]."
        refs = {"1": "Ref 1", "2": "Ref 2", "3": "Ref 3"}
        records = ex.extract_evidence_pairs(body, refs, "test", style="numeric")
        assert len(records) == 3
        keys = {r.citation_key for r in records}
        assert keys == {"[1]", "[2]", "[3]"}

    def test_apa_semicolon_multi(self):
        body = "Two studies found X (Smith, 2020; Jones, 2021)."
        refs = {
            ("smith", "2020"): "Smith 2020 ref",
            ("jones", "2021"): "Jones 2021 ref",
        }
        records = ex.extract_evidence_pairs(body, refs, "test", style="apa")
        assert len(records) == 2

    def test_mixed_style_auto(self):
        body = "First (Smith, 2023). Second [1]."
        refs = {
            ("smith", "2023"): "Smith 2023 ref",
            "1": "Numeric 1 ref",
        }
        records = ex.extract_evidence_pairs(body, refs, "test", style="auto")
        keys = {r.citation_key for r in records}
        assert "Smith, 2023" in keys
        assert "[1]" in keys

    def test_deduplication(self):
        body = "Same point (Smith, 2023). Same point (Smith, 2023)."
        refs = {("smith", "2023"): "ref"}
        records = ex.extract_evidence_pairs(body, refs, "test", style="apa")
        # 相同证据+相同引文应当去重
        assert len(records) == 1

    def test_no_evidence_record_has_type_field(self):
        """确认新版 EvidenceRecord 不再含 evidence_type 字段"""
        body = "Result reported (Smith, 2023)."
        refs = {("smith", "2023"): "ref"}
        records = ex.extract_evidence_pairs(body, refs, "test", style="apa")
        assert records
        assert not hasattr(records[0], "evidence_type")

    def test_resolve_apa_et_al(self):
        """et al. 引用应正确匹配到参考文献（取首作者姓，非 'al'）"""
        body = "Projected to triple by 2050 (Prince et al., 2015)."
        refs = {("prince", "2015"): "Prince, M., Wimo, A. (2015). World Report."}
        records = ex.extract_evidence_pairs(body, refs, "test", style="apa")
        assert records
        assert "World Report" in records[0].citation_full

    def test_resolve_apa_multiauthor_and(self):
        """多作者 'A and B' 格式应用首作者姓匹配"""
        body = "Consensus exists (Smith and Jones, 2020)."
        refs = {("smith", "2020"): "Smith, J., Jones, B. (2020). Paper."}
        records = ex.extract_evidence_pairs(body, refs, "test", style="apa")
        assert records
        assert "Paper" in records[0].citation_full


# ============================================================
# Markdown 清洗
# ============================================================

class TestStripMarkdown:
    def test_preserves_apa_citation(self):
        md = "## Heading\n\nText here (Smith, 2023)."
        out = ex.strip_markdown(md)
        assert "(Smith, 2023)" in out
        assert "##" not in out

    def test_preserves_numeric_citation(self):
        md = "**Bold** text [1]."
        out = ex.strip_markdown(md)
        assert "[1]" in out
        assert "**" not in out

    def test_strips_bold_italic(self):
        md = "This is **bold** and *italic*."
        out = ex.strip_markdown(md)
        assert "bold" in out and "italic" in out
        assert "*" not in out

    def test_strips_code_fences(self):
        md = "Before\n```python\ncode here\n```\nAfter"
        out = ex.strip_markdown(md)
        assert "```" not in out
        assert "code here" in out

    def test_strips_links_keeps_text(self):
        md = "See [this paper](https://example.com) for details."
        out = ex.strip_markdown(md)
        assert "this paper" in out
        assert "https" not in out

    def test_strips_yaml_frontmatter(self):
        md = "---\ntitle: X\n---\nContent (Smith, 2023)."
        out = ex.strip_markdown(md)
        assert "title" not in out
        assert "(Smith, 2023)" in out


# ============================================================
# 低置信度判定
# ============================================================

class TestIsLowConfidence:
    def test_empty(self):
        assert ex.is_low_confidence_sentence("")

    def test_too_short(self):
        assert ex.is_low_confidence_sentence("X.")

    def test_leading_punctuation(self):
        assert ex.is_low_confidence_sentence(", this is broken")

    def test_trailing_comma(self):
        assert ex.is_low_confidence_sentence("This sentence ends oddly,")

    def test_abbreviation_tail(self):
        assert ex.is_low_confidence_sentence(
            "The work was reported by Smith et al."
        )

    def test_unbalanced_brackets(self):
        assert ex.is_low_confidence_sentence(
            "The result (Smith reported a finding"
        )

    def test_normal_sentence_ok(self):
        assert not ex.is_low_confidence_sentence(
            "Studies consistently demonstrate improved outcomes across settings."
        )

    def test_config_disables_check(self):
        cfg = {
            "extraction": {
                "low_confidence_rules": {
                    "check_trailing_separator": False,
                    "min_sentence_length": 0,
                }
            }
        }
        # 关掉 trailing separator 检查，短句阈值设为 0
        assert not ex.is_low_confidence_sentence(
            "A normal looking claim here,", config=cfg
        )


# ============================================================
# 加权投票（新）
# ============================================================

class TestWeightedLowConfidence:
    def test_lowercase_scientific_start_not_flagged(self):
        """英文科学缩写小写开头（如 mRNA/pH/iPSC）不应单独被判低置信度。"""
        assert not ex.is_low_confidence_sentence(
            "mRNA levels increased significantly across the sampled tissues."
        )
        assert not ex.is_low_confidence_sentence(
            "pH was maintained at 7.4 throughout the experiment."
        )

    def test_weighted_combination_triggers(self):
        """多条规则命中累加后可超过默认阈值 0.75。"""
        # non_sentence_start (0.3) + unbalanced_brackets (0.8) = 1.1
        assert ex.is_low_confidence_sentence("mRNA (but not expressed fully")

    def test_score_is_zero_for_clean_sentence(self):
        score = ex.low_confidence_score(
            "Studies consistently demonstrate improved outcomes across settings."
        )
        assert score == 0.0

    def test_score_is_infinity_for_empty(self):
        import math
        assert math.isinf(ex.low_confidence_score(""))
        assert math.isinf(ex.low_confidence_score("short"))

    def test_custom_threshold(self):
        """用户可降低阈值使更多句子被判可疑。"""
        cfg = {
            "extraction": {
                "low_confidence_threshold": 0.2,
            }
        }
        # non_sentence_start 权重 0.3 > 0.2，单独即命中
        assert ex.is_low_confidence_sentence("mRNA is a small molecule now.", config=cfg)

    def test_custom_weight(self):
        """用户可提高某条规则的权重。"""
        cfg = {
            "extraction": {
                "low_confidence_rules": {
                    "check_non_sentence_start": 0.9,
                }
            }
        }
        assert ex.is_low_confidence_sentence("mRNA is a small molecule now.", config=cfg)

    def test_legacy_boolean_config_still_works(self):
        """旧版 check_*: True/False 配置应继续有效。"""
        cfg = {
            "extraction": {
                "low_confidence_rules": {
                    "check_trailing_separator": True,  # 旧格式布尔值
                }
            }
        }
        assert ex.is_low_confidence_sentence("Text ends with comma,", config=cfg)

        cfg2 = {
            "extraction": {
                "low_confidence_rules": {
                    "check_trailing_separator": False,
                }
            }
        }
        assert not ex.is_low_confidence_sentence("Text ends with comma,", config=cfg2)


# ============================================================
# JSON 工具函数
# ============================================================

class TestExtractFirstJsonObject:
    def test_plain_json(self):
        obj = ex.extract_first_json_object('{"a": 1, "b": 2}')
        assert obj == {"a": 1, "b": 2}

    def test_json_in_code_fence(self):
        obj = ex.extract_first_json_object('前置说明\n```json\n{"k": "v"}\n```')
        assert obj == {"k": "v"}

    def test_json_embedded_in_text(self):
        obj = ex.extract_first_json_object('Here is the result: {"ok": true}.')
        assert obj == {"ok": True}

    def test_invalid_returns_none(self):
        assert ex.extract_first_json_object("") is None
        assert ex.extract_first_json_object("no json here at all") is None

    def test_backward_compat_alias(self):
        """内部旧名 _extract_first_json_object 应仍可用"""
        assert ex._extract_first_json_object('{"x": 1}') == {"x": 1}


# ============================================================
# LLM 拆句 JSON 协议
# ============================================================

class FakeLLM:
    """模拟 LLM 客户端用于测试，可预设返回文本。"""
    def __init__(self, response: str):
        self.response = response
        self.provider = "fake"
        self.model = "fake"

    def is_configured(self) -> bool:
        return True

    def chat(self, prompt, system_prompt="", request_timeout=120) -> str:
        return self.response


class TestSplitClaimsLLMProtocol:
    def test_json_protocol_primary(self):
        llm = FakeLLM('{"claims": ["论断一完整的句子", "论断二也是完整句子"]}')
        result = ex.split_claims_with_llm("原始文本", llm)
        assert result == ["论断一完整的句子", "论断二也是完整句子"]

    def test_json_with_code_fence(self):
        llm = FakeLLM('```json\n{"claims": ["第一句完整句子内容", "第二句完整句子内容"]}\n```')
        result = ex.split_claims_with_llm("原始文本", llm)
        assert len(result) == 2

    def test_fallback_to_line_split(self):
        """LLM 未返回 JSON 时，退回旧的按行切分"""
        llm = FakeLLM("第一条独立论断\n第二条独立论断")
        result = ex.split_claims_with_llm("原始文本", llm)
        assert len(result) == 2
        assert "第一条独立论断" in result

    def test_numbered_list_fallback(self):
        llm = FakeLLM("1. 第一条独立论断内容\n2. 第二条独立论断内容")
        result = ex.split_claims_with_llm("原始文本", llm)
        assert any("第一条" in c for c in result)
        # 编号前缀应被清理
        assert not any(c.startswith("1.") for c in result)

    def test_empty_response_fallback_to_basic_split(self):
        llm = FakeLLM("")
        result = ex.split_claims_with_llm(
            "第一句话非常完整且长。第二句话同样完整。", llm
        )
        # 退化为基础拆句
        assert len(result) >= 2

    def test_no_llm_uses_basic_split(self):
        """无 LLM 时直接走基础拆句"""
        result = ex.split_claims_with_llm(
            "第一句话非常完整且长。第二句话同样完整。", None
        )
        assert len(result) >= 2


# ============================================================
# 低置信度修复：并发与配置
# ============================================================

class FakeLLMDynamic:
    """可根据 prompt 动态返回的假 LLM，用于测试修复逻辑。"""
    def __init__(self, response_fn):
        self.response_fn = response_fn
        self.provider = "fake"
        self.model = "fake"
        self.call_count = 0

    def is_configured(self):
        return True

    def chat(self, prompt, system_prompt="", request_timeout=120):
        self.call_count += 1
        return self.response_fn(prompt)


class TestRepairLowConfidence:
    def _build_truncated_record(self, i: int) -> ex.EvidenceRecord:
        return ex.EvidenceRecord(
            evidence_text="断",
            citation_key=f"Author{i}, 2023",
            citation_full="ref",
            source_document="doc",
            source_context=f", 截断的残破上下文{i}",
        )

    def _build_body_text(self, n: int) -> str:
        # 每个引文键都需要出现在正文中，否则 _find_best_paragraph_for_record 匹配分数为 0
        return "\n\n".join(
            f"较长的完整段落 (Author{i}, 2023) 后续还有更多描述性文字。"
            for i in range(n)
        )

    def _dynamic_llm(self):
        import json as _json
        import re as _re

        def _respond(prompt: str) -> str:
            # 支持半角冒号和全角冒号，用 \n 限定范围避免贪婪匹配
            m = _re.search(r'目标引文键[:：]\s*(.+?)\n', prompt)
            cite = m.group(1).strip() if m else "Unknown, 2023"
            return _json.dumps({
                "citation_sentence": f"完整修复句子 ({cite}).",
                "evidence_span": "已修复的证据片段"
            }, ensure_ascii=False)
        return FakeLLMDynamic(_respond)

    def test_repair_serial(self):
        """串行路径：workers=1 时逐条修复。"""
        llm = self._dynamic_llm()
        recs = [self._build_truncated_record(i) for i in range(3)]
        body = self._build_body_text(3)
        ex.repair_low_confidence_records(
            recs, body_text=body, llm_client=llm,
            config=None, verbose=False, workers=1,
        )
        assert llm.call_count == 3
        for r in recs:
            assert r.source_context.startswith("完整修复")
            assert r.evidence_text == "已修复的证据片段"

    def test_repair_concurrent(self):
        """并发路径：workers=3 时仍能正确修复所有记录。"""
        llm = self._dynamic_llm()
        recs = [self._build_truncated_record(i) for i in range(6)]
        body = self._build_body_text(6)
        ex.repair_low_confidence_records(
            recs, body_text=body, llm_client=llm,
            config=None, verbose=False, workers=3,
        )
        assert llm.call_count == 6
        for r in recs:
            assert r.source_context.startswith("完整修复")

    def test_repair_respects_disabled_fallback(self):
        """配置关闭 LLM fallback 时，即使发现低置信度也不调用 LLM。"""
        llm = self._dynamic_llm()
        recs = [self._build_truncated_record(0)]
        body = self._build_body_text(1)
        cfg = {"extraction": {"enable_llm_fallback": False}}
        ex.repair_low_confidence_records(
            recs, body_text=body, llm_client=llm,
            config=cfg, verbose=False,
        )
        assert llm.call_count == 0
        # 记录未被修复
        assert recs[0].source_context.startswith(",")

    def test_repair_rejects_invalid_response(self):
        """LLM 返回不含 citation_key 的内容时应被拒绝，不覆盖原记录。"""
        def _bad_response(prompt):
            return '{"citation_sentence": "完整句子但不含目标引文键.", "evidence_span": "foo"}'
        llm = FakeLLMDynamic(_bad_response)
        recs = [self._build_truncated_record(0)]
        body = self._build_body_text(1)
        ex.repair_low_confidence_records(
            recs, body_text=body, llm_client=llm,
            config=None, verbose=False, workers=1,
        )
        # 不合法响应被拒绝，原 source_context 应保留
        assert recs[0].source_context.startswith(",")

    def test_repair_workers_from_config(self):
        """未显式指定 workers 时，从 config 读取 repair_workers。"""
        llm = self._dynamic_llm()
        recs = [self._build_truncated_record(i) for i in range(4)]
        body = self._build_body_text(4)
        cfg = {"extraction": {"repair_workers": 2}}
        ex.repair_low_confidence_records(
            recs, body_text=body, llm_client=llm, config=cfg, verbose=False
        )
        # 功能上与并发一致，所有记录都应被修复
        assert llm.call_count == 4


# ============================================================
# 基础拆句
# ============================================================

class TestSplitSentencesBasic:
    def test_empty(self):
        assert ex.split_sentences_basic("") == []

    def test_single(self):
        assert ex.split_sentences_basic("Just one sentence.") == ["Just one sentence."]

    def test_multiple(self):
        result = ex.split_sentences_basic("First one. Second one. Third one.")
        assert len(result) == 3

    def test_chinese(self):
        result = ex.split_sentences_basic("第一句话完整。第二句话也完整。")
        assert len(result) == 2

    def test_long_comma_clauses_split(self):
        # 逗号分隔且每段足够长，应该被进一步拆分
        text = "首先是一个较长的分句描述背景，其次是另一个较长的分句陈述结果。"
        result = ex.split_sentences_basic(text)
        assert len(result) >= 2

    def test_short_comma_clauses_preserved(self):
        # 短逗号分句不应被拆
        text = "A, b, c, d, e."
        result = ex.split_sentences_basic(text)
        assert len(result) == 1


# ============================================================
# 关键词筛选（knowledge_base 层但这里顺带测）
# ============================================================

class TestKeywordFilter:
    def test_no_filter(self):
        from knowledge_base import apply_keyword_filter
        items = [{"evidence_text": "foo", "source_context": "bar"}]
        assert apply_keyword_filter(items) == items

    def test_or_filter(self):
        from knowledge_base import apply_keyword_filter
        items = [
            {"evidence_text": "contains however", "source_context": ""},
            {"evidence_text": "plain text", "source_context": ""},
        ]
        kept = apply_keyword_filter(items, keywords=["however"])
        assert len(kept) == 1

    def test_and_filter(self):
        from knowledge_base import apply_keyword_filter
        items = [
            {"evidence_text": "however and contrast", "source_context": ""},
            {"evidence_text": "only however", "source_context": ""},
        ]
        kept = apply_keyword_filter(
            items, keywords=["however", "contrast"], require_all=True
        )
        assert len(kept) == 1

    def test_exclude(self):
        from knowledge_base import apply_keyword_filter
        items = [
            {"evidence_text": "pilot study", "source_context": ""},
            {"evidence_text": "definitive trial", "source_context": ""},
        ]
        kept = apply_keyword_filter(items, exclude_keywords=["pilot"])
        assert len(kept) == 1
        assert "pilot" not in kept[0]["evidence_text"]

    def test_matches_source_context_too(self):
        from knowledge_base import apply_keyword_filter
        items = [
            {"evidence_text": "plain", "source_context": "however context"},
        ]
        kept = apply_keyword_filter(items, keywords=["however"])
        assert len(kept) == 1

    def test_case_insensitive(self):
        from knowledge_base import apply_keyword_filter
        items = [{"evidence_text": "HOWEVER", "source_context": ""}]
        assert apply_keyword_filter(items, keywords=["however"])
