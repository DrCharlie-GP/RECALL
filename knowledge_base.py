#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
knowledge_base.py — ChromaDB 证据知识库封装
============================================

核心类 EvidenceKnowledgeBase 负责:
    - 入库:   ingest_file / ingest_dir / ingest_records
    - 查询:   query / query_article（支持关键词二次筛选）
    - 导出:   export_csv
    - 统计:   get_stats
    - 删除:   remove_by_source
    - 增强:   enrich_with_llm（LLM 生成语义解释）

与旧版相比的主要变化：
    - 不再存储启发式分类的 evidence_type 字段
    - 查询新增 keywords / exclude_keywords / require_all_keywords 参数
      用于做查询时的关键词二次筛选
"""

import os
import re
import sys
import csv
import json
import glob
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_providers import (
    load_config, LLMClient, EmbeddingClient,
    DEFAULT_CONFIG_PATH,
)
import extraction as ex


# ============================================================
# 常量
# ============================================================

DEFAULT_KB_DIR = os.path.join(Path.home(), ".evidence_kb")
COLLECTION_NAME = "evidence_store"
DEFAULT_TOP_K = 5

SIMILARITY_THRESHOLD_STRONG = 0.65
SIMILARITY_THRESHOLD_WEAK = 0.40


# ============================================================
# 关键词筛选辅助
# ============================================================

def apply_keyword_filter(
    results: list[dict],
    keywords: Optional[list[str]] = None,
    exclude_keywords: Optional[list[str]] = None,
    require_all: bool = False,
) -> list[dict]:
    """
    对检索结果做关键词二次筛选。

    参数:
        results: 检索结果列表（每条含 evidence_text、source_context 等字段）
        keywords: 需要包含的关键词；require_all=False 时 OR，True 时 AND
        exclude_keywords: 不允许包含的关键词，任一命中即剔除
        require_all: 是否要求 keywords 全部命中
    """
    if not keywords and not exclude_keywords:
        return results

    kw_lower = [k.lower().strip() for k in (keywords or []) if k.strip()]
    ex_lower = [k.lower().strip() for k in (exclude_keywords or []) if k.strip()]

    filtered = []
    for r in results:
        hay = (str(r.get("evidence_text", "")) + " " + str(r.get("source_context", ""))).lower()
        if kw_lower:
            hits = [kw in hay for kw in kw_lower]
            if require_all and not all(hits):
                continue
            if not require_all and not any(hits):
                continue
        if ex_lower and any(kw in hay for kw in ex_lower):
            continue
        filtered.append(r)
    return filtered


# ============================================================
# 知识库类
# ============================================================

class EvidenceKnowledgeBase:
    """基于 ChromaDB 的证据知识库。"""

    def __init__(self, kb_dir: str = DEFAULT_KB_DIR, config: Optional[dict] = None):
        self.kb_dir = kb_dir
        self.config = config or load_config()
        self._collection = None

        os.makedirs(kb_dir, exist_ok=True)
        self.meta_path = os.path.join(kb_dir, "kb_metadata.json")
        self.metadata = self._load_metadata()

        self._embedding_client: Optional[EmbeddingClient] = None
        self._llm_client: Optional[LLMClient] = None

    # ---- 元数据 ----

    def _load_metadata(self) -> dict:
        if os.path.exists(self.meta_path):
            with open(self.meta_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"sources": {}, "total_records": 0, "created_at": datetime.now().isoformat()}

    def _save_metadata(self):
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    # ---- 延迟初始化 ----

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        try:
            import chromadb
        except ImportError:
            print("[错误] 请先安装 chromadb: pip install chromadb")
            sys.exit(1)

        if self._embedding_client is None:
            self._embedding_client = EmbeddingClient(self.config)

        try:
            embedding_fn = self._embedding_client.get_chromadb_embedding_function()
        except Exception as e:
            print(f"[错误] Embedding 初始化失败: {e}")
            emb_provider = self.config.get("embedding", {}).get("provider", "")
            if emb_provider == "local_embedding":
                print("       如不想下载本地模型，可在 config.json 中切换为云端 embedding。")
            else:
                print("       请检查 config.json 中的 API 密钥配置。")
            sys.exit(1)

        db_path = os.path.join(self.kb_dir, "chroma_db")
        client = chromadb.PersistentClient(path=db_path)
        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        return self._collection

    def _get_llm(self) -> Optional[LLMClient]:
        if self._llm_client is None:
            self._llm_client = LLMClient(self.config)
        if self._llm_client.is_configured():
            return self._llm_client
        return None

    # ---- 入库 ----

    def ingest_file(
        self,
        input_path: str,
        source_label: str = "",
        encoding: str = "utf-8",
        style: str = "auto",
        markdown: str = "auto"
    ) -> int:
        """从单个文献文本文件提取证据并入库。"""
        if not source_label:
            source_label = os.path.basename(input_path)

        with open(input_path, 'r', encoding=encoding) as f:
            original_text = f.read()

        print(f"[信息] 读取文件: {input_path} ({len(original_text)} 字符)")

        is_markdown = False
        if markdown == "auto":
            ext_name = os.path.splitext(input_path)[1].lower()
            is_markdown = ext_name in ('.md', '.markdown', '.mkd', '.mdown')
        elif markdown == "yes":
            is_markdown = True

        def _run_extract(text_for_parse: str, label: str):
            body_text, references = ex.extract_reference_section(text_for_parse)
            detected = ex.detect_citation_style(body_text) if style == 'auto' else style
            # 将 detected 作为 precomputed_style 传入，避免重复计算
            records = ex.extract_evidence_pairs(
                body_text, references, source_label, style,
                precomputed_style=detected
            )
            print(
                f"[诊断] {label}: 正文 {len(body_text)} 字符，参考文献 {len(references)} 条，"
                f"检测风格 {detected}，提取 {len(records)} 条"
            )
            return body_text, references, records, detected

        chosen_label = "原文"
        body_text, references, records, _ = _run_extract(original_text, "原文提取")

        if is_markdown:
            cleaned_text = ex.strip_markdown(original_text)
            c_body, c_refs, c_records, _ = _run_extract(cleaned_text, "Markdown 清洗后提取")
            if len(c_records) > len(records):
                body_text, references, records = c_body, c_refs, c_records
                chosen_label = "Markdown 清洗后文本"
            print(f"[诊断] 本次采用: {chosen_label}")

        if records:
            records = ex.repair_low_confidence_records(
                records, body_text, self._get_llm(), self.config, verbose=True
            )

        print(f"[信息] 最终采用路线: {chosen_label}")
        print(f"[信息] 解析到 {len(references)} 条参考文献")
        print(f"[信息] 提取到 {len(records)} 条证据-引文对")

        if not records:
            print("[警告] 未提取到任何证据。建议检查参考文献标题、手动指定 --style apa、"
                  "或对 Markdown 试试 --markdown no")
            return 0

        new_count = self._store_records(records)
        print(f"[信息] 新入库 {new_count} 条（跳过 {len(records) - new_count} 条重复）")

        self.metadata["sources"][source_label] = {
            "file": input_path,
            "records_added": new_count,
            "ingested_at": datetime.now().isoformat()
        }
        self.metadata["total_records"] = self._get_collection().count()
        self._save_metadata()
        return new_count

    def ingest_dir(
        self,
        dir_path: str,
        encoding: str = "utf-8",
        style: str = "auto",
        markdown: str = "auto",
        workers: int = 1,
        extensions: tuple = (".txt", ".md", ".markdown", ".mkd", ".mdown")
    ) -> dict:
        """批量入库：遍历文件夹中的所有文献文件。"""
        dir_path = os.path.abspath(dir_path)
        if not os.path.isdir(dir_path):
            print(f"[错误] 目录不存在: {dir_path}")
            return {"total_files": 0, "total_records": 0, "results": []}

        files = []
        for ext_name in extensions:
            files.extend(glob.glob(os.path.join(dir_path, f"*{ext_name}")))
            files.extend(glob.glob(os.path.join(dir_path, "**", f"*{ext_name}"), recursive=True))
        files = sorted(set(files))

        if not files:
            print(f"[警告] 在 {dir_path} 中未找到匹配文件（扩展名: {extensions}）")
            return {"total_files": 0, "total_records": 0, "results": []}

        print(f"[信息] 找到 {len(files)} 个文件待处理")
        if workers > 1:
            print(f"[信息] 并发模式: {workers} 线程")

        summary = {"total_files": len(files), "total_records": 0, "results": []}

        def _process_one(filepath):
            fname = os.path.basename(filepath)
            source_label = os.path.splitext(fname)[0]
            try:
                count = self.ingest_file(
                    input_path=filepath, source_label=source_label,
                    encoding=encoding, style=style, markdown=markdown
                )
                return {"file": filepath, "source": source_label,
                        "records": count, "status": "成功"}
            except Exception as e:
                print(f"[错误] 处理 {fname} 失败: {e}")
                return {"file": filepath, "source": source_label,
                        "records": 0, "status": f"失败: {e}"}

        if workers <= 1:
            for i, filepath in enumerate(files, 1):
                print(f"\n--- [{i}/{len(files)}] ---")
                result = _process_one(filepath)
                summary["results"].append(result)
                summary["total_records"] += result["records"]
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_file = {executor.submit(_process_one, fp): fp for fp in files}
                for i, future in enumerate(as_completed(future_to_file), 1):
                    result = future.result()
                    summary["results"].append(result)
                    summary["total_records"] += result["records"]
                    print(f"  [{i}/{len(files)}] {result['source']}: "
                          f"{result['records']} 条 ({result['status']})")

        success = sum(1 for r in summary["results"] if r["status"] == "成功")
        failed = len(summary["results"]) - success
        print(f"\n{'='*50}")
        print(f"[汇总] 共 {len(files)} 个文件，成功 {success}，失败 {failed}")
        print(f"[汇总] 共入库 {summary['total_records']} 条证据")
        return summary

    def ingest_records(self, records: list[ex.EvidenceRecord]) -> int:
        new_count = self._store_records(records)
        self.metadata["total_records"] = self._get_collection().count()
        self._save_metadata()
        return new_count

    def _store_records(self, records: list[ex.EvidenceRecord]) -> int:
        collection = self._get_collection()
        if not records:
            return 0

        # 仅查询即将写入的 ID 是否已存在（O(k) 而非 O(N)）
        incoming_ids = [rec.record_id for rec in records]
        existing_ids: set[str] = set()
        if collection.count() > 0:
            try:
                existing_ids = set(collection.get(ids=incoming_ids)["ids"])
            except Exception:
                # 兼容极老版本 ChromaDB：回退到全表查询
                existing_ids = set(collection.get()["ids"])

        new_ids, new_docs, new_metas = [], [], []
        new_source_counts: dict[str, int] = {}
        for rec in records:
            if rec.record_id in existing_ids:
                continue
            new_ids.append(rec.record_id)
            new_docs.append(rec.evidence_text)
            new_metas.append({
                "citation_key": rec.citation_key,
                "citation_full": rec.citation_full[:500],
                "source_document": rec.source_document,
                "source_context": rec.source_context[:1500],
                "ingested_at": rec.ingested_at,
                "evidence_text": rec.evidence_text,
            })
            new_source_counts[rec.source_document] = new_source_counts.get(rec.source_document, 0) + 1

        if new_ids:
            batch_size = 100
            for i in range(0, len(new_ids), batch_size):
                collection.add(
                    ids=new_ids[i:i + batch_size],
                    documents=new_docs[i:i + batch_size],
                    metadatas=new_metas[i:i + batch_size]
                )

        # 增量更新元数据里的 source_counts，让 get_stats 免于全表扫描
        source_counts = self.metadata.setdefault("source_counts", {})
        for src, cnt in new_source_counts.items():
            source_counts[src] = source_counts.get(src, 0) + cnt

        return len(new_ids)

    # ---- 查询 ----

    def query(
        self,
        query_text: str,
        top_k: int = DEFAULT_TOP_K,
        filter_source: Optional[str] = None,
        keywords: Optional[list[str]] = None,
        exclude_keywords: Optional[list[str]] = None,
        require_all_keywords: bool = False,
    ) -> list[dict]:
        """
        语义检索。支持来源过滤与关键词二次筛选。

        当提供 keywords / exclude_keywords 时，会先从 ChromaDB 多取候选，
        再在应用层按关键词过滤，最后截取 top_k 条。
        """
        collection = self._get_collection()
        if collection.count() == 0:
            print("[警告] 知识库为空，请先使用 ingest 命令入库文献")
            return []

        where = None
        if filter_source:
            where = {"source_document": {"$eq": filter_source}}

        # 如果有关键词筛选，多取一些候选避免筛后数量不够
        need_post_filter = bool(keywords) or bool(exclude_keywords)
        fetch_k = min(top_k * 5 if need_post_filter else top_k, collection.count())

        query_params = {"query_texts": [query_text], "n_results": fetch_k}
        if where:
            query_params["where"] = where
        results = collection.query(**query_params)

        formatted = []
        if not results["ids"][0]:
            return formatted

        for i, _ in enumerate(results["ids"][0]):
            distance = results["distances"][0][i] if results["distances"] else 0
            similarity = 1 - distance
            meta = results["metadatas"][0][i]
            if similarity >= SIMILARITY_THRESHOLD_STRONG:
                strength = "强匹配"
            elif similarity >= SIMILARITY_THRESHOLD_WEAK:
                strength = "中等匹配"
            else:
                strength = "弱匹配"

            formatted.append({
                "rank": i + 1,
                "similarity": round(similarity, 4),
                "strength": strength,
                "evidence_text": meta.get("evidence_text", ""),
                "citation_key": meta.get("citation_key", ""),
                "citation_full": meta.get("citation_full", ""),
                "source_document": meta.get("source_document", ""),
                "source_context": meta.get("source_context", ""),
            })

        # 应用层关键词筛选
        if need_post_filter:
            formatted = apply_keyword_filter(
                formatted, keywords=keywords,
                exclude_keywords=exclude_keywords,
                require_all=require_all_keywords,
            )
            # 重新编号
            for i, r in enumerate(formatted, 1):
                r["rank"] = i

        return formatted[:top_k]

    def query_article(
        self,
        text: str,
        top_k: int = DEFAULT_TOP_K,
        filter_source: Optional[str] = None,
        keywords: Optional[list[str]] = None,
        exclude_keywords: Optional[list[str]] = None,
        require_all_keywords: bool = False,
        use_llm_split: bool = True,
    ) -> list[dict]:
        """
        文章级查询：先把整篇文本拆成原子论断，再逐句检索。
        """
        if use_llm_split:
            claims = ex.split_claims_with_llm(text, self._get_llm())
        else:
            claims = ex.split_sentences_basic(text)

        print(f"[信息] 文本已拆分为 {len(claims)} 个原子论断")
        for i, c in enumerate(claims, 1):
            print(f"  [{i}] {c}")

        article_results = []
        for claim in claims:
            matches = self.query(
                claim, top_k=top_k, filter_source=filter_source,
                keywords=keywords, exclude_keywords=exclude_keywords,
                require_all_keywords=require_all_keywords,
            )
            article_results.append({
                "claim": claim,
                "matches": matches,
                "has_strong_match": any(
                    m["similarity"] >= SIMILARITY_THRESHOLD_STRONG for m in matches
                ),
                "best_similarity": matches[0]["similarity"] if matches else 0.0,
            })
        return article_results

    # ---- 导出 ----

    def export_csv(self, output_path: str, encoding: str = "utf-8-sig",
                   page_size: int = 2000):
        """
        将整个知识库导出为 CSV。

        采用分页拉取（每次 page_size 条）降低内存峰值——对万条以上的库，
        一次性 get() 全量 metadata 的内存开销可观（几十 MB 到数百 MB）。
        """
        collection = self._get_collection()
        total = collection.count()
        if total == 0:
            print("[警告] 知识库为空")
            return

        field_order = [
            "证据原文", "引文标记", "完整参考文献", "来源文献",
            "语义解释", "所在上下文", "入库时间",
        ]

        def _meta_to_row(meta: dict) -> dict:
            return {
                "证据原文": meta.get("evidence_text", ""),
                "引文标记": meta.get("citation_key", ""),
                "完整参考文献": meta.get("citation_full", ""),
                "来源文献": meta.get("source_document", ""),
                "语义解释": meta.get("llm_interpretation", ""),
                "所在上下文": meta.get("source_context", ""),
                "入库时间": meta.get("ingested_at", ""),
            }

        # 尝试分页拉取；部分 ChromaDB 版本不支持 limit/offset，失败时退回全量
        pages = []
        use_paging = True
        try:
            for offset in range(0, total, page_size):
                chunk = collection.get(
                    limit=page_size, offset=offset, include=["metadatas"]
                )
                pages.append(chunk["metadatas"])
        except TypeError:
            use_paging = False

        if not use_paging:
            pages = [collection.get(include=["metadatas"])["metadatas"]]

        # 写入 CSV
        try:
            import pandas as pd
            all_rows = []
            for batch in pages:
                all_rows.extend(_meta_to_row(m) for m in batch)
            pd.DataFrame(all_rows, columns=field_order).to_csv(
                output_path, index=False, encoding=encoding
            )
        except ImportError:
            with open(output_path, 'w', newline='', encoding=encoding) as f:
                writer = csv.DictWriter(f, fieldnames=field_order)
                writer.writeheader()
                for batch in pages:
                    for meta in batch:
                        writer.writerow(_meta_to_row(meta))

        print(f"[信息] 已导出 {total} 条记录到 {output_path}"
              f"（分页: {'是' if use_paging else '否'}）")

    # ---- 统计 ----

    def get_stats(self) -> dict:
        collection = self._get_collection()
        total = collection.count()

        stats = {
            "total_records": total,
            "sources": self.metadata.get("sources", {}),
            "kb_dir": self.kb_dir,
            "created_at": self.metadata.get("created_at", ""),
        }

        if total == 0:
            return stats

        # 优先使用增量维护的 source_counts（O(1) 内存，避免全表 metadata 拉取）
        source_counts = self.metadata.get("source_counts")
        if source_counts:
            # 校验计数总和，若与 ChromaDB count 一致则直接使用
            if sum(source_counts.values()) == total:
                stats["by_source"] = dict(source_counts)
                return stats

        # 兜底：计数不一致或元数据缺失（旧库升级场景），做一次全表扫描并回填元数据
        all_data = collection.get(include=["metadatas"])
        rebuilt: dict[str, int] = {}
        for meta in all_data["metadatas"]:
            src = meta.get("source_document", "unknown")
            rebuilt[src] = rebuilt.get(src, 0) + 1
        stats["by_source"] = rebuilt
        self.metadata["source_counts"] = rebuilt
        self._save_metadata()
        return stats

    def rebuild_source_counts(self) -> dict[str, int]:
        """强制从 ChromaDB 重建 source_counts 索引（数据迁移或修复时使用）。"""
        collection = self._get_collection()
        all_data = collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in all_data["metadatas"]:
            src = meta.get("source_document", "unknown")
            counts[src] = counts.get(src, 0) + 1
        self.metadata["source_counts"] = counts
        self._save_metadata()
        return counts

    # ---- 删除 ----

    def remove_by_source(self, source_label: str) -> int:
        collection = self._get_collection()
        if collection.count() == 0:
            return 0

        all_data = collection.get(
            where={"source_document": {"$eq": source_label}},
            include=["metadatas"]
        )
        ids_to_delete = all_data["ids"]
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)

        if source_label in self.metadata.get("sources", {}):
            del self.metadata["sources"][source_label]
        # 同步更新增量计数
        source_counts = self.metadata.get("source_counts", {})
        if source_label in source_counts:
            del source_counts[source_label]
            self.metadata["source_counts"] = source_counts
        self.metadata["total_records"] = collection.count()
        self._save_metadata()
        return len(ids_to_delete)

    # ---- LLM 语义解释 ----

    def enrich_with_llm(
        self,
        source_filter: Optional[str] = None,
        batch_size: int = 5,
        retry_rounds: int = 2,
        request_timeout: int = 120,
        overall_timeout: int = 0,
    ) -> int:
        """对已入库的证据调用 LLM 生成语义解释。"""
        llm = self._get_llm()
        if llm is None:
            print("[错误] LLM 未配置。请在 config.json 中设置 LLM 厂商和 API 密钥。")
            print(f"       配置文件: {DEFAULT_CONFIG_PATH}")
            return 0

        collection = self._get_collection()
        if collection.count() == 0:
            print("[警告] 知识库为空")
            return 0

        get_params = {"include": ["metadatas"]}
        if source_filter:
            get_params["where"] = {"source_document": {"$eq": source_filter}}

        all_data = collection.get(**get_params)
        ids = all_data["ids"]
        metas = all_data["metadatas"]
        to_process = [
            (i, ids[i], metas[i])
            for i in range(len(ids))
            if not metas[i].get("llm_interpretation")
        ]

        if not to_process:
            print("[信息] 所有记录已有语义解释，无需处理。")
            return 0

        print(f"[信息] 待处理: {len(to_process)} 条（使用 {llm.provider} / {llm.model}）")

        system_prompt = (
            "你是一位学术文献分析专家。请对以下每条证据进行语境化解释，"
            "说明该证据在全文语境中的含义、为什么引用了对应文献、"
            "以及这条证据可以在什么研究场景下被引用。\n"
            "每条解释控制在 2-3 句话，使用中文。\n\n"
            "输出格式：严格返回 JSON 对象，键为条目编号字符串（\"1\"、\"2\" …），"
            "值为该条的中文解释。示例：\n"
            "{\"1\": \"该证据说明……\", \"2\": \"作者引用此文献以……\"}\n"
            "不要返回 JSON 以外的任何文字。"
        )

        def _is_overall_timeout(start_time: float) -> bool:
            return overall_timeout > 0 and (time.monotonic() - start_time) >= overall_timeout

        def _run_batch(batch):
            prompt_parts = []
            for j, (_, _, meta) in enumerate(batch):
                prompt_parts.append(
                    f"【第{j+1}条】\n"
                    f"证据原文：{meta.get('evidence_text', '')}\n"
                    f"引文来源：{meta.get('citation_key', '')}\n"
                    f"所在句/上下文：{meta.get('source_context', '')[:800]}...\n"
                )

            result = llm.chat("\n".join(prompt_parts), system_prompt,
                              request_timeout=request_timeout)

            # 主路径：严格 JSON 解析
            parsed = ex.extract_first_json_object(result)
            batch_processed = 0
            if parsed and isinstance(parsed, dict):
                for j, (_, rec_id, meta) in enumerate(batch):
                    key = str(j + 1)
                    val = parsed.get(key) or parsed.get(j + 1)
                    if val:
                        meta["llm_interpretation"] = str(val).strip()
                        collection.update(ids=[rec_id], metadatas=[meta])
                        batch_processed += 1
                if batch_processed > 0:
                    return batch_processed

            # 兼容路径：若 LLM 未返回 JSON，退回到旧的 【第N条】 分隔符切分
            interpretations = re.split(r'【第\d+条】', result)
            interpretations = [s.strip() for s in interpretations if s.strip()]
            for j, (_, rec_id, meta) in enumerate(batch):
                if j < len(interpretations):
                    meta["llm_interpretation"] = interpretations[j]
                    collection.update(ids=[rec_id], metadatas=[meta])
                    batch_processed += 1
            return batch_processed

        processed = 0
        failed_batches = []
        total_batches = (len(to_process) + batch_size - 1) // batch_size
        start_time = time.monotonic()

        for batch_index, batch_start in enumerate(range(0, len(to_process), batch_size), start=1):
            if _is_overall_timeout(start_time):
                print(f"[结束] 已达到整体超时时限（{overall_timeout}秒），停止执行。")
                break
            batch = to_process[batch_start:batch_start + batch_size]
            try:
                batch_processed = _run_batch(batch)
                processed += batch_processed
                print(f"  已处理 {min(batch_start + batch_size, len(to_process))}/{len(to_process)}")
            except Exception as e:
                print(f"  [警告] 第{batch_index}/{total_batches}批处理失败，已先跳过: {e}")
                failed_batches.append({
                    "batch_index": batch_index, "batch": batch,
                    "attempts": 0, "last_error": str(e)
                })
                continue

        if failed_batches and not _is_overall_timeout(start_time) and retry_rounds > 0:
            print(f"[信息] 首轮完成，开始补跑失败批次：{len(failed_batches)} 批，"
                  f"最多补跑 {retry_rounds} 轮")

        for round_index in range(1, retry_rounds + 1):
            if not failed_batches:
                break
            if _is_overall_timeout(start_time):
                print(f"[结束] 已达到整体超时时限（{overall_timeout}秒），停止补跑。")
                break
            remaining = []
            for item in failed_batches:
                if _is_overall_timeout(start_time):
                    print(f"[结束] 已达到整体超时时限（{overall_timeout}秒），停止补跑。")
                    remaining.append(item)
                    continue
                try:
                    batch_processed = _run_batch(item["batch"])
                    processed += batch_processed
                    item["attempts"] += 1
                    print(f"  [补跑第{round_index}轮] 第{item['batch_index']}/{total_batches}批成功")
                except Exception as e:
                    item["attempts"] += 1
                    item["last_error"] = str(e)
                    print(f"  [警告] [补跑第{round_index}轮] "
                          f"第{item['batch_index']}/{total_batches}批仍失败: {e}")
                    if item["attempts"] < retry_rounds:
                        remaining.append(item)
            failed_batches = remaining

        if failed_batches:
            print(f"[结束] 仍有 {len(failed_batches)} 批失败，已达到重试次数或超时时限。")
            for item in failed_batches:
                print(f"  - 第{item['batch_index']}/{total_batches}批；"
                      f"已补跑 {item['attempts']}/{retry_rounds} 轮；"
                      f"最后错误: {item['last_error']}")

        print(f"[信息] 完成，成功处理 {processed} 条")
        return processed
