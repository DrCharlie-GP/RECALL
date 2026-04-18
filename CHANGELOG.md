# 学术证据知识库系统 — 重构版

本次重构共两轮改动。第一轮对原单文件版（约 2060 行）做了文件拆分、移除启发式分类、清理重复代码与补测试；第二轮针对库变大后的性能、LLM 调用鲁棒性、低置信度误报、修复阶段耗时做了优化。对外的 CLI 用法与旧版完全一致，可直接替换。

## 一、文件结构

```
.
├── evidence_kb.py        # 主入口（薄壳，调用 cli.main）
├── cli.py                # 命令行接口、参数解析、交互式提示
├── knowledge_base.py     # ChromaDB 证据知识库封装（查询、入库、统计）
├── extraction.py         # 证据-引文对抽取引擎（纯函数、零 I/O）
├── formatters.py         # 结果格式化与 CSV 导出
├── llm_providers.py      # 多厂商 LLM 与 Embedding API 统一接口
├── run_tests.py          # 极简测试运行器（不依赖 pytest）
├── README.md
└── tests/
    ├── conftest.py
    └── test_extraction.py  # 93 条回归测试
```

抽取引擎是独立的纯函数模块，不依赖 ChromaDB；知识库类专注于向量存储与检索；CLI 层只负责参数和用户交互。

## 二、第一轮改动

### 1. 移除启发式 `evidence_type` 分类

原版用关键词列表把每条证据分为支持性/对比性/方法性/背景性四类，准确性不高。重构后该字段被彻底移除，替代方案是查询时的关键词二次筛选，控制权还给用户。新增三个 CLI 参数：

- `--keywords "a,b,c"`：要求包含任一关键词（OR 关系）
- `--exclude-keywords "x,y"`：任一命中即剔除
- `--require-all-keywords`：与 `--keywords` 配合变为 AND 关系

不提供上述参数时，交互终端会打印简短提示邀请用户直接键入，免去编辑配置文件的麻烦。批处理场景可用 `--no-prompt` 禁用。实现上先从 ChromaDB 多取 `top_k × 5` 条候选再过滤，避免筛后数量不足。

### 2. 合并重复代码与清理死代码

`main()` 里两处近乎相同的 CSV 导出（约 60 行）抽为 `formatters.export_query_csv` 与 `export_article_csv`。删除了未被 CLI 调用的 `query_batch` 死函数。`ingest_file` 里 `detect_citation_style` 的重复调用已合并。`_find_best_paragraph_for_record` 的 10/4/3/1 魔数抽为命名常量。

### 3. 顺带修复的 bug

`_resolve_apa` 里原本把 `author_words[-1]` 当作姓氏，导致 "Prince et al., 2015" 取到 "al" 去匹配参考文献，所有 et al. 引用都解析失败。修正为取首作者姓 `author_words[0]`，在真实医学段落测试中匹配率由 3/7 提升到 7/7。

参考文献索引结构改为 `(first_author_surname_lower, year)` 元组键，`_resolve_apa` 在正常路径下 O(1) 命中，原来的 O(引文 × 参考文献) 复杂度被消除。

## 三、第二轮改动（本次新增）

### 1. 库变大后的性能优化

**`_store_records`** 原代码每次入库都 `collection.get()` 拉全量 ID 做去重检查，10000 条库时每次 ingest 都要扫 10000 个 ID。改为 `collection.get(ids=incoming_ids)` 只查询即将写入的那批 ID，复杂度从 O(N) 降为 O(k)。极老版本 ChromaDB 不支持 `ids` 参数时自动回退全量，保持兼容。

**`get_stats`** 原代码 `collection.get(include=["metadatas"])` 拉全表 metadata 做按来源分组——每条 metadata 约 2KB，10000 条就是 20MB 内存开销，且每次 `stats` 命令都重算。现在在 `kb_metadata.json` 里增量维护 `source_counts` 字典：`_store_records` 入库时累加、`remove_by_source` 删除时扣减。`get_stats` 直接读这个字段，校验计数总和与 ChromaDB `count()` 一致时返回，O(1) 内存 O(1) 时间。首次升级旧库（元数据里没有 `source_counts`）时会自动做一次全表扫描回填。也提供了 `rebuild_source_counts()` 方法用于手动重建。

**`export_csv`** 改为分页拉取，每页默认 2000 条。对万条以上的库，一次性 `get()` 的内存峰值会明显降低。ChromaDB 旧版不支持 `limit/offset` 时自动回退全量拉取。

### 2. LLM 调用鲁棒性：改用结构化 JSON

**`split_claims_with_llm`** 原协议是"每行一条论断"，LLM 偶尔会加编号、带前后缀，用 splitlines 硬切极其脆弱。新协议要求 LLM 返回 `{"claims": ["论断1", ...]}`，先走 `extract_first_json_object` 严格解析；失败时降级到旧的按行切分作为兼容兜底；再失败才退到基础标点拆句。这样 LLM 严格遵守协议时得到最好的结果，偶尔不遵守时也不至于崩溃。

**`enrich_with_llm`** 原协议是"每条以 `【第N条】` 开头"，`re.split` 反向切分在 LLM 不写序号或在解释里误用序号时会整批错位赋值。新协议要求返回 `{"1": "解释...", "2": "...", ...}`，按整数键对齐到批次里的具体记录。保留旧分隔符解析作为兼容兜底。

**JSON 工具公开**：原 `_extract_first_json_object` 重命名为公共 API `extract_first_json_object`，旧名作为别名保留。

### 3. 低置信度判定：从 OR 改为加权投票

原实现是六条规则的 OR 组合，任何一条命中即判为低置信度。问题是 `check_non_sentence_start` 检查"句子必须以大写或中文开头"——这会把 mRNA、pH、iPSC 这类合法的英文科学缩写开头句判成低置信度，无谓增加 LLM 修复调用。

新实现是加权投票：每条规则贡献一个权重（0.0-1.0），总分达到阈值才判为低置信度。默认权重：

| 规则 | 权重 | 说明 |
|------|------|------|
| `min_sentence_length` | 硬性下限 | 低于长度直接判死（权重 ∞） |
| `check_leading_punctuation` | 0.8 | 以标点开头，几乎肯定截断 |
| `check_abbreviation_tail` | 0.9 | 以 et al./e.g./i.e. 结尾，几乎肯定截断 |
| `check_trailing_separator` | 0.9 | 以逗号/分号/冒号结尾，几乎肯定截断 |
| `check_unbalanced_brackets` | 0.8 | 括号不配对，很可能截断 |
| `check_non_sentence_start` | 0.3 | 非标准句首，可能只是科学缩写 |

默认阈值 `low_confidence_threshold = 0.75`。其含义是：任何一条高权重规则（0.8 以上）单独命中即触发修复；低权重规则（0.3）单独命中不触发，但与其他信号叠加（如 0.3 + 0.8 = 1.1）仍能触发。

这样 mRNA 开头的合法句子（只命中 `non_sentence_start`，分数 0.3）不再被误判，但 "mRNA (but not expressed fully" 这种既小写开头又括号不配对（0.3 + 0.8 = 1.1）的真截断仍能被识别。权重和阈值都可在 `config.json` 调整。对旧版 `check_*: true/false` 布尔配置完全兼容：`True` 映射到默认权重，`False` 映射到 0。

新增调试辅助函数 `low_confidence_score(sentence, config)`，返回具体分数，便于理解某个句子为什么被判为低置信度。

### 4. 低置信度修复的并发化

原 `repair_low_confidence_records` 对每条低置信度记录串行调用 LLM——一篇长文献有 20 条低置信度证据时要跑 20 次 API 调用，耗时可能达数分钟。现在用 `ThreadPoolExecutor` 并发，默认 3 线程（从 `config.extraction.repair_workers` 读取，可调）。单条失败不影响其他条。`workers=1` 时走串行路径便于调试，`workers>1` 时才启用并发。并发时原地修改不同记录对象互不影响，线程安全。

## 四、测试覆盖

`tests/test_extraction.py` 共 **93 条测试**，全部通过。按主题分类：

- APA/数字/中文/混排引文正则（14 条）
- 句子跨度切分与缩写保护（8 条）
- 证据片段前向提取（4 条）
- 参考文献解析与 et al. 修复（6 条）
- 端到端抽取与去重（8 条）
- Markdown 清洗（6 条）
- 基础拆句（6 条）
- 关键词筛选（6 条）
- 加权投票新测试（7 条）：科学缩写不误报、加权累加触发、自定义阈值、自定义权重、旧布尔配置兼容
- JSON 工具与协议新测试（11 条）：JSON 提取的多种格式、拆句协议主路径、code fence、行分割回退、编号列表清理
- 并发修复新测试（5 条）：串行/并发等价、禁用 fallback、无效响应拒绝、workers 从 config 读取
- 配置兼容（若干条）

运行方式：

```bash
pytest tests/ -v              # 推荐（需 pip install pytest）
python3 run_tests.py          # 不依赖 pytest 的简易运行器
```

## 五、配置文件

首次运行 `init` 生成的默认配置（核心字段）：

```json
{
  "extraction": {
    "enable_llm_fallback": false,
    "repair_workers": 3,
    "low_confidence_threshold": 0.75,
    "low_confidence_rules": {
      "min_sentence_length": 20,
      "check_leading_punctuation": 0.8,
      "check_non_sentence_start": 0.3,
      "check_unbalanced_brackets": 0.8,
      "check_abbreviation_tail": 0.9,
      "check_trailing_separator": 0.9
    }
  }
}
```

旧版配置（布尔值）不需要手动迁移。`load_config` 会把默认里缺失的字段（`repair_workers`、`low_confidence_threshold`）自动补齐，旧的布尔值在运行时被 `get_extraction_config` 转换为默认权重。

## 六、用法示例

所有旧版命令继续有效。

关键词筛选（查询时指定）：

```bash
python evidence_kb.py query -t "dementia care coordination improves outcomes" \
    --keywords "integrated,coordination" --exclude-keywords "pilot"
```

交互式关键词提示（未提供参数时自动弹出）：

```bash
python evidence_kb.py query -t "some claim"
# 程序会打印简短提示，直接键入关键词即可
```

文章级核实 + 关键词筛选 + CSV 导出：

```bash
python evidence_kb.py query -f draft.md --split \
    --keywords "NHS,primary care" --csv verified.csv
```

开启 LLM 低置信度修复（需先在 config 里配好 `llm.provider` 和 API 密钥）：

```json
{"extraction": {"enable_llm_fallback": true, "repair_workers": 5}}
```

调整低置信度阈值（让判定更激进或更保守）：

```json
{"extraction": {"low_confidence_threshold": 0.5}}
```

## 七、数据迁移说明

ChromaDB 数据结构保持兼容，老数据可以继续查询使用。但因为新版 metadata 不再写入 `evidence_type`，新老数据会有字段差异——这不影响检索，`export` 导出的 CSV 也已去掉该列。

如果希望统一 schema，建议在方便时 `remove -s <来源>` 再重新 `ingest` 一次，让旧数据升级为新版。对 `source_counts` 元数据字段，升级后首次运行 `stats` 会自动扫描回填，无需手动操作。
