# 学术证据知识库系统 — 使用指南

这是一个帮助学术写作者在本地维护"证据-引文"知识库的命令行工具。简单说，它做的是一件事：把您自己读过的文献变成一个可以反向检索的证据池，写作时拿一句话去问它"我之前读到过支持这个观点的证据吗，是哪一篇哪一段"。它不替代联网 LLM 或 Zotero，解决的是另一个问题——在您亲自筛选过的文献范围内做快速、可追溯的证据核实。

## 系统能做什么

假设您正在写一篇关于痴呆照护者服务利用的综述。过去半年您读了 50 篇相关文献，现在坐下来动笔。写到"照护者负担与非计划医疗服务使用呈正相关"这句时，您凭印象记得 Schulz 团队有一篇文章支持这个观点，但不记得是哪一篇、也记不清原文的具体表述。传统做法是翻 Zotero 笔记或者 Ctrl+F 找 PDF。这个系统让您直接在命令行里输入这句话，几秒钟内返回知识库里最相关的几条证据原文、对应的引文标记（如 "Schulz et al., 2020"）和完整参考文献条目。

再换一个场景。您用 Claude 或 GPT 起草了一段文献综述，共 15 句话，每句话都带着某种论断。您想知道其中哪些句子能在您已读的文献里找到直接支撑、哪些是 LLM 编造出来的。这个系统的文章级核实模式（`--split`）会把整段文字拆成独立论断，逐句在知识库里检索，输出一份标注了每句"有证据支撑 / 部分相关 / 缺乏证据"的报告。这是目前联网 LLM 做不了的事——它不知道哪些文献是您这位研究者认可的证据池。

## 核心工作流

整个系统围绕三个动作展开。第一个是 `ingest`（入库），把读过的文献变成知识库里的证据记录。第二个是 `query`（查询），单条或整篇文字反向检索证据。第三个是 `enrich`（增强），选择性地让 LLM 给每条证据写一段语境化的解释。除此之外还有 `stats`、`export`、`remove` 这些管理命令。

知识库完全存储在本地（默认在 `~/.evidence_kb/`），文献数据不出本机。它依赖 ChromaDB 做向量存储、一个轻量级 embedding 模型做文本向量化（本地或云端都支持）、一个可选的 LLM 用于低置信度证据修复和语义解释。Embedding 模型可以完全本地运行（不需要 API 密钥），LLM 则必须是云端 API（支持 DeepSeek、Kimi、Qwen、Claude 等多家）。

## 第一部分：首次安装与配置

### 步骤 1：安装 Python 依赖

打开终端（Mac 的 Terminal、Windows 的命令提示符、Linux 的 shell 都可以），运行：

```bash
pip install chromadb pandas requests sentence-transformers
```

`chromadb` 是向量数据库、`pandas` 用于 CSV 导出、`requests` 用于调 LLM API、`sentence-transformers` 是本地 embedding 方案（约 470MB，首次使用时自动下载模型）。如果您坚持要用云端 embedding，可以省略 `sentence-transformers`。

### 步骤 2：放置脚本

把这个项目的七个 Python 文件和 `tests/` 目录放到任意一个工作目录，比如 `~/work/evidence_kb/`。之后所有命令都在这个目录里运行。

### 步骤 3：生成默认配置文件

```bash
python evidence_kb.py init
```

这一步会在 `~/.evidence_kb/config.json` 创建一份默认配置。您会看到一段提示，告诉您接下来需要编辑这个文件并填入 API 密钥。不要关心所有字段，只需要改几个关键的。

### 步骤 4：编辑配置文件

用您喜欢的编辑器打开 `~/.evidence_kb/config.json`。对新手来说只需要关注两块。

第一块是 `embedding` 部分。默认值 `"provider": "local_embedding"` 意味着用本地模型，完全免费，首次入库时会下载 470MB 的模型文件并缓存在本地。这个设置对绝大多数使用者都合适，直接保留即可。如果您的电脑资源紧张或者不想下载，改为 `"siliconflow_embedding"` 并在 `api_keys.siliconflow` 填入密钥即可用云端服务。

第二块是 `llm` 和 `api_keys`。LLM 是可选的，只有两个功能用到它：一是低置信度证据的自动修复（入库时某些证据句子识别得不完整，LLM 会帮忙修复），二是 `enrich` 命令生成语义解释。推荐国内用户选择 DeepSeek 或 Kimi，性价比好。在 `api_keys.deepseek` 或 `api_keys.kimi` 填入您从对应官网获取的 API 密钥，然后把 `llm.provider` 设为 `"deepseek"` 或 `"kimi"`。如果您暂时不需要 LLM 能力，这块可以完全不填，后续再补。

### 步骤 5：验证配置

```bash
python evidence_kb.py config
```

如果看到输出里 Embedding 厂商和 LLM 厂商都正确显示，说明配置生效了。

## 第二部分：入库一篇文献（五分钟教程）

### 步骤 1：准备文献文本

这个系统吃 `.txt` 或 `.md` 格式的纯文本，不直接读 PDF。把您的 PDF 文献先用 Adobe Acrobat、pdfplumber 或任何您习惯的工具转成 txt 或 markdown。保留正文和参考文献区，确保文献里能看到 "References"、"参考文献" 或类似的标题，因为系统需要这个标题来分隔正文和引文区。

假设您现在有一个文件 `~/papers/schulz_2020.md`，内容是 Schulz 团队某篇论文的全文。

### 步骤 2：入库

```bash
python evidence_kb.py ingest -i ~/papers/schulz_2020.md -s "Schulz et al. (2020)"
```

`-i` 指定输入文件，`-s` 是您给这篇文献起的标签（后续可以用它做筛选或删除）。标签建议用作者年份的形式，便于辨认。

第一次运行时会自动下载 embedding 模型（几分钟，取决于网速），之后就快了。入库过程会打印诊断信息，告诉您正文有多少字符、识别到多少条参考文献、最终提取了多少条证据-引文对。一篇典型的英文文献会有 20-50 条证据记录。

### 步骤 3：查看知识库状态

```bash
python evidence_kb.py stats
```

输出会显示知识库的总证据数、按来源文献的分布。您应该能看到刚入库的那篇文献及其条目数。

### 步骤 4：尝试第一次查询

```bash
python evidence_kb.py query -t "照护者负担与健康服务使用相关"
```

系统会返回前 5 条最相关的证据，每条显示匹配强度（强匹配 / 中等匹配 / 弱匹配）、相似度数值、证据原文、对应的引文标记和完整参考文献。如果您输入的是中文查询、文献却是英文，也能匹配上——因为 embedding 模型是跨语言的。

到这一步整个系统就跑通了。下面是三个日常高频使用场景的详细指南。

## 第三部分：三个核心使用场景

### 场景 A：单句论断的证据核查

您在写作时写下了一句话，想知道知识库里有没有支撑证据。这是最基础的用法：

```bash
python evidence_kb.py query -t "整合照护模式对多病共存患者有效"
```

看到输出后按以下方式判读。**相似度 0.65 以上标注为"强匹配"**，意味着知识库里的这条证据确实在谈论同一个问题，可以直接引用。**相似度 0.40 到 0.65 标注为"中等匹配"**，可能相关但需要您打开对应文献原文确认。**低于 0.40 的"弱匹配"**基本不可靠。

如果结果里混入了不相关的证据，这时用关键词二次筛选。假设您只想看包含 "integrated" 或 "multimorbidity" 的证据：

```bash
python evidence_kb.py query -t "整合照护模式对多病共存患者有效" --keywords "integrated,multimorbidity"
```

如果不加 `--keywords` 参数直接运行，程序会交互式地问您要不要输入关键词，您可以直接回车跳过，也可以临时键入关键词。这个设计是为了让您在命令行里就能灵活做筛选，不必每次都回去改配置文件。

### 场景 B：整篇综述草稿的系统核实

这是这个系统最有价值的用法。假设您用 Claude 生成了一段关于痴呆服务利用的综述，保存为 `~/drafts/review_para.md`：

```bash
python evidence_kb.py query -f ~/drafts/review_para.md --split --csv ~/drafts/verified.csv
```

`--split` 告诉系统这是一段要拆分核实的长文本，`--csv` 导出详细结果到 CSV。系统会先调用 LLM（如果您配了）把整段文字拆成独立的原子论断，同时自动补全省略的主语。例如"照护者承受巨大心理负担，每年医疗支出显著上升"会被拆成两句，第二句会被补全为"照护者的年医疗支出显著上升"这样的独立可读句。如果您没配 LLM，系统会退化为基础的标点拆句（不做主语补全）。

输出报告会对每个论断做三档标注：`✓ 有证据支撑`、`△ 部分相关`、`✗ 缺乏证据`。打开导出的 CSV 可以看到每条论断对应的 top-k 证据记录，这是做人工审阅的最终材料。带着这份 CSV，您能很快发现 LLM 编造出来的论断（缺乏证据那一类），也能知道可以引用哪篇文献去支撑每个有证据的论断。

### 场景 C：批量入库积累

当您同时有多篇文献要入库时，把它们都放进一个文件夹，然后：

```bash
python evidence_kb.py ingest -d ~/papers/dementia_review/ --workers 3
```

`-d` 指定目录，`--workers 3` 是三个线程并发处理（建议不超过 4，太多了 ChromaDB 写入会争用）。每篇文献的来源标签会自动用文件名生成。系统会递归扫描子目录里的所有 `.txt` 和 `.md` 文件，逐一处理。处理完给出汇总报告，显示成功和失败的文件数。

## 第四部分：可选的 LLM 增强功能

前面的基础用法都不需要 LLM。但配置好 LLM 后，两个功能会显著提升系统价值。

第一个是**入库阶段的低置信度修复**。系统在用正则抽取证据时，偶尔会碰到句子边界判断不清的情况，比如证据片段是 "reported a significant effect, however"（以逗号结尾，明显被截断了）。这时如果您在配置里把 `extraction.enable_llm_fallback` 设为 `true`，系统会对这些可疑条目调用 LLM 做重新定位，把句子边界修正为完整的一句话。这个功能默认是关闭的，需要手动开启：编辑 `~/.evidence_kb/config.json`，把 `extraction.enable_llm_fallback` 改成 `true` 即可。开启后入库会比原来稍慢（每条可疑证据要调一次 LLM），但证据质量会显著提升。

第二个是**入库后的语义解释**，也就是 `enrich` 命令：

```bash
python evidence_kb.py enrich
```

它会遍历知识库里所有还没有语义解释的证据，批量调用 LLM，为每条证据生成 2-3 句话的语境化说明（这条证据在原文中的含义、作者为什么引用这篇文献、这条证据可以在什么研究场景下复用）。生成的解释会写入 ChromaDB 的 metadata，之后 `export` 导出的 CSV 里会有"语义解释"这一列。这个命令可以只针对某一来源跑，比如 `enrich -s "Schulz et al. (2020)"`。一个几十条证据的文献跑完大概需要几分钟。

## 第五部分：日常维护命令

删除某一篇文献的全部条目（比如发现这篇文献不该入库、或者您重新入库了升级版）：

```bash
python evidence_kb.py remove -s "Schulz et al. (2020)"
```

把整个知识库导出为 CSV，便于人工审阅或备份：

```bash
python evidence_kb.py export -o ~/backup/evidence_library.csv
```

查看当前支持的所有 LLM 和 Embedding 厂商：

```bash
python evidence_kb.py config --providers
```

## 常见问题排查

**入库时提示"Embedding 初始化失败"**。这几乎总是依赖安装或 API 密钥的问题。如果您用本地模型（`local_embedding`），运行 `pip install sentence-transformers` 确认安装。如果用云端，检查 `config.json` 里 `api_keys` 下对应厂商的密钥是否填了。密钥错误或用量超限时 ChromaDB 初始化就会失败。

**入库说"未提取到任何证据"**。最常见原因是系统没找到参考文献区。打开您的文献文件确认正文和参考文献之间有一行标题，写着 "References"、"REFERENCES"、"Bibliography"、"参考文献" 或 "引用文献"。如果您的文献没有这个明确标题，可以手动在参考文献前面加一行 `References`。另一个可能是引文格式不标准，系统默认用自动检测识别 APA 或数字引用风格，可以用 `--style apa` 或 `--style numeric` 显式指定。

**查询说"知识库为空"**。说明您还没有成功 ingest 过任何文献。先跑 `stats` 确认，再补 ingest。

**查询返回结果都是"弱匹配"**。三种可能：知识库里确实没有相关证据；您的查询文本和已入库的内容语言差异大（虽然 embedding 是跨语言的，但同语言效果最好）；入库文献与您的研究主题不吻合。可以试着把查询改成几个不同的表述，或者降低预期去看"中等匹配"里的内容。

**LLM API 报超时或速率限制**。在 `config.json` 里调小 `llm.max_tokens`、调大 `enrich` 的 `request_timeout`（命令行加 `--request-timeout 180`）、或者减小 `repair_workers` 和 `enrich --batch-size`。不同厂商的 API 速率差别大，DeepSeek 和硅基流动通常较宽松，Claude 在国内网络下需要代理。

**配置文件改错了想重置**。直接删除 `~/.evidence_kb/config.json` 再跑一次 `init` 即可。知识库数据不在配置里，不会因此丢失。

## 命令速查

所有常用命令整理如下，按使用频率从高到低排列：

```bash
# 入库
python evidence_kb.py ingest -i paper.md -s "作者标签"
python evidence_kb.py ingest -d ./papers/ --workers 3

# 查询
python evidence_kb.py query -t "一句论断"
python evidence_kb.py query -t "..." --keywords "kw1,kw2"
python evidence_kb.py query -f draft.md --split --csv result.csv

# 管理
python evidence_kb.py stats
python evidence_kb.py export -o library.csv
python evidence_kb.py remove -s "作者标签"
python evidence_kb.py enrich                    # 需要配好 LLM

# 配置
python evidence_kb.py config
python evidence_kb.py config --providers
python evidence_kb.py init                      # 首次运行
```

## 推荐的工作节奏

对您的研究方向而言，建议建立这样一个习惯。每读完一篇文献，花 30 秒做一次 `ingest` 入库，长期积累下来知识库会越来越有价值。写综述或论文前，先把相关主题的核心文献都入库（可以用 `ingest -d` 批量处理）。写作过程中每完成一段就跑一次 `query -f --split` 核实，比写完整稿再回头查更高效。草稿完成后再做一次全文的 `--split` 核实，配合 CSV 导出做最终审阅。

技术变更记录请参考项目中的 `CHANGELOG.md`，测试回归可以运行 `python3 run_tests.py`（93 条测试覆盖证据抽取的各种边界场景）。
