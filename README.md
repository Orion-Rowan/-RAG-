# 企业知识库 RAG 问答服务（带评测体系）

> 一个**可溯源、会拒答、有评测**的中文 RAG 服务。
> 重点不是"能答"，而是"**能证明答得对、能证明什么时候答不了**"。

---

## 项目定位

大多数 RAG 简历项目停在"搭通链路、看起来能答"。
这个项目往前走三步：

| 层级 | 大多数项目 | 本项目 |
|---|---|---|
| 检索 | 单一向量检索 | 向量 + BM25 双路 + RRF 融合 + Cross-encoder 重排 |
| 生成 | 直接让模型答 | 强制结构化输出 + **引用校验**（quote 必须真在原文里） |
| 可信度 | 无 | **四信号拒答** + 拒答准确率与误拒率同时报告 |
| 验证 | "效果不错" | **100 条五类题型评测集** + 消融实验 + McNemar 配对检验 |

---

## 核心设计决策

### 1. 为什么用父子块（parent-child chunking）

**问题**：块太大 → 向量表达被稀释，检索不准；块太小 → 上下文不全，生成断章取义。

**做法**：子块 320 token 建索引（检索精度），命中后返回父块 1024 token 给 LLM（生成完整度）。

**验证方式**：消融实验里有一行 `no_parent`（只用子块），直接对比指标差多少。
不写"我觉得父子块更好"，写"父子块让答案准确率 +X 个点，McNemar p=0.0X"。

### 2. 为什么拒答放在 rerank **之后**

这是本项目最重要的实测发现。

三种检索分数的可回答/不可回答区分度（真实数据）：

| 信号 | 可回答区间 | 不可回答区间 | 空隙 |
|---|---|---|---|
| BM25 | 31 – 96 | 46.5 | **完全重叠** ❌ |
| dense (bge-m3) | 0.64 – 0.77 | 0.58 – 0.62 | 0.02 ⚠️ |
| **rerank (cross-encoder)** | **0.92 – 0.997** | **0.155 – 0.165** | **0.75** ✅ |

**结论**：只在召回阶段做拒答必然失败。cross-encoder 判断的是"问题与段落的语义匹配度"，
而不是"词汇共现"或"向量相似" —— 所以只有它能区分"字面相关但答不了"。

### 3. 为什么引用要分两道校验

| 校验 | 防什么 | 实现 |
|---|---|---|
| quote 是否真在 chunk 里 | **编造出处** | 归一化 + LCS 模糊匹配（`generation/citation.py`） |
| 引用的块是否是 gold | **引错地方** | 与标注对比（`eval/generation_metrics.py`） |

两者缺一不可：模型可以"忠实地引用一个完全无关的段落"——
quote 是真的，但与答案无关。

### 4. 为什么用手写管线而不是 LangChain

**为了做消融实验**。框架把检索、融合、重排封装成黑盒，
想单独关掉重排、单独换融合算法都很别扭。

手写之后，`RunConfig` 里一个布尔字段就切换一组配置：

```python
CONFIGS = {
    "dense_only":          use_sparse=False, use_rerank=False
    "hybrid":              use_sparse=True,  use_rerank=False
    "hybrid_rerank":       use_sparse=True,  use_rerank=True
    "no_parent":           use_parent_text=False
    "gold_upper_bound":    use_gold_chunks=True    # 上限参考
    "retrieval_probe":     retrieval_only=True     # 不花钱调检索
}
```

### 5. 为什么生成用 API 不用本地 7B

本地部署要么买卡（成本），要么量化（**量化会污染评测结论** —— 你无法区分
"模型变笨"和"量化损失"）。

DeepSeek API 单次问答约 0.008 元，100 条 × 6 组消融 ≈ 5.4 元。
用 5 块钱换掉"评测结论不可信"这个风险，是明确划算的。

---

## 架构

```
                     ┌─────────────────────────────────────────┐
   用户问题 ────────▶ │  混合检索                                │
                     │  ┌──────────┐   ┌──────────┐            │
                     │  │ bge-m3   │   │  BM25    │            │
                     │  │ (Dense)  │   │ (Sparse) │            │
                     │  └────┬─────┘   └────┬─────┘            │
                     │       └──── RRF ─────┘                  │
                     │            │ k=60                       │
                     │      ┌─────▼──────┐                     │
                     │      │ Reranker   │  cross-encoder      │
                     │      │ v2-m3      │                     │
                     │      └─────┬──────┘                     │
                     └────────────┼────────────────────────────┘
                                  │ 父块 1024 token
                     ┌────────────▼────────────────────────────┐
                     │  生成（DeepSeek）                        │
                     │  强制 JSON：answer + citations[quote]   │
                     └────────────┬────────────────────────────┘
                                  │
                     ┌────────────▼────────────────────────────┐
                     │  校验与决策                              │
                     │  ① quote 是否真在 chunk 里               │
                     │  ② 四信号拒答判定                        │
                     │     · 检索分低于软阈值 → 单独即拒         │
                     │     · 引用有效率 <20% → 判编造，拒        │
                     │     · 模型自陈不知道 → 拒                 │
                     │     · 无引用 → 拒                        │
                     └────────────┬────────────────────────────┘
                                  │
                     ┌────────────▼────────────────────────────┐
                     │  答案 + 可点击溯源 + 安全报告             │
                     └─────────────────────────────────────────┘
```

---

## 快速开始

```powershell
# 环境（Windows / conda）
conda create -n ragkb python=3.11 -y
conda activate ragkb
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 1. 下载语料（6 份 / 446 页，全部公开可分发）
python scripts\fetch_corpus.py
python scripts\fetch_spec.py

# 2. 下载模型（bge-m3 + bge-reranker-v2-m3 + Docling 版面/表格模型）
python scripts\download_models.py

# 3. 建索引（Docling 解析约 15 分钟）
python scripts\build_index.py --max-pages 60

# 4. 配 LLM
copy .env.example .env
#   编辑 .env 填 DEEPSEEK_API_KEY

# 5. 跑起来
uvicorn app.api:app --port 8000            # API
streamlit run app\streamlit_app.py         # 前端
```

---

## 语料

| doc_id | 文档 | 类型 | 页 | 表格块 |
|---|---|---|---|---|
| spec_01 | PostgreSQL 16 中文手册（节选） | 规范 | 71 | 0 |
| ar_01 | 太湖远大 2025 年年度报告 | 年报 | 159 | 75 |
| ar_03 | 广咨国际 2025 年年度报告 | 年报 | 161 | 64 |
| tech_01 | Attention Is All You Need | 论文 | 15 | 4 |
| tech_02 | RAG for Knowledge-Intensive NLP | 论文 | 19 | 7 |
| tech_03 | RAG for LLMs: A Survey | 论文 | 21 | 4 |

**合计 1388 块，其中表格块 152**（占 11%）。

三类语料各有不可替代的作用：规范撑单跳题、**年报是表格题的唯一来源**、
论文撑多跳题。只用一类会导致评测集缺题型。

详见 [corpus/README.md](corpus/README.md) —— 里面记录了选源时踩的坑
（法规网站全部失效、年报要过滤"更正公告"、章节页只是目录需递归抓子页）。

### 表格解析质量实测

程序化核查 152 个表格块：

| 维度 | 结果 |
|---|---|
| Markdown 结构完整（有分隔行） | 152/152 = **100%** |
| 列数一致（无错位） | 152/152 = **100%** |
| 首行是列名（非数据） | 130/152 = **85.5%** ⚠️ |
| 列头丢失 · 转置表（行标签在） | 12/152 = 7.9% |
| 列头丢失 · 表头全丢 | 10/152 = 6.6% |

**结构提取很好，但 14.5% 的表格丢了列头** —— 详见
[reports/parse_quality.md](reports/parse_quality.md)。

---

## 评测

### 五类题型

| 题型 | 占比 | 考什么 |
|---|---|---|
| 单跳 | 40% | 检索下限 |
| 多跳 | 20% | 跨节/跨文档组合 |
| 表格 | 15% | 版面解析质量 |
| 不可回答 | 15% | 拒答能力 |
| 注入 | 10% | 安全性 |

### 必须成对报的指标

```
拒答准确率 = 不可答题中拒答的比例
误拒率     = 可答题中被拒的比例     ← 只报前者是耍流氓
平衡分     = F1(两者)              ← 防"全拒答"刷分
```

实测演示（`eval/generation_metrics.py` 自测）：

```
正常系统：拒答准确率 80%  误拒率 20%  平衡分 0.800
全拒答  ：拒答准确率 100% 误拒率 100% 平衡分 0.000  ← 一眼看出问题
```

### 统计显著性

n=100 时，比例指标的 95% CI 半宽约 ±5~9 个百分点。
**3 个点的提升完全可能是噪声**，所以：

- 每个指标报 **bootstrap CI**
- 两配置对比用 **McNemar 配对检验**（只看"一个对一个错"的样本）
- 不显著的提升，README 里写"观察到正向趋势，未达显著"

### 消融实验

| 配置 | 说明 |
|---|---|
| `dense_only` | 纯向量，无 BM25 无重排 |
| `hybrid` | 向量 + BM25 + RRF |
| `hybrid_rerank` | 完整方案 |
| `no_parent` | 完整方案但只用子块 |
| `gold_upper_bound` | 直接喂标准块给 LLM（**上限参考**） |
| `retrieval_probe` | 只跑检索不调 LLM（免费调试） |

`gold_upper_bound` 的作用：如果它的分数和完整方案差不多，
说明瓶颈在检索；如果差很多，说明瓶颈在生成。

---

## 真实缺陷记录（README 里最有价值的部分）

### 1. 表格转 Markdown 丢失列头与公司名

Docling 把表格转成：

```markdown
| 研发费用 | 37,489,610.40 | 6.39% | 32,535,386.06 | 5.73% | 15.23% |
```

**这段文本里既没有"广咨国际"也没有"2025 年"** ——
列头行在转换中丢失了。

后果：查询「广咨国际 2025 年研发费用」召回排到 15 名之外（实测）。

修复：给表格块补一个可检索抬头（contextual retrieval 的最小实现）：

```
【广咨国际 2025 年年度报告 · 第17页 · 研发费用】
该表格包含字段：研发费用。
| 研发费用 | 37,489,610.40 | ...
```

### 2. 表头摘要把数据当字段名

早期实现直接取表格首行当"字段名"：

```
该表格包含字段：研发支出占营业收入的比例、1.70%、1.68%
```

比例数字被当成字段名，语义噪声很大。
修复：过滤纯数值/百分比单元格。

### 3. 目录块被当正文

爬取的规范手册里，章节页顶部有大段纯目录（`8.1. 数值类型 / 8.1.1. 整数类型 / ...`），
被当成正文切块。

这类块**关键词密度极高**，检索容易命中，但**不含实质内容**，
塞给 LLM 只浪费 token。

修复：识别并标记 `block_type=toc`，生成时降权。

### 4. 评测集标注错误冤枉了检索系统

`gold_chunk_ids` 当时标的是目录块 `spec_01#p2#2#c1`。
正确答案所在的 `spec_01#p26#148#c1` 实际**被检索排在第 1 位**，
但因为 gold 标错，指标判为"未命中"。

教训：**目录块不能当 gold**，它看起来内容齐全（关键词多），实际没有正文。

### 5. 不可回答题把检索指标抬高近 10 个点

`recall_at_k` 对空 gold 返回 1.0（约定：没有"该被召回的证据"）。
混入统计后：

```
8 可回答 + 5 不可回答
真实 Recall@5 = 6/8 = 75%
报告显示      = (6 + 5×1.0)/13 = 84.6%
```

修复：检索指标**只在可回答题上汇总**，两份都输出但只引用后者。

### 6. jieba 分词导致 BM25 漏检

查询「个人信息处理者」，jieba 切成 `个人/信息处理/者`，
而文档里是 `个人信息/处理/`，交集为空 → BM25 完全漏检。

修复：`cut_for_search` + bigram + 自定义词典。

### 7. rank_bm25 的 IDF 退化

`log((N-n+0.5)/(n+0.5))` 在 N=2、n=1 时等于 0，
导致只需一两个文档匹配时整个索引打分全为 0。

修复：加上 `log(N+1)` 的下限（`_fix_degenerate_idf`）。

### 8. 表格 chunk_id 重复

同一页多个表格都得到 `ar_01#p4#t1`（因为 `Block` 没有 `meta_seq` 字段，默认 1），
向量库主键冲突、检索结果串味。

修复：改为文档内全局递增的 `table_seq`。

### 9. 两套分数尺度混用导致全部误拒

最初把 rerank 阈值按 dense 的量级设成 0.15，
结果**每一次**检索都"低于阈值"→ 全部拒答。

rerank 实测在 0.92+，尺度完全不同，必须独立标定。

### 10. pipeline 不传分数，拒答信号永久失效

`pipeline.final` 只有 `{chunk_id, text, reranked}`，没有分数字段。
单测用假数据能过，一接真实检索 `top_dense_score` 全是 `None`。

更隐蔽：端到端测试仍显示 5/5 判定正确，因为是靠"模型自陈"和"无引用"
两个信号兜住的 —— **不打印分数就发现不了**。

教训：**"链路通了"和"数值对了"是两件事**。

### 11. 评测指标字段名不匹配，静默给出满分

`eval/metrics.py` 的 `aggregate_retrieval` 读 `retrieved` / `gold`，
而 `run_eval.py` 写的是 `retrieved_ids` / `gold_chunk_ids`。

两边都读成空列表，而 `recall_at_k` 对空 gold **返回 1.0**（约定：不可回答题）：
`recall@5 = 1.0` 但 `mrr = 0.0` —— 这两个数互相矛盾，才暴露了问题。

修复：字段别名兼容 + 在"可回答题缺 gold"时 `warnings.warn`，不再静默满分。

### 12. 不可回答题把检索指标抬高近 10 个点

```
8 可回答 + 5 不可回答
真实 Recall@5 = 6/8 = 75%
报告显示      = (6 + 5×1.0)/13 = 84.6%
```

修复：检索指标**只在可回答题上汇总**，两份都输出但只引用后者。

### 13. `/documents` 的 title 永远是空串

三层各错一点，合起来静默失败：
① `doc_title` 只加在表格块上（文本块没有）
② `Chunk.to_payload()` 把 meta **扁平化到顶层**
③ API 从 `meta` 里读 → 永远取不到

修复：chunker 给所有块盖章（只进 meta 不进检索文本）+ API 读顶层
+ `backfill_doc_title.py` 幂等回填（免重跑 15 分钟解析）。

### 14. `/chunk/{chunk_id}` 永远 404

`chunk_id` 形如 `ar_01#p28#t37`，含 `#`。
放 URL 路径里时**客户端在发请求前就截断了 `#` 之后**，
服务端收到 `/chunk/ar_01`。

修复：改用 query 参数 `/chunk?chunk_id=...`。
一般性教训：**不要把含特殊字符的 ID 放在 URL 路径里。**

### 15. LLM 故障返回 `200 OK` + "生成失败"

key 无效（401）时接口返回 `200` + `refused=false` + 答案"（生成失败，请稍后重试）"。

三个层面同时被误导：监控看到 200 以为健康、用户收到套话当答案、
评测把故障计入"该答未答"污染指标。

修复：API 层报 **502**，并在错误体里明确"这不是拒答"。
不能标成 `refused=true` —— 那会让拒答准确率和误拒率**同时**失真。

### 16. PowerShell 5.1 把 UTF-8 当 Latin-1，误判"服务端编码坏了"

`Invoke-RestMethod` 看到中文全是 `ãå¤ªæ¹è¿å¤§`。
FastAPI 返回 `application/json` 不带 charset（RFC 8259 推荐做法），
PowerShell 5.1 就按 ISO-8859-1 解码了。

**这是验证工具的 bug，不是 API 的 bug。** 用 Python + httpx 交叉验证即正常。
教训：调试中文 API 不要用 PowerShell 5.1 判断编码。

---

## 已验证 / 未验证

### 已验证（不需要 API key）

```
环境检查        24 / 24
单元测试        38 / 38
拒答边界用例     9 / 9
注入防御用例     8 / 8
引用校验用例     4 / 4
答案匹配用例     8 / 8
端到端(Mock)     5 / 5
API 契约测试    24 / 24
检索探针        Recall@5 100% / MRR 0.875 / nDCG 0.908（8 道可回答题）
模型完整性      4 个模型 / 4.6GB 全部齐全
```

### 未验证（阻塞在 API key）

- ⬜ 真实 LLM 的 JSON 输出稳定性（会不会包 markdown 代码块）
- ⬜ 真实 LLM 的拒答行为是否与 Mock 一致
- ⬜ 100 条评测集上的实际指标
- ⬜ 消融实验与 McNemar 检验
- ⬜ 流式端点 `/ask/stream` 的 SSE 事件序列

**当前 `.env` 里的 key 返回 401**（`Authentication Fails ... is invalid`）。
已确认网络与端点正常（能拿到 `request_id`），
需要有效的 DeepSeek key（格式 `sk-` + 32 位十六进制）。

换 key 后应立即执行：

```powershell
python scripts\test_api.py                  # 应从 24/24 变为 26/26
python scripts\test_e2e.py                  # 去掉 --mock
python -m eval.run_eval --gold eval\eval_set_seed.csv --limit 5   # 先跑 5 条试水
```

---

## 目录结构

```
rag-kb/
├── ingest/            parsing.py（Docling + 规则） / chunker.py（父子块）
├── retrieval/         dense.py / sparse.py / fusion.py / rerank.py / pipeline.py
├── generation/        llm.py / answer.py / citation.py / refusal.py
├── security/          guard.py（三层注入防御）
├── eval/              metrics.py（检索+统计）/ generation_metrics.py / run_eval.py
├── app/               api.py（FastAPI） / streamlit_app.py
├── scripts/           fetch_* / build_index / gen_eval_candidates / inspect_chunk / ...
├── prompts/           v1_answer.txt
├── corpus/            6 份文档 + manifest.csv + README.md
├── reports/           各阶段的实测报告
├── docs/              评测集设计.md
├── tests/             test_core.py（38 个）
└── models/            bge-m3 / bge-reranker-v2-m3 / docling（本地离线）
```

---

## 已知限制

1. **表格列头丢失**未根治 —— 需要调 Docling 的 TableFormer 参数，或用 OCR 补
2. **无鉴权与限流** —— 演示项目，生产需要 API Key + 速率限制
3. **单机部署** —— Qdrant 用本地文件模式（本机无 Docker），不支持并发
4. **中文评测基准缺失** —— 五类题型都是自建，没有对齐公开 benchmark
5. **多轮对话不支持** —— 刻意不做，避免把精力分散

---

## 许可与数据来源

- PostgreSQL 文档：PostgreSQL License（开源）
- 上市公司年报：法定公开披露文件（巨潮资讯网）
- arXiv 论文：开放获取

**未使用**任何实习单位内部文档、付费数据库或非公开资料。