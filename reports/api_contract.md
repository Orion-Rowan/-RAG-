# API 层缺陷记录：三个"测试全绿但线上会坏"的问题

> 这一轮的教训：**单元测试通过 ≠ 接口契约正确**
> 三个 bug 都是在真实 HTTP 调用时才暴露的

---

## 缺陷 1：`/documents` 的标题永远是空字符串

### 现象

```json
{"n": 6, "documents": [
  {"doc_id": "ar_01", "chunks": 289, "tables": 75, "title": ""},
  {"doc_id": "spec_01", "chunks": 656, "tables": 0, "title": ""}
]}
```

`title` 全是空串，但 `manifest.csv` 里明明有标题。

### 根因

两处错位叠加：

**① 数据侧**：`doc_title` 只加在表格块上

```python
# _make_table_chunk 里
meta={"is_table": True, "table_index": seq, "doc_title": title}
# 但 _split_parent（文本块）从来没加过
```

**② 序列化侧**：`Chunk.to_payload()` 把 meta **扁平化到顶层**

```python
def to_payload(self):
    return {
        ...
        **self.meta,          # ← doc_title 跑到顶层了
    }
```

所以 `chunks.jsonl` 里 `doc_title` 在顶层，不在 `meta` 里。

**③ 读取侧**：API 从 `meta` 里找

```python
"title": (rec.get("meta") or {}).get("doc_title", "")   # ← 永远取不到
```

三层各错一点，合起来就是"永远空字符串"，而且**不报错**。

### 修复

1. `chunker.chunk()` 给**每个块**盖章（只进 meta，不进检索文本）：

```python
for doc_id, doc_blocks in by_doc.items():
    doc_chunks = self._chunk_one_doc(doc_id, doc_blocks)
    title = self.doc_titles.get(doc_id, "")
    if title:
        for c in doc_chunks:
            c.meta.setdefault("doc_title", title)
    out.extend(doc_chunks)
```

2. API 改为读顶层，并兼容 meta：

```python
a["title"] = rec.get("doc_title", "") or (rec.get("meta") or {}).get("doc_title", "")
```

3. 已有数据不用重跑 15 分钟 Docling —— 写了 `scripts/backfill_doc_title.py` 幂等回填：

```
已有 doc_title : 152      （表格块）
本次回填       : 1236     （文本块）
表格块         : 152（缺头部上下文 0 个）
```

### 为什么只进 meta 不进检索文本

文本块已有 `section_path`（标题链路）提供语境界面。
如果把公司名塞进每个块的检索文本：

- "广咨国际" 这个词在 656+289+252 个块里都一样出现
- BM25 的 IDF ≈ 0，这个词**彻底失去区分能力**
- 跨文档检索反而变差

这与 v1（表格块）的做法不同是有意的：表格块本身几乎没有自然语言，
加抬头收益远大于噪声成本。**"contextual retrieval" 不是无脑给所有块加前缀。**

---

## 缺陷 2：`/chunk/{chunk_id}` 永远 404

### 现象

```python
c.get(f"/chunk/{cid}")      # cid = "ar_01#p28#t37"
→ 404  {"detail": "块不存在: ar_01"}
```

注意报错里的 `chunk_id` 只有 `ar_01` —— **`#` 之后全丢了**。

### 根因

`chunk_id` 的命名格式是 `{doc_id}#p{page}#t{seq}`，含 `#`。
而 URL 里 `#` 是 fragment 分隔符，**客户端在发请求前就把 `#` 之后截掉了**。

服务端收到的是 `/chunk/ar_01`，自然 404。
即使路由写成 `{chunk_id:path}` 也救不了 —— 问题出在客户端，不在路由。

### 修复

改用 query 参数：

```python
@app.get("/chunk")
def get_chunk(chunk_id: str) -> dict:      # /chunk?chunk_id=ar_01%23p28%23t37
```

前端 `store.get(cid)` 是本地字典查询，不受影响；
但只要走 HTTP 就必须用 query。

### 一般性教训

**不要把含特殊字符（`#` `?` `/` `%`）的 ID 放在 URL 路径里。**
如果非要放，必须在生成端就做 URL-safe 编码（如 base32），
而不是指望调用方记得 `quote()`。

---

## 缺陷 3：LLM 故障返回 `200 OK` + "生成失败"

### 现象

API key 无效（401）时：

```json
HTTP 200
{
  "answer": "（生成失败，请稍后重试）",
  "refused": false,
  "refuse_reasons": [],
  "citations": []
}
```

### 为什么危险

| 视角 | 看到的是 | 实际情况 |
|---|---|---|
| 监控 | HTTP 200，服务健康 | 每条回答都失效 |
| 用户 | 收到一个"答案"（虽然是套话） | 应该看到错误提示 |
| 评测 | `refused=false` → 计入"该答未答" | 指标被 LLM 故障污染 |

三个层面同时被误导。

### 根因

`answer.py` 里其实**明确写了设计意图**：

```python
if not resp.ok:
    r.llm_error = resp.error
    # LLM 挂了不该直接拒答 —— 标记错误，让上层决定
    r.answer = "（生成失败，请稍后重试）"
    return r
```

注释说"让上层决定"，但 **API 层没有做任何决定**，
直接把结果包装成 200 返回了。

### 修复

在 API 层显式报 502，并且**明确标注这不是拒答**：

```python
if result.llm_error:
    raise HTTPException(502, detail={
        "error": "llm_unavailable",
        "message": result.llm_error,
        "note": "检索已完成，生成服务不可用。这不是拒答。",
        "retrieved_chunk_ids": [...],       # 保留检索结果，便于排查
        "top_dense_score": ...,
        "top_rerank_score": ...,
    })
```

### 为什么不能标成 `refused=True`

"拒答"在评测里的语义是**知识库答不了**。
把 LLM 故障也算作拒答，会导致：

- 拒答准确率虚高（故障期间不可答题"全对"）
- 误拒率虚高（故障期间可答题"全错"）
- 两组指标同时被污染，且**方向相反**，无法事后剔除

所以必须用 HTTP 状态码区分：
`4xx/5xx` = 系统问题，`200 + refused` = 业务判断。

### 修复后验证

```
[5] /ask 真实问答
  [OK  ] LLM 故障返回 502  status=502
  [OK  ] 错误体标明不是拒答
  [OK  ] 错误体保留检索结果  n=5     ← 检索仍然可用，可独立排障
```

---

## 顺带发现：PowerShell 5.1 的 UTF-8 解码陷阱

用 `Invoke-RestMethod` 调 API 看到的中文是：

```
ãå¤ªæ¹è¿å¤§ 2025å¹´å¹´åº¦æ¥å
```

这是 UTF-8 字节被当成 ISO-8859-1 解释的结果 ——
**PowerShell 5.1 在响应头没有 `charset` 时默认按 Latin-1 解码**。

FastAPI 返回 `Content-Type: application/json`（不带 charset，
这是 RFC 8259 的推荐做法），PowerShell 5.1 就猜错了。

**所以这不是 API 的 bug，是验证工具的 bug。**
用 Python + httpx 验证即正常：

```
ar_01  289 块  75 表格  太湖远大 2025年年度报告（更正公告）
spec_01 656 块  0 表格  PostgreSQL 16 中文手册（节选）
```

### 教训

调试中文 API 时，
**不要用 PowerShell 5.1 的 `Invoke-RestMethod` 判断"服务端编码坏了"**，
先用 Python/curl 交叉验证。否则会去修一个不存在的问题。

（与此同类：`curl` 在 Windows cmd 里也会因代码页 `gb2312` 显示乱码。）

---

## 契约测试清单（`scripts/test_api.py`，24 项）

修复后全部通过：

```
[1] /health        200 / ready=true / 点数>1000 / 重排启用 / 稀疏启用     5 项
[2] /documents     200 / n=6 / doc_id 集合 / 每份有标题 / 中文编码正确     5 项
[3] /chunk         200 / id 回显 / page=28 / type=table / 表格头 / 公司名
                   / 有原文 / 不存在返回 404                            8 项
[4] /ask 校验      空问题 422 / 超长 422 / top_k 越界 422                  3 项
[5] /ask 真实      200（有 key 时）/ 502（无 key 时）/ 错误体语义          3 项
```

设计原则：**每个断言都对应一次真实的踩坑**，
不写"返回 200 就算过"这种没信息量的测试。

---

## 未验证部分 → 现已全部验证（2026-12-14 补记）

以下原标记为「必须等有效 key 才能确认」，key 接通后已逐项验证：

| 项 | 结果 |
|---|---|
| `/ask` 返回的答案与引用是否真的正确 | ✅ 80 条测试集，端到端 93.75%，引用有效 92.75% |
| DeepSeek 输出 JSON 的稳定性（会不会加 markdown 代码块包裹） | ✅ 稳定，未出现代码块包裹；见 `reports/generation_layer.md` |
| 流式端点 `/ask/stream` 的 SSE 事件序列 | ✅ 序列为 `retrieval` → `delta`×N → `done`，首字节 565ms。**但发现 delta 内容缺陷，见下** |
| 真实拒答行为是否与 MockLLM 一致 | ✅ 基本一致，误拒率 7.2%；见 `reports/refusal_calibration.md` |

API 契约测试由 24/24 变为 **26/26**（新增两条真实 LLM 用例）。

### 流式端点的实测事件序列

```
[retrieval] {"n": 5, "chunk_ids": [...], "latency_ms": 68.4}
[delta]     {"text": "{\"answer"}          ← 注意：推的是原始 JSON 片段
...        （共 7 个 delta）
[done]      {"refused": false, "citations": [...], "quote_valid_rate": 1.0, "latency_ms": 1679.0}
```

**缺陷**：`delta` 事件流出的是模型产出的完整 JSON 信封，不是用户可读文本。
把所有 delta 拼起来得到的是：

```json
{"answer": "…", "citations": [], "refused": true}
```

而端点文档写的是「逐 token 推答案」。任何按文档渲染 delta 的前端会显示一屏 JSON。

未发现的原因是 Streamlit 前端只用 `/ask`，从未调用流式端点——
有实现、有文档、无消费者，因此一直没被踩到。

修复需要先定产品行为（增量解析 JSON 只推 `answer` 字段 vs 换纯文本流式提示词），
本轮未改动。详见 README 缺陷 18。