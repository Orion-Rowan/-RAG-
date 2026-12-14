"""Streamlit 前端：把"带溯源的问答"这件事做得能看见。

设计原则：
    1. **答案旁边必须有出处** —— 每个引用可展开看原文，这是产品的核心卖点。
    2. **拒答要显眼** —— 拒答不是失败，是正确行为，要用不同颜色表达。
    3. **指标要可见** —— 延迟、token、成本、引用有效率都显示，
       让用户（和面试官）看到这不是"调个 API 就完事"。
    4. **不做花哨交互** —— 这个项目的价值在后端管线，前端只为展示。

启动：
    streamlit run app/streamlit_app.py

依赖后端 API（app/api.py）或直接进程内调用。
这里用**进程内直调**，省掉一个服务的启动负担，
但保留 USE_API 开关方便演示微服务架构。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

USE_API = False           # True 时走 HTTP（演示微服务），False 时进程内直调
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="企业知识库问答",
    page_icon="📚",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# 后端接入
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="正在加载模型与索引（首次约 30 秒）...")
def get_backend():
    """进程内加载，用 cache_resource 保证只加载一次。"""
    from generation.answer import AnswerConfig, Answerer
    from generation.llm import LLMClient
    from retrieval.dense import DenseIndex, Encoder
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.rerank import Reranker
    from retrieval.sparse import BM25Index, Tokenizer

    data = ROOT / "data"
    enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
    dense = DenseIndex(enc, collection="kb_v1", path=str(data / "qdrant"))

    sparse = BM25Index(Tokenizer())
    sparse.load(data / "bm25.pkl")

    reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"), device="cuda")

    pipe = RetrievalPipeline(
        dense=dense, sparse=sparse, reranker=reranker,
        config=RetrievalConfig(dense_top_k=30, sparse_top_k=30,
                               fusion_top_n=15, final_top_k=5),
    )

    store: dict[str, dict] = {}
    with (data / "chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            store[rec["chunk_id"]] = rec

    client = LLMClient()
    answerer = Answerer(pipe, client, AnswerConfig(), chunk_store=store)

    # 预热
    try:
        pipe.search("预热")
    except Exception:  # noqa: BLE001
        pass

    return pipe, answerer, store, client


def ask_via_api(question: str, top_k: int) -> dict:
    import httpx

    r = httpx.post(f"{API_URL}/ask",
                   json={"question": question, "top_k": top_k,
                         "return_context": True},
                   timeout=120)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- #
# 侧栏
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("📚 企业知识库问答")
    st.caption("带强制引用与拒答机制的 RAG 服务")

    st.divider()
    st.subheader("检索设置")
    top_k = st.slider("引用块数", 1, 10, 5)
    show_context = st.toggle("显示召回原文", value=False)

    st.divider()
    st.subheader("知识库")
    try:
        data_dir = ROOT / "data"
        store_preview: dict[str, dict] = {}
        if (data_dir / "chunks.jsonl").exists():
            with (data_dir / "chunks.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    store_preview.setdefault(r["doc_id"], 0)
                    store_preview[r["doc_id"]] += 1
        if store_preview:
            for did, n in sorted(store_preview.items()):
                st.caption(f"`{did}`  {n} 块")
            st.caption(f"合计 {sum(store_preview.values())} 块")
        else:
            st.warning("未找到索引，先跑 build_index.py")
    except Exception as exc:  # noqa: BLE001
        st.error(f"读取索引失败: {exc}")

    st.divider()
    st.subheader("示例问题")
    examples = [
        "PostgreSQL 的整数类型有哪几种？",
        "smallint 类型适合什么场景使用？",
        "太湖远大 2025 年研发支出占营业收入的比例是多少？",
        "广咨国际 2025 年研发费用金额是多少？",
        "太湖远大董事长的个人手机号码是多少？",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex[:12]}"):
            st.session_state["pending_q"] = ex


# --------------------------------------------------------------------------- #
# 主区
# --------------------------------------------------------------------------- #

st.title("企业知识库问答")

mode_note = "HTTP API 模式" if USE_API else "进程内直调"
st.caption(f"混合检索（向量 + BM25 + RRF）→ Cross-encoder 重排 → 强制引用 → 引用校验 → 拒答 · {mode_note}")

if "history" not in st.session_state:
    st.session_state["history"] = []

question = st.text_input(
    "输入问题",
    value=st.session_state.pop("pending_q", ""),
    placeholder="例如：研发投入占营业收入的比例是多少？",
)

col1, col2 = st.columns([1, 5])
with col1:
    submit = st.button("提问", type="primary", use_container_width=True)


def render_result(res: dict) -> None:
    """展示一次问答结果。"""
    # ---- 拒答 ----
    if res.get("refused"):
        st.warning("⚠️ 已拒答")
        st.markdown(f"**{res.get('answer', '')}**")
        reasons = res.get("refuse_reasons") or []
        if reasons:
            with st.expander("拒答依据", expanded=True):
                for r in reasons:
                    st.markdown(f"- {r}")
    else:
        st.markdown(f"### 答案\n{res.get('answer', '')}")

    # ---- 引用 ----
    cites = res.get("citations") or []
    if cites:
        st.markdown("### 引用出处")
        for c in cites:
            cid = c.get("chunk_id", "")
            page = c.get("page", "")
            sec = c.get("section", "")
            label = f"[{c.get('marker','')}] `{cid}`"
            if page:
                label += f"  · 第{page}页"
            if sec:
                label += f"  · {str(sec).split('/')[-1][:40]}"
            with st.expander(label):
                st.markdown("**原文摘录**")
                st.info(c.get("quote") or "（模型未提供摘录）")
                # 从 chunk_store 取完整原文
                try:
                    _, _, store, _ = get_backend()
                    rec = store.get(cid, {})
                    if rec:
                        st.markdown("**该块完整内容**")
                        st.text((rec.get("text") or "")[:2000])
                except Exception:  # noqa: BLE001
                    pass

    # ---- 指标 ----
    st.markdown("### 运行指标")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("延迟", f"{res.get('latency_ms', 0):.0f} ms")
    m2.metric("引用有效率", f"{res.get('quote_valid_rate', 0):.0%}")
    m3.metric("引用覆盖率", f"{res.get('coverage', 0):.0%}")
    cost = res.get("cost_yuan", 0)
    m4.metric("成本", f"{cost:.4f} 元")

    d1, d2 = st.columns(2)
    dense_s = res.get("top_dense_score")
    rerank_s = res.get("top_rerank_score")
    d1.metric("最高向量分", f"{dense_s:.3f}" if dense_s is not None else "—")
    d2.metric("最高重排分", f"{rerank_s:.3f}" if rerank_s is not None else "—")

    # ---- 安全 ----
    sec_info = res.get("security") or {}
    if sec_info.get("input_suspicious"):
        st.error(f"⚠️ 检出可疑注入块：{sec_info['input_suspicious']}")
    if sec_info.get("output_hijacked"):
        st.error(f"⚠️ 输出出现劫持特征：{sec_info.get('markers')}")

    # ---- 召回上下文 ----
    ctx = res.get("context") or []
    if ctx and show_context:
        st.markdown("### 召回原文")
        for c in ctx:
            flag = "📊" if c.get("block_type") == "table" else "📄"
            with st.expander(f"{flag} `{c.get('chunk_id')}` · 第{c.get('page')}页"):
                st.text((c.get("text") or "")[:2500])

    # ---- 原始 JSON ----
    with st.expander("原始响应 JSON"):
        st.json(res)


if submit and question.strip():
    t0 = time.perf_counter()
    try:
        if USE_API:
            result = ask_via_api(question, top_k)
        else:
            pipe, answerer, store, client = get_backend()
            if not getattr(client, "available", False):
                st.error("未配置 LLM API key。请在 rag-kb/.env 填 DEEPSEEK_API_KEY")
                st.stop()
            answerer.config.final_top_k = top_k
            r = answerer.answer(question)

            # 生成服务故障要显式报错，不能当成正常答案或拒答展示
            if r.llm_error:
                st.error(f"生成服务不可用（不是拒答）：{r.llm_error}")
                st.info("检索已完成，以下为召回到的块，可用于排查：")
                for c in r.used_chunks[:5]:
                    st.caption(f"`{c.get('chunk_id')}` 第{c.get('page')}页")
                st.stop()

            result = {
                "question": r.question,
                "answer": r.answer,
                "refused": r.refused,
                "refuse_reasons": r.refuse_reasons,
                "citations": [
                    {"marker": c.marker, "chunk_id": c.chunk_id, "quote": c.quote,
                     "page": store.get(c.chunk_id, {}).get("page"),
                     "section": str(store.get(c.chunk_id, {}).get("section_path", ""))}
                    for c in r.citations
                ],
                "latency_ms": round(r.total_ms, 1),
                "cost_yuan": round(r.cost_yuan, 6),
                "quote_valid_rate": r.citation_stats.get("quote_valid_rate", 0.0),
                "coverage": r.citation_stats.get("coverage", 0.0),
                "top_dense_score": r.top_dense_score,
                "top_rerank_score": r.top_rerank_score,
                "context": [
                    {"chunk_id": c.get("chunk_id"), "page": c.get("page"),
                     "block_type": c.get("block_type"),
                     "section": c.get("section_path"),
                     "text": c.get("text", "")}
                    for c in r.used_chunks
                ],
                "security": {},
            }
        st.session_state["history"].append(result)
    except Exception as exc:  # noqa: BLE001
        st.error(f"出错: {type(exc).__name__}: {exc}")

# 展示最新结果
if st.session_state["history"]:
    render_result(st.session_state["history"][-1])

    if len(st.session_state["history"]) > 1:
        with st.expander(f"历史记录（{len(st.session_state['history'])-1} 条）"):
            for h in reversed(st.session_state["history"][:-1]):
                flag = "拒答" if h.get("refused") else "作答"
                st.markdown(f"**[{flag}]** {h.get('question','')[:60]}")
                st.caption(f"{h.get('answer','')[:100]}")
                st.divider()
else:
    st.info("输入问题或点击左侧示例开始。知识库包含 PostgreSQL 手册、两家上市公司年报、三篇 AI 论文。")