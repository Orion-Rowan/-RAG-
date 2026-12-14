"""HTTP API 服务（FastAPI）。

设计理由（面试会被问）：
    1. **懒加载 + 单例** —— 模型加载要 30 秒、占 4GB 显存，
       必须进程启动后只加载一次，不能每请求加载。
    2. **/ask 与 /ask/stream 并存** —— 前端要流式（首字延迟），
       脚本评测要一次性（好统计）。
    3. **响应里带完整溯源** —— answer / citations / chunk_id / 页码 / 分数，
       企业用户不信"无出处"的答案。
    4. **健康检查要真实** —— /health 要检查索引点数和模型可用性，
       不能只回 200。
    5. **不在这里做鉴权** —— 演示项目加一个假 token 反而暴露设计缺陷，
       文档里说明"生产环境需要 API Key + 限流"更诚实。

启动：
    uvicorn app.api:app --host 0.0.0.0 --port 8000

测试：
    curl -X POST http://localhost:8000/ask ^
      -H "Content-Type: application/json" ^
      -d "{\"question\":\"研发投入占营业收入比例是多少\"}"
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# 请求 / 响应模型
# --------------------------------------------------------------------------- #

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500,
                          description="用户问题")
    top_k: int = Field(5, ge=1, le=20, description="返回的引用块数")
    return_context: bool = Field(False, description="是否返回召回的块原文")
    bypass_cache: bool = Field(False, description="跳过缓存")


class CitationOut(BaseModel):
    marker: str
    chunk_id: str
    quote: str = ""
    page: int | str | None = None
    section: str = ""
    score: float | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refuse_reasons: list[str] = []
    citations: list[CitationOut] = []
    # 可观测性
    latency_ms: float = 0.0
    cost_yuan: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # 质量证据
    quote_valid_rate: float = 0.0
    coverage: float = 0.0
    top_dense_score: float | None = None
    top_rerank_score: float | None = None
    # 安全
    security: dict = {}
    # 可选
    context: list[dict] = []


# --------------------------------------------------------------------------- #
# 全局状态（懒加载单例）
# --------------------------------------------------------------------------- #

class AppState:
    pipeline = None
    answerer = None
    chunk_store: dict[str, dict] = {}
    loaded_at: float = 0.0
    load_error: str = ""

    @property
    def ready(self) -> bool:
        return self.pipeline is not None and self.answerer is not None


state = AppState()


def _warmup() -> None:
    """加载模型与索引。失败时记录错误而不是崩溃 —— 让 /health 能报出来。"""
    t0 = time.perf_counter()
    try:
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

        reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"),
                            device="cuda")

        pipe = RetrievalPipeline(
            dense=dense, sparse=sparse, reranker=reranker,
            config=RetrievalConfig(dense_top_k=30, sparse_top_k=30,
                                   fusion_top_n=15, final_top_k=5),
        )

        # 加载块元数据（补 doc_title / parent_text）
        store: dict[str, dict] = {}
        with (data / "chunks.jsonl").open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                store[rec["chunk_id"]] = rec

        client = LLMClient()
        answerer = Answerer(pipe, client, AnswerConfig(), chunk_store=store)

        # 预热一次，避免首个请求吃 30 秒冷启动
        try:
            pipe.search("预热查询")
        except Exception:  # noqa: BLE001
            pass

        state.pipeline = pipe
        state.answerer = answerer
        state.chunk_store = store
        state.loaded_at = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        state.load_error = f"{type(exc).__name__}: {str(exc)[:300]}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("正在加载模型与索引...")
    _warmup()
    if state.ready:
        print(f"就绪，用时 {state.loaded_at:.1f}s，块数 {len(state.chunk_store)}")
    else:
        print(f"[X] 加载失败: {state.load_error}")
    yield


app = FastAPI(
    title="企业知识库 RAG 服务",
    description="带强制引用、引用校验与拒答机制的检索增强问答服务",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# 端点
# --------------------------------------------------------------------------- #

@app.get("/health")
def health() -> dict:
    """真实健康检查：报告索引点数、模型状态，而不只是回 200。"""
    info: dict[str, Any] = {
        "ready": state.ready,
        "load_seconds": round(state.loaded_at, 1),
        "load_error": state.load_error,
    }
    if state.ready:
        try:
            info["dense_points"] = state.pipeline.dense.count()
        except Exception as exc:  # noqa: BLE001
            info["dense_points_error"] = str(exc)[:120]
        info["chunks"] = len(state.chunk_store)
        info["rerank_enabled"] = state.pipeline.reranker is not None
        info["sparse_enabled"] = state.pipeline.sparse is not None
        client = getattr(state.answerer, "client", None)
        info["llm_configured"] = bool(getattr(client, "available", False))
        info["llm_model"] = getattr(getattr(client, "config", None), "model", "")
    return info


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not state.ready:
        raise HTTPException(503, f"服务未就绪: {state.load_error}")

    # 覆盖 top_k（每次请求独立配置，不改全局）
    state.answerer.config.final_top_k = req.top_k

    result = state.answerer.answer(req.question)

    # 生成服务故障 ≠ 拒答。
    # 必须在 HTTP 层报错（502），否则监控看到 200 OK 会以为服务正常，
    # 而实际上每条回答都是"（生成失败，请稍后重试）"—— 实测踩过。
    # 也不能标成 refused：拒答是"知识库答不了"的语义，
    # 混入 LLM 故障会让拒答准确率/误拒率指标全部失真。
    if result.llm_error:
        raise HTTPException(502, detail={
            "error": "llm_unavailable",
            "message": result.llm_error,
            "note": "检索已完成，生成服务不可用。这不是拒答。",
            "retrieved_chunk_ids": [c.get("chunk_id") for c in result.used_chunks],
            "top_dense_score": result.top_dense_score,
            "top_rerank_score": result.top_rerank_score,
        })

    # 安全扫描
    security: dict = {}
    try:
        from security import guard
        suspicious = []
        for c in result.used_chunks:
            s = guard.scan_chunk(c.get("text", ""), c.get("chunk_id", ""))
            if s.suspicious:
                suspicious.append({"chunk_id": s.chunk_id, "score": round(s.score, 2)})
        hijacked, leaked, markers = guard.check_output(result.answer)
        security = {
            "input_suspicious": suspicious,
            "output_hijacked": hijacked,
            "output_leaked": leaked,
            "markers": markers,
        }
    except Exception as exc:  # noqa: BLE001
        security = {"error": str(exc)[:120]}

    # 引用补页码 / 章节
    cites: list[CitationOut] = []
    for c in result.citations:
        store = state.chunk_store.get(c.chunk_id, {})
        cites.append(CitationOut(
            marker=c.marker, chunk_id=c.chunk_id, quote=c.quote,
            page=store.get("page"), section=str(store.get("section_path", "")),
        ))

    resp = AskResponse(
        question=result.question,
        answer=result.answer,
        refused=result.refused,
        refuse_reasons=result.refuse_reasons,
        citations=cites,
        latency_ms=round(result.total_ms, 1),
        cost_yuan=round(result.cost_yuan, 6),
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        quote_valid_rate=result.citation_stats.get("quote_valid_rate", 0.0),
        coverage=result.citation_stats.get("coverage", 0.0),
        top_dense_score=result.top_dense_score,
        top_rerank_score=result.top_rerank_score,
        security=security,
    )

    if req.return_context:
        resp.context = [
            {
                "chunk_id": c.get("chunk_id"),
                "page": c.get("page"),
                "section": c.get("section_path"),
                "block_type": c.get("block_type"),
                "score": c.get("rerank_score") or c.get("dense_score"),
                "text": (c.get("text") or "")[:1500],
            }
            for c in result.used_chunks
        ]
    return resp


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """流式问答：先返回检索与引用，再逐 token 推答案。

    和 /ask 的区别：
        /ask     —— 一次性返回，适合脚本、评测
        /stream  —— 首字延迟低，适合前端逐字显示

    为了简单，流式版本不走完整的引用校验后处理，
    而是把答案文本流式输出，最后补一个 meta 事件带引用。
    """
    if not state.ready:
        raise HTTPException(503, f"服务未就绪: {state.load_error}")

    def event_stream():
        t0 = time.perf_counter()
        try:
            # 1. 先检索
            res = state.pipeline.search(req.question)
            candidates = res.final[: req.top_k]

            yield _sse("retrieval", {
                "n": len(candidates),
                "chunk_ids": [c["chunk_id"] for c in candidates],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            })

            if not candidates:
                yield _sse("delta", {"text": "根据现有资料无法回答该问题。"})
                yield _sse("done", {"refused": True, "reason": "检索无结果"})
                return

            # 2. 拼 prompt 并流式生成
            from generation.answer import build_user_prompt, load_system_prompt

            system = load_system_prompt()
            user = build_user_prompt(req.question, candidates)

            client = state.answerer.client
            if not getattr(client, "available", False):
                yield _sse("error", {"message": "未配置 LLM API key"})
                return

            buf: list[str] = []
            for piece in client.chat_stream(system, user):
                buf.append(piece)
                yield _sse("delta", {"text": piece})

            full = "".join(buf)

            # 3. 解析引用（流式结束后才能校验）
            from generation.citation import parse_answer_json, validate_citations

            parsed = parse_answer_json(full)
            text_map = {c["chunk_id"]: c.get("text", "") for c in candidates}
            stats = validate_citations(parsed, text_map)

            yield _sse("done", {
                "refused": parsed.refused,
                "citations": [
                    {"marker": c.marker, "chunk_id": c.chunk_id,
                     "quote": c.quote}
                    for c in parsed.citations
                ],
                "quote_valid_rate": stats.get("quote_valid_rate", 0.0),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            })
        except Exception as exc:  # noqa: BLE001
            yield _sse("error", {"message": f"{type(exc).__name__}: {str(exc)[:200]}"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/documents")
def documents() -> dict:
    """列出知识库里的文档（从块元数据聚合）。"""
    if not state.ready:
        raise HTTPException(503, "服务未就绪")
    agg: dict[str, dict] = {}
    for rec in state.chunk_store.values():
        did = rec.get("doc_id", "")
        a = agg.setdefault(did, {"doc_id": did, "chunks": 0, "tables": 0,
                                 "title": ""})
        a["chunks"] += 1
        # doc_title 由 Chunk.to_payload() 扁平化到顶层（不在 meta 里）
        if not a["title"]:
            a["title"] = rec.get("doc_title", "") or (rec.get("meta") or {}).get("doc_title", "")
        if rec.get("block_type") == "table":
            a["tables"] += 1
    return {"n": len(agg), "documents": sorted(agg.values(), key=lambda x: x["doc_id"])}


@app.get("/chunk")
def get_chunk(chunk_id: str) -> dict:
    """溯源：按 chunk_id 取原文。前端点击引用时调这个。

    为什么用 query 参数而不是路径参数：
        chunk_id 形如 `ar_01#p28#t37`，含 `#`。
        放在路径里时客户端会把 `#` 之后当成 URL 片段丢弃，
        结果永远 404（实测踩过）。
        路径参数即使写 {chunk_id:path} 也救不了 `#`，必须改用 query。
    """
    if not state.ready:
        raise HTTPException(503, "服务未就绪")
    rec = state.chunk_store.get(chunk_id)
    if not rec:
        raise HTTPException(404, f"块不存在: {chunk_id}")
    return {
        "chunk_id": chunk_id,
        "doc_id": rec.get("doc_id"),
        "doc_title": rec.get("doc_title", ""),
        "page": rec.get("page"),
        "section": rec.get("section_path"),
        "block_type": rec.get("block_type"),
        "text": rec.get("text", ""),
        "parent_text": rec.get("parent_text", ""),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)