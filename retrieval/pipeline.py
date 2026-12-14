"""检索管线：四段可独立开关，为消融实验而生。

    配置 ①  dense only
    配置 ②  dense + sparse → RRF
    配置 ③  + rerank
    配置 ④  + query 改写

设计核心：**每个阶段都能单独关掉**，且每次查询都记录分阶段耗时与中间结果。
这样跑消融实验时只改一个开关，其余全不动 —— 这才能得出可信结论。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from retrieval.dense import DenseIndex
from retrieval.fusion import rrf
from retrieval.rerank import MockReranker, Reranker
from retrieval.sparse import BM25Index

__all__ = ["RetrievalConfig", "RetrievalResult", "RetrievalPipeline"]


@dataclass
class RetrievalConfig:
    """一次检索的配置。消融实验就是改这里的字段。"""
    use_sparse: bool = True          # 是否启用 BM25 混合
    use_rerank: bool = True          # 是否启用 cross-encoder 重排
    use_rewrite: bool = False        # 是否启用 query 改写
    dense_top_k: int = 50            # dense 粗召回数
    sparse_top_k: int = 50           # sparse 粗召回数
    rrf_k: int = 60                  # RRF 平滑常数
    fusion_top_n: int = 20           # 融合后候选数（送进 rerank）
    final_top_k: int = 5             # 最终返回数
    rerank_max_chars: int = 1200      # rerank 输入截断长度

    @classmethod
    def ablation_1_dense_only(cls) -> "RetrievalConfig":
        return cls(use_sparse=False, use_rerank=False)

    @classmethod
    def ablation_2_hybrid(cls) -> "RetrievalConfig":
        return cls(use_sparse=True, use_rerank=False)

    @classmethod
    def ablation_3_hybrid_rerank(cls) -> "RetrievalConfig":
        return cls(use_sparse=True, use_rerank=True)

    @classmethod
    def ablation_4_full(cls) -> "RetrievalConfig":
        return cls(use_sparse=True, use_rerank=True, use_rewrite=True)


@dataclass
class RetrievalResult:
    """一次检索的完整结果 + 诊断信息。"""
    query: str
    rewritten_queries: list[str] = field(default_factory=list)
    dense_ids: list[str] = field(default_factory=list)
    sparse_ids: list[str] = field(default_factory=list)
    fused_ids: list[str] = field(default_factory=list)
    final: list[dict] = field(default_factory=list)       # [{chunk_id, score, text, page, doc_id}]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())

    def ids(self) -> list[str]:
        return [x["chunk_id"] for x in self.final]


class RetrievalPipeline:
    """把 dense / sparse / fusion / rerank 串起来。"""

    def __init__(
        self,
        dense: DenseIndex | None = None,
        sparse: BM25Index | None = None,
        reranker: Reranker | MockReranker | None = None,
        rewriter=None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.rewriter = rewriter
        self.config = config or RetrievalConfig()

    # ------------------------------------------------------------------ #

    def search(self, query: str, config: RetrievalConfig | None = None) -> RetrievalResult:
        cfg = config or self.config
        res = RetrievalResult(query=query)

        # ---- 阶段 0：query 改写（可选）----
        queries = [query]
        if cfg.use_rewrite and self.rewriter is not None:
            t0 = time.perf_counter()
            try:
                queries = self.rewriter.rewrite(query) or [query]
            except Exception:  # noqa: BLE001  改写失败不能影响主流程
                queries = [query]
            res.rewritten_queries = queries
            res.timings_ms["rewrite"] = (time.perf_counter() - t0) * 1000

        # ---- 阶段 1：Dense 粗召回 ----
        t0 = time.perf_counter()
        dense_lists: list[list[str]] = []
        # 保留各路原始分数：拒答判定要用 top_dense_score，
        # 只传 chunk_id 会让拒答信号 1 永久失效（踩过的坑）。
        dense_score: dict[str, float] = {}
        sparse_score: dict[str, float] = {}
        if self.dense is not None:
            for q in queries:
                hits = self.dense.search(q, top_k=cfg.dense_top_k)
                dense_lists.append([h.chunk_id for h in hits])
                for h in hits:
                    # 同一 chunk 多 query 命中时取最高分
                    dense_score[h.chunk_id] = max(
                        dense_score.get(h.chunk_id, 0.0), float(h.score)
                    )
            res.dense_ids = dense_lists[0] if dense_lists else []
        res.timings_ms["dense"] = (time.perf_counter() - t0) * 1000

        # ---- 阶段 2：Sparse 粗召回（可选）----
        sparse_lists: list[list[str]] = []
        if cfg.use_sparse and self.sparse is not None:
            t0 = time.perf_counter()
            for q in queries:
                hits = self.sparse.search(q, top_k=cfg.sparse_top_k)
                sparse_lists.append([cid for cid, _ in hits])
                for cid, sc in hits:
                    sparse_score[cid] = max(sparse_score.get(cid, 0.0), float(sc))
            res.sparse_ids = sparse_lists[0] if sparse_lists else []
            res.timings_ms["sparse"] = (time.perf_counter() - t0) * 1000

        # ---- 阶段 3：融合 ----
        t0 = time.perf_counter()
        all_lists = dense_lists + sparse_lists
        if len(all_lists) > 1:
            fused = rrf(all_lists, k=cfg.rrf_k, top_n=cfg.fusion_top_n)
            res.fused_ids = [cid for cid, _ in fused]
        elif all_lists:
            res.fused_ids = all_lists[0][:cfg.fusion_top_n]
        else:
            res.fused_ids = []
        res.timings_ms["fusion"] = (time.perf_counter() - t0) * 1000

        if not res.fused_ids:
            return res

        # ---- 阶段 4：取回文本 ----
        candidates = self._fetch(res.fused_ids)

        # ---- 阶段 5：Rerank（可选）----
        if cfg.use_rerank and self.reranker is not None and candidates:
            t0 = time.perf_counter()
            pairs = [
                (c["chunk_id"], c["text"][: cfg.rerank_max_chars])
                for c in candidates
            ]
            try:
                ranked, _ = self.reranker.rerank(query, pairs, top_k=cfg.final_top_k)
                by_id = {c["chunk_id"]: c for c in candidates}
                res.final = [
                    {
                        **by_id[r.chunk_id],
                        "score": r.score,
                        "rerank_score": float(r.score),
                        "dense_score": dense_score.get(r.chunk_id),
                        "sparse_score": sparse_score.get(r.chunk_id),
                        "reranked": True,
                    }
                    for r in ranked
                    if r.chunk_id in by_id
                ]
            except Exception:  # noqa: BLE001  重排失败降级为融合顺序
                res.final = [
                    {
                        **c,
                        "dense_score": dense_score.get(c["chunk_id"]),
                        "sparse_score": sparse_score.get(c["chunk_id"]),
                        "reranked": False,
                    }
                    for c in candidates[: cfg.final_top_k]
                ]
            res.timings_ms["rerank"] = (time.perf_counter() - t0) * 1000
        else:
            res.final = [
                {
                    **c,
                    "dense_score": dense_score.get(c["chunk_id"]),
                    "sparse_score": sparse_score.get(c["chunk_id"]),
                    "reranked": False,
                }
                for c in candidates[: cfg.final_top_k]
            ]

        return res

    # ------------------------------------------------------------------ #

    def _fetch(self, chunk_ids: list[str]) -> list[dict]:
        """按 chunk_id 取回文本。优先用 BM25 的 payload（内存快），再退 Qdrant。"""
        out: list[dict] = []
        for cid in chunk_ids:
            payload = None
            if self.sparse is not None:
                payload = self.sparse.payloads.get(cid)
            if payload is None and self.dense is not None:
                payload = self._fetch_from_qdrant(cid)
            if payload is None:
                continue
            out.append({
                "chunk_id": cid,
                "text": payload.get("text", ""),
                "parent_text": payload.get("parent_text", payload.get("text", "")),
                "doc_id": payload.get("doc_id", ""),
                "page": payload.get("page", 0),
                "section_path": payload.get("section_path", ""),
                "block_type": payload.get("block_type", "text"),
            })
        return out

    def _fetch_from_qdrant(self, chunk_id: str) -> dict | None:
        try:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            pts, _ = self.dense.client.scroll(
                collection_name=self.dense.collection,
                scroll_filter=Filter(must=[FieldCondition(
                    key="chunk_id", match=MatchValue(value=chunk_id)
                )]),
                limit=1,
                with_payload=True,
            )
            if pts:
                return dict(pts[0].payload)
        except Exception:  # noqa: BLE001
            pass
        return None


# --------------------------------------------------------------------------- #
# 自测（不依赖 Qdrant / 模型）
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from retrieval.sparse import BM25Index, Tokenizer

    docs = [
        {"chunk_id": "c1", "text": "个人信息处理者应当取得个人同意，方可处理个人信息。",
         "doc_id": "d1", "page": 1},
        {"chunk_id": "c2", "text": "2023年研发投入1200万元，占营业收入比例12.4%。",
         "doc_id": "d1", "page": 44},
        {"chunk_id": "c3", "text": "处理个人信息应当遵循合法、正当、必要原则。",
         "doc_id": "d1", "page": 2},
    ]
    tk = Tokenizer()
    sp = BM25Index(tk)
    sp.build(docs)

    for name, cfg in [
        ("① dense only", RetrievalConfig.ablation_1_dense_only()),
        ("② hybrid", RetrievalConfig.ablation_2_hybrid()),
        ("③ hybrid+rerank", RetrievalConfig.ablation_3_hybrid_rerank()),
    ]:
        pipe = RetrievalPipeline(sparse=sp, reranker=MockReranker(), config=cfg)
        r = pipe.search("个人信息 同意")
        print(f"\n{name}")
        print("  fused:", r.fused_ids)
        print("  final:", r.ids())
        print("  timings:", {k: round(v, 2) for k, v in r.timings_ms.items()})
