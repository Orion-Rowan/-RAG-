"""Cross-encoder 重排。

Bi-encoder（embedding）vs Cross-encoder（rerank）—— 面试必问：
    Bi-encoder：query 和 doc 分别编码成向量，再算余弦。doc 向量可离线预计算，
                检索全库只算一次 query 向量 → 快，但 query 与 doc 无交互，精度有限。
    Cross-encoder：把 (query, doc) 拼一起送进模型，token 级全交叉注意力 → 准，但
                每个候选都要跑一遍前向 → 慢，**不可能用于全库检索**。
    所以工业界标准范式是两阶段：Bi-encoder 粗召回 top-50 → Cross-encoder 精排 top-5。

8GB 显存下 bge-reranker-v2-m3 (fp16) 约 1.1GB，批量 20 候选 × 512 token 约 100~300ms。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

__all__ = ["Reranker", "RerankResult"]


@dataclass
class RerankResult:
    chunk_id: str
    score: float
    text: str


class Reranker:
    """基于 FlagEmbedding 的 Cross-encoder 重排。

    参数
    ----
    model_name : HuggingFace 模型名，默认 BAAI/bge-reranker-v2-m3
    max_length : 截断长度。过长会拖慢且收益递减，512 是经验值
    batch_size : 8GB 卡建议 8~16
    use_fp16   : 有 GPU 就开
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        batch_size: int = 16,
        use_fp16: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._device = device
        self._use_fp16 = use_fp16
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from FlagEmbedding import FlagReranker

        kwargs = {"use_fp16": self._use_fp16}
        if self._device:
            kwargs["device"] = self._device
        self._model = FlagReranker(self.model_name, **kwargs)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_k: int = 5,
    ) -> tuple[list[RerankResult], float]:
        """对候选重排。

        参数
        ----
        candidates : [(chunk_id, text)]，来自粗召回（建议 20~50 个）
        top_k      : 保留前 k 个

        返回
        ----
        (重排结果, 耗时毫秒)
        """
        if not candidates:
            return [], 0.0

        self._ensure_loaded()
        t0 = time.perf_counter()

        pairs = [[query, text] for _, text in candidates]
        scores = self._model.compute_score(
            pairs,
            max_length=self.max_length,
            batch_size=self.batch_size,
            normalize=True,          # 映射到 0~1，便于和其他阶段对比
        )
        # 单条时 FlagEmbedding 返回标量
        if isinstance(scores, (int, float)):
            scores = [float(scores)]

        elapsed = (time.perf_counter() - t0) * 1000

        results = [
            RerankResult(chunk_id=cid, score=float(s), text=text)
            for (cid, text), s in zip(candidates, scores)
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k], elapsed


class MockReranker:
    """无模型时的占位实现（用于先把管线跑通、写测试）。

    用 query 词在文档中的覆盖率打分，效果当然远不如真模型，
    但能让 pipeline 的单元测试和接口联调不被模型下载阻塞。
    """

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_k: int = 5,
    ) -> tuple[list[RerankResult], float]:
        t0 = time.perf_counter()
        qchars = {c for c in query if "\u4e00" <= c <= "\u9fff"}
        out: list[RerankResult] = []
        for cid, text in candidates:
            if not qchars:
                score = 0.0
            else:
                hit = sum(1 for c in qchars if c in text)
                score = hit / len(qchars)
            out.append(RerankResult(cid, score, text))
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:top_k], (time.perf_counter() - t0) * 1000


if __name__ == "__main__":
    q = "个人信息处理者需要取得什么才能处理个人信息？"
    cands = [
        ("a1", "个人信息处理者应当取得个人同意，方可处理个人信息。"),
        ("a2", "2023年研发投入1200万元。"),
        ("a3", "处理个人信息应当遵循合法、正当、必要原则。"),
    ]
    r = MockReranker()
    res, ms = r.rerank(q, cands, top_k=3)
    print(f"MockReranker 耗时 {ms:.2f}ms")
    for x in res:
        print(f"  {x.chunk_id}  {x.score:.3f}  {x.text[:30]}")
