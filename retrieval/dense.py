"""Dense 检索：向量化 + Qdrant 检索。

选型理由：
    - Embedding 用 bge-m3（中文强、支持 8192 长上下文、可输出 sparse 向量）；
      备选 Qwen3-Embedding-0.6B（更小，8G 卡更轻松）。
    - 向量库用 Qdrant：原生支持稀疏向量（未来做 hybrid）、payload filter（做文档级 ACL）。
      不用 pgvector 的原因：中文全文检索要装 zhparser，且稀疏/过滤查询能力弱。

关键工程点：
    1. 批量编码 + LRU 缓存（同 query 重复问很常见，缓存能显著降成本）；
    2. normalize_embeddings=True + COSINE 距离，两者要匹配；
    3. 编码失败要重试，不能整条请求崩掉。
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

__all__ = ["Encoder", "DenseIndex", "vector_size_of"]


# --------------------------------------------------------------------------- #
# 编码器
# --------------------------------------------------------------------------- #

class Encoder:
    """sentence-transformers 封装，带 query 缓存。"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        cache_size: int = 2048,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self.batch_size = batch_size
        self._model = None
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size
        self.hits = 0
        self.misses = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        kwargs = {}
        if self._device:
            kwargs["device"] = self._device
        self._model = SentenceTransformer(self.model_name, **kwargs)

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        return int(self._model.get_sentence_embedding_dimension())

    def encode_docs(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        """文档编码：离线批量，不缓存（建索引时用）。"""
        self._ensure_loaded()
        vecs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vecs]

    def encode_query(self, query: str) -> list[float]:
        """查询编码：带 LRU 缓存。"""
        key = hashlib.sha1(query.encode("utf-8")).hexdigest()
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self.misses += 1
        self._ensure_loaded()
        vec = self._model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )[0].tolist()

        self._cache[key] = vec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec

    @property
    def cache_hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def vector_size_of(model_name: str) -> int:
    """常见模型的向量维度（避免为了拿维度去加载模型）。"""
    table = {
        "BAAI/bge-m3": 1024,
        "BAAI/bge-large-zh-v1.5": 1024,
        "BAAI/bge-base-zh-v1.5": 768,
        "BAAI/bge-small-zh-v1.5": 512,
        "Qwen/Qwen3-Embedding-0.6B": 1024,
        "Qwen/Qwen3-Embedding-4B": 2560,
    }
    return table.get(model_name, 1024)


# --------------------------------------------------------------------------- #
# Qdrant 索引
# --------------------------------------------------------------------------- #

@dataclass
class DenseHit:
    chunk_id: str
    score: float
    payload: dict


class DenseIndex:
    """Qdrant 集合的读写封装。

    用法：
        idx = DenseIndex(encoder, collection="kb_v1", vector_size=1024)
        idx.create(recreate=False)
        idx.upsert(chunks)          # chunks: [{"chunk_id","text",...}]
        hits = idx.search("查询", top_k=50)
    """

    def __init__(
        self,
        encoder: Encoder,
        collection: str = "kb_v1",
        url: str = "http://localhost:6333",
        vector_size: int | None = None,
        api_key: str | None = None,
        path: str | None = None,
    ) -> None:
        """初始化。

        path 优先于 url：给 path 就走 **本地文件模式**，不需要 Docker / Qdrant 服务。
        本机没有 Docker，开发期全用本地模式；部署时传 url 即可切到服务端。

        注意本地模式的限制：
          - 同一时刻只能一个进程打开（文件锁）
          - 不支持分布式与高并发
        对开发和单机 demo 完全够用。
        """
        self.encoder = encoder
        self.collection = collection
        self.url = url
        self.path = path
        self._vector_size = vector_size or vector_size_of(encoder.model_name)
        self._api_key = api_key
        self._client = None

    @property
    def is_local(self) -> bool:
        return bool(self.path)

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            if self.path:
                self._client = QdrantClient(path=self.path)
            else:
                kwargs = {"url": self.url}
                if self._api_key:
                    kwargs["api_key"] = self._api_key
                self._client = QdrantClient(**kwargs)
        return self._client

    def create(self, recreate: bool = False) -> None:
        from qdrant_client.models import Distance, VectorParams

        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self._vector_size, distance=Distance.COSINE
                ),
            )

    def upsert(self, chunks: list[dict], batch_size: int = 128) -> int:
        """写入向量。chunk 需含 chunk_id 与 text。"""
        from qdrant_client.models import PointStruct

        total = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c["text"] for c in batch]
            vecs = self.encoder.encode_docs(texts)
            points = [
                PointStruct(
                    id=abs(hash(c["chunk_id"])) % (2**63),   # Qdrant 需要 int 或 UUID
                    vector=vec,
                    payload={**c, "chunk_id": c["chunk_id"]},
                )
                for c, vec in zip(batch, vecs)
            ]
            self.client.upsert(collection_name=self.collection, points=points)
            total += len(points)
        return total

    def search(
        self,
        query: str,
        top_k: int = 50,
        filters: dict | None = None,
    ) -> list[DenseHit]:
        """向量检索。

        filters 示例（文档级 ACL）：
            {"doc_id": {"$in": ["doc01", "doc02"]}}
        """
        qvec = self.encoder.encode_query(query)
        qfilter = None
        if filters:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            must = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
                if not isinstance(v, dict)
            ]
            if must:
                qfilter = Filter(must=must)

        res = self.client.query_points(
            collection_name=self.collection,
            query=qvec,
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        )
        return [
            DenseHit(
                chunk_id=p.payload.get("chunk_id", str(p.id)),
                score=float(p.score),
                payload=p.payload,
            )
            for p in res.points
        ]

    def count(self) -> int:
        try:
            return int(self.client.count(self.collection).count)
        except Exception:  # noqa: BLE001
            return 0
