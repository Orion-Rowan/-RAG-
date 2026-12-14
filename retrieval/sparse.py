"""BM25 稀疏检索（jieba 分词 + rank_bm25）。

为什么自己实现而不用 ES：
    语料规模几千 chunk，内存 BM25 完全够用，且**每一步可控、可解释**，
    便于做消融实验和向面试官讲清原理。生产环境才需要 ES/OpenSearch。

中文 BM25 的成败 90% 取决于分词质量：
    - 必须加自定义词典（领域术语被切碎会直接毁掉召回）
    - 必须去停用词（"的""是"这类词在 BM25 里制造噪声）
"""

from __future__ import annotations

import json
import math
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["BM25Index", "Tokenizer"]

# 中文停用词（精简版，够用即可）
STOPWORDS = set("""
的 了 和 是 就 都 而 及 与 或 一 一个 上 也 很 到 说 要 去 你 我 他 她 它 们
这 那 这个 那个 这些 那些 有 在 中 为 以 对 从 被 把 让 给 但 并 且 如果 因为 所以
可以 能够 进行 通过 根据 按照 关于 对于 由于 以及 等 等等 之 其 该 此 本 该等
""".split())

# 中英文混合切分
_ZH_SEG = re.compile(r"[\u4e00-\u9fff]+")
_EN_SEG = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")
_NUM_SEG = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Tokenizer:
    """jieba 分词封装，带自定义词典、停用词与 bigram 补充。

    ⚠️ 中文 BM25 最容易踩的坑（实测踩过）：
        文档 "个人信息处理者" → jieba 切成 ['个人', '信息处理', '者']
        查询 "个人信息"       → jieba 切成 ['个人信息']
        两者交集为 0，BM25 直接漏召回！

    根因：jieba 是**全局最优路径**分词，同一串字在不同上下文里切法不同。
        "信息处理" 作为一个词存在时，"个人信息处理" 会被切成 个人/信息处理，
        而不是 个人信息/处理。

    三种解法（本类都支持，默认全开）：
        1. search_mode=True —— 用 cut_for_search，输出粗细粒度混合，
           上面那个文档会额外产出 '个人', '信息', '处理', '信息处理'，覆盖到 '信息'。
        2. bigram=True —— 额外产出相邻字二元组（个信/人信/信息…），
           这是无需词典也能大幅提升中文召回的通用手段。
        3. user_dict  —— 加领域词典，最精确但需要人工维护。
    """

    user_dict: Path | str | None = None
    remove_stopwords: bool = True
    min_len: int = 1
    search_mode: bool = True      # 用 cut_for_search 而非精确模式
    bigram: bool = True           # 追加中文二元组

    def __post_init__(self) -> None:
        import jieba
        self._jieba = jieba
        if self.user_dict and Path(self.user_dict).exists():
            jieba.load_userdict(str(self.user_dict))
        jieba.initialize()

    def __call__(self, text: str) -> list[str]:
        text = text.lower()
        tokens: list[str] = []

        # ---- 中文：jieba（可选搜索引擎模式）+ bigram ----
        for m in _ZH_SEG.finditer(text):
            run = m.group()
            if self.search_mode:
                words = self._jieba.cut_for_search(run)
            else:
                words = self._jieba.cut(run, cut_all=False)

            for w in words:
                w = w.strip()
                if not w or len(w) < self.min_len:
                    continue
                if self.remove_stopwords and w in STOPWORDS:
                    continue
                tokens.append(w)

            # bigram：连续两字窗口，覆盖"同一串字在不同上下文切法不同"的场景
            # 注意：只在纯中文片段上生成，不跨标点
            if self.bigram and len(run) >= 2:
                for i in range(len(run) - 1):
                    bg = run[i:i + 2]
                    if self.remove_stopwords and bg in STOPWORDS:
                        continue
                    tokens.append(bg)

        # ---- 英文/数字：正则单独抽取（jieba 对英文效果一般）----
        for pat in (_EN_SEG, _NUM_SEG):
            tokens.extend(pat.findall(text))

        return [t for t in tokens if t and t not in STOPWORDS]


class BM25Index:
    """内存 BM25 索引，可持久化。"""

    def __init__(self, tokenizer: Tokenizer, k1: float = 1.5, b: float = 0.75) -> None:
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.chunk_ids: list[str] = []
        self.payloads: dict[str, dict] = {}
        self._bm25 = None

    # ---------------- 建索引 ----------------

    def build(self, chunks: list[dict]) -> None:
        """chunks: [{"chunk_id":..., "text":..., ...}]"""
        from rank_bm25 import BM25Okapi

        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.payloads = {c["chunk_id"]: c for c in chunks}
        corpus = [self.tokenizer(c["text"]) for c in chunks]
        # 空文档会让 BM25 除零，塞一个占位 token
        corpus = [t if t else ["<empty>"] for t in corpus]
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)
        self._fix_degenerate_idf()

    def _fix_degenerate_idf(self) -> None:
        """修复小语料下 IDF 退化为 0 的问题（rank_bm25 的已知缺陷）。

        rank_bm25 的 IDF 公式：log((N - n + 0.5) / (n + 0.5))
            N=2, n=1 时 → log(1.5/1.5) = log(1) = 0，所有词权重归零，
            整个索引完全失效（返回全 0 分）。

        真实场景下 N 有几千个 chunk，n=1 的词 IDF 约 8.5，不会触发；
        但**冷启动、小语料、单元测试**一定会踩到。

        修法：对 idf <= 0 的词赋一个保底正权重 log(N+1)，保证打分可用。
        代价是极端小语料下词权重区分度下降 —— 这比"完全失效"好得多。
        """
        import math

        bm = self._bm25
        if not hasattr(bm, "idf"):
            return
        n_docs = len(self.chunk_ids)
        floor = math.log(n_docs + 1) if n_docs > 0 else 1.0
        fixed = 0
        for term, val in bm.idf.items():
            if not (val > 0):          # 处理 0 与负数（高 df 词）
                bm.idf[term] = floor
                fixed += 1
        self._idf_fixed = fixed

    # ---------------- 检索 ----------------

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise RuntimeError("索引未构建")
        q = self.tokenizer(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        ranked = sorted(
            zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        # 过滤掉 0 分（完全不相关）
        return [(cid, float(s)) for cid, s in ranked if s > 0]

    # ---------------- 持久化 ----------------

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(
                {
                    "chunk_ids": self.chunk_ids,
                    "payloads": self.payloads,
                    "k1": self.k1,
                    "b": self.b,
                },
                f,
            )

    def load(self, path: str | Path) -> None:
        from rank_bm25 import BM25Okapi

        with Path(path).open("rb") as f:
            data = pickle.load(f)
        self.chunk_ids = data["chunk_ids"]
        self.payloads = data["payloads"]
        self.k1 = data["k1"]
        self.b = data["b"]
        corpus = [self.tokenizer(self.payloads[cid]["text"]) for cid in self.chunk_ids]
        corpus = [t if t else ["<empty>"] for t in corpus]
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    docs = [
        {"chunk_id": "a1", "text": "第一条 为规范数据处理活动，保护个人信息权益，制定本规定。"},
        {"chunk_id": "a2", "text": "个人信息处理者应当取得个人同意，方可处理个人信息。"},
        {"chunk_id": "a3", "text": "2023年研发投入1200万元，占营业收入比例12.4%。"},
    ]
    tk = Tokenizer()
    idx = BM25Index(tk)
    idx.build(docs)

    for q in ["个人信息 同意", "研发投入占比", "处罚上限"]:
        print(f"\n查询: {q}")
        print("  分词:", tk(q))
        for cid, s in idx.search(q, top_k=3):
            print(f"  {cid}  score={s:.4f}")
