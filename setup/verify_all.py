"""全环境验收：一次性检查 Python / GPU / 各模块 / 端到端管线。

跑法：python setup\\verify_all.py
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS, FAIL, SKIP = [], [], []


def check(name):
    def deco(fn):
        try:
            detail = fn()
            PASS.append((name, detail or ""))
            print(f"  [OK]   {name:<34} {detail or ''}")
        except SkipTest as exc:
            SKIP.append((name, str(exc)))
            print(f"  [SKIP] {name:<34} {exc}")
        except Exception as exc:  # noqa: BLE001
            FAIL.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  [FAIL] {name:<34} {type(exc).__name__}: {exc}")
        return fn
    return deco


class SkipTest(Exception):
    pass


print("=" * 72)
print("RAG 项目环境验收")
print("=" * 72)

# --------------------------------------------------------------------------- #
print("\n[1] 基础环境")
# --------------------------------------------------------------------------- #

@check("Python 版本")
def _():
    v = sys.version.split()[0]
    assert v.startswith("3.11"), f"需要 3.11，当前 {v}"
    return v


@check("PyTorch")
def _():
    import torch
    return f"{torch.__version__}  CUDA={torch.cuda.is_available()}"


@check("GPU 算力实测")
def _():
    import torch
    if not torch.cuda.is_available():
        raise SkipTest("无 CUDA")
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        x @ x
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1000
    tflops = 2 * 2048**3 / (ms / 1000) / 1e12
    free, total = torch.cuda.mem_get_info()
    return f"{torch.cuda.get_device_name(0)}  {tflops:.1f} TFLOPS  显存 {free/1024**3:.1f}/{total/1024**3:.1f}GB"


# --------------------------------------------------------------------------- #
print("\n[2] 核心依赖")
# --------------------------------------------------------------------------- #

DEPS = [
    ("jieba", "jieba"),
    ("rank_bm25", "rank_bm25"),
    ("pydantic", "pydantic"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("qdrant_client", "qdrant_client"),
    ("streamlit", "streamlit"),
    ("pandas", "pandas"),
    ("docx", "python-docx"),
    ("pypdf", "pypdf"),
]

for mod_name, label in DEPS:
    def _m(m=mod_name):
        __import__(m)
        return ""
    _m.__name__ = f"dep_{mod_name}"
    check(label)(_m)


@check("sentence-transformers")
def _():
    import sentence_transformers
    return sentence_transformers.__version__


@check("FlagEmbedding")
def _():
    import FlagEmbedding
    return getattr(FlagEmbedding, "__version__", "ok")


@check("docling")
def _():
    import docling
    return getattr(docling, "__version__", "ok")


# --------------------------------------------------------------------------- #
print("\n[3] 项目模块")
# --------------------------------------------------------------------------- #

@check("ingest.chunker 分块")
def _():
    from ingest.chunker import Block, ParentChildChunker
    blocks = [
        Block("d1", 1, "第一章 总则", "heading", 1),
        Block("d1", 1, "第一条 内容。" * 60, "text"),
        Block("d1", 2, "| a | b |\n|---|---|\n| 1 | 2 |", "table"),
    ]
    chunks = ParentChildChunker(child_tokens=150, parent_tokens=400).chunk(blocks)
    n_tab = sum(1 for c in chunks if c.block_type == "table")
    assert n_tab == 1, "表格应整块保留"
    return f"{len(chunks)} 块（含 {n_tab} 表格）"


@check("retrieval.sparse BM25")
def _():
    from retrieval.sparse import BM25Index, Tokenizer
    idx = BM25Index(Tokenizer())
    idx.build([
        {"chunk_id": "a", "text": "个人信息处理者应当取得个人同意"},
        {"chunk_id": "b", "text": "研发投入占营业收入比例"},
    ])
    hits = idx.search("个人信息 同意", top_k=2)
    assert hits and hits[0][0] == "a", f"检索错误: {hits}"
    return f"命中 {hits[0][0]} score={hits[0][1]:.3f}"


@check("retrieval.fusion RRF")
def _():
    from retrieval.fusion import rrf
    out = rrf([["a", "b"], ["b", "c"]], k=60)
    assert out[0][0] == "b", "双路命中的 b 应排第一"
    return f"top={out[0][0]}"


@check("retrieval.pipeline 管线")
def _():
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.rerank import MockReranker
    from retrieval.sparse import BM25Index, Tokenizer
    sp = BM25Index(Tokenizer())
    sp.build([
        {"chunk_id": "c1", "text": "个人信息处理者应当取得个人同意", "doc_id": "d1", "page": 1},
        {"chunk_id": "c2", "text": "研发投入占比12.4%", "doc_id": "d1", "page": 2},
    ])
    pipe = RetrievalPipeline(sparse=sp, reranker=MockReranker(),
                             config=RetrievalConfig.ablation_3_hybrid_rerank())
    r = pipe.search("个人信息 同意")
    assert r.ids(), "管线无结果"
    return f"{len(r.ids())} 条, {r.total_ms:.1f}ms"


@check("generation.citation 引用校验")
def _():
    from generation.citation import AnswerWithCitations, Citation, validate_citations
    p = AnswerWithCitations(
        answer="结论 [c1][c2]",
        citations=[
            Citation("c1", "d#1", "个人信息处理者应当取得个人同意"),
            Citation("c2", "d#1", "编造的引用文本啊啊啊啊"),
        ],
    )
    st = validate_citations(p, {"d#1": "个人信息处理者应当取得个人同意，方可处理。"})
    assert st["valid"] == 1 and st["invalid"] == 1, st
    return f"有效 {st['valid']}/{st['total']}"


@check("generation.refusal 拒答")
def _():
    from generation.refusal import RefusalConfig, decide_refusal
    d1 = decide_refusal(config=RefusalConfig(), top_dense_score=0.8, quote_valid_rate=1.0)
    d2 = decide_refusal(config=RefusalConfig(), top_dense_score=0.1, quote_valid_rate=0.1)
    assert d1.refuse is False and d2.refuse is True
    return "高分作答 / 低分拒答"


@check("eval.metrics 指标")
def _():
    from eval.metrics import mcnemar, recall_at_k
    assert recall_at_k(["a", "b"], ["a"], 5) == 1.0
    r = mcnemar([True] * 20, [False] * 20)
    assert r["p_value"] < 0.05
    return f"McNemar p={r['p_value']:.4f}"


# --------------------------------------------------------------------------- #
print("\n[4] 端到端：假数据跑通检索管线")
# --------------------------------------------------------------------------- #

@check("端到端管线")
def _():
    from retrieval.fusion import rrf
    from retrieval.sparse import BM25Index, Tokenizer

    docs = [
        {"chunk_id": "doc07#p12#1#c1", "text": "第十二条 事件发生后应当在二十四小时内报告。", "doc_id": "doc07", "page": 12},
        {"chunk_id": "doc07#p3#1#c1", "text": "本规定适用于境内处理个人信息的企业。", "doc_id": "doc07", "page": 3},
        {"chunk_id": "doc15#p44#t1", "text": "该表格包含字段：年度、研发投入。2023年研发投入1200万元。", "doc_id": "doc15", "page": 44},
    ]
    tk = Tokenizer()
    bm25 = BM25Index(tk)
    bm25.build(docs)

    # 模拟 hybrid：BM25 结果 + 一个假的 dense 结果（重叠部分用于验证 RRF）
    q = "报告时限是多久"
    bm_hits = [cid for cid, _ in bm25.search(q, top_k=5)]
    dense_fake = ["doc07#p12#1#c1", "doc07#p3#1#c1"]
    fused = [cid for cid, _ in rrf([dense_fake, bm_hits], k=60, top_n=5)]

    assert "doc07#p12#1#c1" in fused, f"未召回正确块: {fused}"
    return f"BM25={len(bm_hits)} 融合后 top1={fused[0]}"


# --------------------------------------------------------------------------- #
print("\n" + "=" * 72)
total = len(PASS) + len(FAIL) + len(SKIP)
print(f"通过 {len(PASS)} / 失败 {len(FAIL)} / 跳过 {len(SKIP)}   共 {total} 项")
if FAIL:
    print("\n失败项：")
    for n, e in FAIL:
        print(f"  - {n}: {e}")
if SKIP:
    print("\n跳过项：")
    for n, e in SKIP:
        print(f"  - {n}: {e}")

if not FAIL:
    print("\n[√] 环境就绪，可以开始 Week 1 的数据解析工作了。")
print("=" * 72)

raise SystemExit(0 if not FAIL else 1)
