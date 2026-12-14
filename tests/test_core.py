"""核心模块单元测试（不依赖 GPU / Qdrant / 外部模型）。

跑法：python -m pytest tests/ -v
     python tests/test_core.py          # 无 pytest 时的备用方式
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import (  # noqa: E402
    bootstrap_ci,
    mcnemar,
    mrr,
    ndcg_at_k,
    recall_at_k,
    wilson_ci,
)
from retrieval.fusion import dedupe_keep_order, linear_fusion, rrf, weighted_rrf  # noqa: E402


# --------------------------------------------------------------------------- #
# 检索指标
# --------------------------------------------------------------------------- #

def test_recall_basic():
    assert recall_at_k(["a", "b", "c"], ["b"], 5) == 1.0
    assert recall_at_k(["a", "b", "c"], ["z"], 5) == 0.0
    assert recall_at_k(["a"], ["a", "b"], 5) == 0.5     # 多 gold 只命中一个
    assert recall_at_k([], [], 5) == 1.0                # 不可回答题


def test_recall_respects_k():
    # gold("x") 排在第 6 位，k=5 时不算命中，k=6 才算
    assert recall_at_k(list("abcdex"), ["x"], 5) == 0.0
    assert recall_at_k(list("abcdex"), ["x"], 6) == 1.0
    # 边界：gold("e") 恰好是第 5 位，k=5 应命中
    assert recall_at_k(list("abcdex"), ["e"], 5) == 1.0


def test_mrr():
    assert mrr(["a", "b"], ["a"]) == 1.0
    assert mrr(["x", "a"], ["a"]) == 0.5
    assert mrr(["x", "y"], ["a"]) == 0.0


def test_ndcg_perfect_and_zero():
    assert abs(ndcg_at_k(["a", "b"], ["a", "b"], 10) - 1.0) < 1e-9
    assert ndcg_at_k(["x", "y"], ["a"], 10) == 0.0


def test_ndcg_multi_gold_reachable():
    """多 gold 时 IDCG 要用 min(|gold|, k)，否则永远到不了 1.0。"""
    score = ndcg_at_k(["a", "b"], ["a", "b"], 10)
    assert abs(score - 1.0) < 1e-9


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #

def test_mcnemar_significant():
    a = [True] * 30 + [False] * 5 + [True] * 5
    b = [False] * 30 + [False] * 5 + [True] * 5
    r = mcnemar(a, b)
    assert r["b"] == 30 and r["c"] == 0
    assert r["p_value"] < 0.05
    assert r["significant"] == 1.0


def test_mcnemar_not_significant():
    # 不一致对 5:4，样本太小，不显著
    a = [True] * 5 + [False] * 4
    b = [False] * 5 + [True] * 4
    r = mcnemar(a, b)
    assert r["p_value"] > 0.05


def test_mcnemar_identical():
    a = [True, False, True]
    r = mcnemar(a, a)
    assert r["n_discordant"] == 0
    assert r["p_value"] == 1.0


def test_mcnemar_length_mismatch():
    try:
        mcnemar([True], [True, False])
        raise AssertionError("应当抛异常")
    except ValueError:
        pass


def test_bootstrap_ci():
    vals = [1.0] * 60 + [0.0] * 20
    mean, lo, hi = bootstrap_ci(vals, n_boot=500, seed=1)
    assert abs(mean - 0.75) < 1e-9
    assert lo < mean < hi


def test_wilson_ci():
    lo, hi = wilson_ci(75, 100)
    assert lo < 0.75 < hi
    assert 0 <= lo <= 1 and 0 <= hi <= 1


# --------------------------------------------------------------------------- #
# 融合
# --------------------------------------------------------------------------- #

def test_rrf_basic():
    out = rrf([["a", "b"], ["b", "c"]], k=60)
    ids = [x[0] for x in out]
    assert ids[0] == "b"          # 两路都命中，分数最高


def test_rrf_scores_formula():
    out = dict(rrf([["a"], ["a"]], k=60))
    assert abs(out["a"] - 2 * (1 / 61)) < 1e-12


def test_rrf_empty():
    assert rrf([]) == []


def test_weighted_rrf():
    # b 在两条列表都出现：1.0/62 + 0.1/61 ≈ 0.01777
    # a 只在第一条出现：1.0/61 ≈ 0.01639
    # 权重差距不够大时，双路命中仍胜出 —— 这正是 RRF 奖励"共识"的体现
    out = weighted_rrf([["a", "b"], ["b"]], [1.0, 0.1], k=60)
    assert out[0][0] == "b"

    # 把第一路权重拉到压倒性优势，a 才能翻盘
    out2 = weighted_rrf([["a", "b"], ["b"]], [10.0, 0.1], k=60)
    assert out2[0][0] == "a"


def test_linear_fusion():
    d = [("a", 0.9), ("b", 0.5)]
    s = [("b", 10.0), ("c", 5.0)]
    out = linear_fusion(d, s, alpha=0.5)
    ids = [x[0] for x in out]
    assert "b" in ids


def test_dedupe():
    assert dedupe_keep_order(["a", "b", "a", "c"]) == ["a", "b", "c"]


# --------------------------------------------------------------------------- #
# 分块
# --------------------------------------------------------------------------- #

def test_chunker_parent_child():
    from ingest.chunker import Block, ParentChildChunker

    blocks = [
        Block("d1", 1, "第一章 总则", "heading", 1),
        Block("d1", 1, "第一条 为规范数据处理活动。" * 20, "text"),
    ]
    ck = ParentChildChunker(child_tokens=100, parent_tokens=300)
    chunks = ck.chunk(blocks)
    assert len(chunks) >= 1
    for c in chunks:
        assert c.chunk_id.startswith("d1#p1#")
        assert c.section_path == ("第一章 总则",)


def test_chunker_table_not_split():
    from ingest.chunker import Block, ParentChildChunker

    table = "| 年度 | 投入 |\n|---|---|\n" + "\n".join(f"| {y} | {y*10} |" for y in range(2000, 2100))
    blocks = [
        Block("d1", 1, "表1", "text"),
        Block("d1", 2, table, "table"),
    ]
    ck = ParentChildChunker(child_tokens=50, parent_tokens=100)
    chunks = ck.chunk(blocks)
    tables = [c for c in chunks if c.block_type == "table"]
    assert len(tables) == 1
    assert table in tables[0].text          # 整表保留，未切开
    assert "该表格包含字段" in tables[0].text  # 有摘要供检索


def test_chunker_child_smaller_than_parent():
    from ingest.chunker import Block, ParentChildChunker

    long_text = "这是一个用于测试分块的句子。" * 100
    blocks = [Block("d1", 1, long_text, "text")]
    ck = ParentChildChunker(child_tokens=100, parent_tokens=400)
    for c in ck.chunk(blocks):
        assert len(c.text) <= len(c.parent_text)


def test_chunker_invalid_params():
    from ingest.chunker import ParentChildChunker

    try:
        ParentChildChunker(child_tokens=500, parent_tokens=100)
        raise AssertionError("应当抛异常")
    except ValueError:
        pass


# --------------------------------------------------------------------------- #
# 引用
# --------------------------------------------------------------------------- #

def test_parse_answer_json_plain():
    from generation.citation import parse_answer_json

    raw = '{"answer":"答案[c1]","citations":[{"marker":"c1","chunk_id":"x#1","quote":"证据"}],"refused":false}'
    p = parse_answer_json(raw)
    assert p.answer == "答案[c1]"
    assert len(p.citations) == 1
    assert p.refused is False


def test_parse_answer_json_with_fence():
    from generation.citation import parse_answer_json

    raw = '```json\n{"answer":"a","citations":[],"refused":true}\n```'
    p = parse_answer_json(raw)
    assert p.answer == "a"
    assert p.refused is True


def test_parse_answer_json_broken():
    from generation.citation import parse_answer_json

    p = parse_answer_json("这不是 JSON")
    assert p.raw == "这不是 JSON"
    assert p.citations == []


def test_quote_check_exact():
    from generation.citation import check_quote_in_chunk

    text = "个人信息处理者应当取得个人同意，方可处理个人信息。"
    ok, ratio = check_quote_in_chunk("个人信息处理者应当取得个人同意", text)
    assert ok and ratio == 1.0


def test_quote_check_fabricated():
    from generation.citation import check_quote_in_chunk

    text = "个人信息处理者应当取得个人同意。"
    ok, ratio = check_quote_in_chunk("不需要任何授权即可处理个人信息", text)
    assert not ok
    assert ratio < 0.85


def test_quote_check_empty():
    from generation.citation import check_quote_in_chunk

    ok, ratio = check_quote_in_chunk("", "任意文本任意文本")
    assert not ok and ratio == 0.0


def test_validate_citations():
    from generation.citation import AnswerWithCitations, Citation, validate_citations

    parsed = AnswerWithCitations(
        answer="结论一 [c1]。结论二 [c2]。",
        citations=[
            Citation("c1", "d1#p1#1#c1", "个人信息处理者应当取得个人同意"),
            Citation("c2", "d1#p1#1#c1", "完全编造的引用内容啊啊啊"),
        ],
    )
    stats = validate_citations(parsed, {"d1#p1#1#c1": "个人信息处理者应当取得个人同意，方可处理。"})
    assert stats["total"] == 2
    assert stats["valid"] == 1
    assert stats["invalid"] == 1
    # 引用覆盖率：两句都带标记 -> 1.0
    assert stats["coverage"] == 1.0


def test_validate_citations_missing_chunk():
    from generation.citation import AnswerWithCitations, Citation, validate_citations

    parsed = AnswerWithCitations(
        answer="答案 [c1]",
        citations=[Citation("c1", "不存在#1", "whatever")],
    )
    stats = validate_citations(parsed, {})
    assert stats["invalid"] == 1
    assert "编造" in stats["invalid_details"][0]["reason"]


# --------------------------------------------------------------------------- #
# 拒答
# --------------------------------------------------------------------------- #

def test_refusal_no_citations():
    from generation.refusal import RefusalConfig, decide_refusal

    d = decide_refusal(config=RefusalConfig(), top_dense_score=0.9, has_citations=False)
    assert d.refuse is True


def test_refusal_high_score_answerable():
    from generation.refusal import RefusalConfig, decide_refusal

    d = decide_refusal(
        config=RefusalConfig(), top_dense_score=0.8, quote_valid_rate=1.0
    )
    assert d.refuse is False


def test_refusal_double_weak_signal():
    from generation.refusal import RefusalConfig, decide_refusal

    # 检索分低 + 引用率低 → 两个弱信号 → 拒答
    d = decide_refusal(
        config=RefusalConfig(), top_dense_score=0.1, quote_valid_rate=0.2
    )
    assert d.refuse is True


def test_refusal_single_weak_signal_not_enough():
    from generation.refusal import RefusalConfig, decide_refusal

    # 引用率略低（0.4 < 软阈值 0.5），但检索分很高（0.80）、引用并非全错
    # → 只有一个弱信号，不应拒答。
    #
    # 注意：这个用例原来用的是 top_dense_score=0.1。
    # 0.1 是"根本没检索到相关内容"，属于必须拒答的硬信号，
    # 拿它来验证"单弱信号不拒"是错的 —— 会掩盖真正的漏拒。
    d = decide_refusal(
        config=RefusalConfig(), top_dense_score=0.80, quote_valid_rate=0.40
    )
    assert d.refuse is False, f"不应拒答，实际理由: {d.reasons}"


def test_refusal_very_low_score_alone_refuses():
    from generation.refusal import RefusalConfig, decide_refusal

    # 检索分 0.10（远低于硬阈值 0.55）→ 即使引用看起来正常也必须拒。
    # 实际分布：可回答最低 0.64，不可回答 0.575/0.576。
    d = decide_refusal(
        config=RefusalConfig(), top_dense_score=0.10, quote_valid_rate=1.0
    )
    assert d.refuse is True, "极低分必须单独拒答"


def test_refusal_calibrated_boundary():
    from generation.refusal import RefusalConfig, decide_refusal

    # 实测最难判的区间：0.576 是真实"不可回答"查询的 top-1 分，
    # 0.64 是"可回答"的最低分。软件阈值 0.62 应当把两者分开。
    cfg = RefusalConfig()
    d_low = decide_refusal(config=cfg, top_dense_score=0.576, quote_valid_rate=None)
    assert d_low.refuse is True, "0.576 应判拒答"

    d_high = decide_refusal(config=cfg, top_dense_score=0.64, quote_valid_rate=1.0)
    assert d_high.refuse is False, "0.64 应判作答"


def test_refusal_rerank_scale_not_confused_with_dense():
    from generation.refusal import RefusalConfig, decide_refusal

    # rerank 分数尺度（0~1 但普遍 >0.9）与 dense 不同。
    # 高分 rerank 不能被 dense 阈值误伤。
    cfg = RefusalConfig()
    d = decide_refusal(
        config=cfg, top_rerank_score=0.92, top_dense_score=0.60,
        quote_valid_rate=1.0,
    )
    assert d.refuse is False, f"rerank 0.92 应作答，理由: {d.reasons}"


def test_refusal_model_says_unknown():
    from generation.refusal import RefusalConfig, decide_refusal

    d = decide_refusal(
        config=RefusalConfig(), top_dense_score=0.6,
        quote_valid_rate=1.0, model_refused=True,
    )
    assert d.refuse is True


def test_calibrate_threshold():
    from generation.refusal import calibrate_threshold

    samples = (
        [{"answerable": True, "top_dense_score": 0.7 + i * 0.005} for i in range(20)]
        + [{"answerable": False, "top_dense_score": 0.1 + i * 0.005} for i in range(20)]
    )
    r = calibrate_threshold(samples, target_misrefuse=0.10)
    assert "threshold" in r
    assert r["misrefuse_rate"] <= 0.10
    assert len(r["curve"]) > 0


# --------------------------------------------------------------------------- #
# 无 pytest 时的裸跑
# --------------------------------------------------------------------------- #

def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    print(f"\n{passed} passed, {failed} failed, {len(tests)} total")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_all())
