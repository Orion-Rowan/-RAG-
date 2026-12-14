"""校准检查：不可回答题的分数字，以及可回答题的分数字。

回答两个问题：
    1. 标成"不可回答"的题，rerank 分真的低吗？
       如果某题 rerank 分很高（>0.6），说明语料里其实有相关内容，
       它不该被标成不可回答 —— 这类是**标注错误**，必须改。
    2. 可回答题的分数字是多少？
       用来确定拒答阈值的上下界。

**这是校准拒答阈值的唯一依据，不能拍脑袋定。**

输出：
    分组的 dense / rerank 分数分布，以及建议阈值区间

用法：
    python scripts\\calibrate_refusal.py                      # 用 eval_set.csv
    python scripts\\calibrate_refusal.py --gold eval\\eval_set_dev.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(p / 100 * (len(s) - 1)))))
    return s[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "eval" / "eval_set.csv"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    gold_path = Path(args.gold)
    if not gold_path.is_absolute():
        gold_path = ROOT / gold_path

    rows = list(csv.DictReader(gold_path.open(encoding="utf-8-sig")))
    if args.limit:
        rows = rows[: args.limit]
    print("=" * 76)
    print(f"校准检查：{gold_path.name}（{len(rows)} 条）")
    print("=" * 76)

    from retrieval.dense import DenseIndex, Encoder
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.rerank import Reranker
    from retrieval.sparse import BM25Index, Tokenizer

    enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
    dense = DenseIndex(enc, collection="kb_v1", path=str(DATA / "qdrant"))
    sparse = BM25Index(Tokenizer())
    sparse.load(DATA / "bm25.pkl")
    reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"), device="cuda")
    pipe = RetrievalPipeline(dense=dense, sparse=sparse, reranker=reranker,
                            config=RetrievalConfig(dense_top_k=30, sparse_top_k=30,
                                                   fusion_top_n=15, final_top_k=5))

    ans_d, ans_r, una_d, una_r = [], [], [], []
    suspicious: list[dict] = []

    print(f"\n{'qid':<6} {'type':<13} {'dense':>7} {'rerank':>7}  问题")
    print("-" * 76)

    for r in rows:
        q = (r.get("question") or "").strip()
        if not q:
            continue
        answerable = (r.get("answerable") or "1").strip() != "0"
        qtype = r.get("type", "")
        try:
            res = pipe.search(q)
        except Exception as exc:  # noqa: BLE001
            print(f"{r.get('qid',''):<6} 检索失败: {str(exc)[:50]}")
            continue

        final = getattr(res, "final", [])
        if not final:
            print(f"{r.get('qid',''):<6} {qtype:<13} {'—':>7} {'—':>7}  {q[:36]}")
            continue

        top = final[0]
        ds = top.get("dense_score")
        rs = top.get("rerank_score")
        ds = float(ds) if ds is not None else 0.0
        rs = float(rs) if rs is not None else 0.0

        mark = ""
        if answerable:
            ans_d.append(ds); ans_r.append(rs)
        else:
            una_d.append(ds); una_r.append(rs)
            # 不可回答但重排分很高 → 标注可能有问题
            if rs >= 0.60:
                mark = "  ← 分太高，可能其实可答！"
                suspicious.append({"qid": r.get("qid"), "type": qtype,
                                   "question": q, "dense": ds, "rerank": rs,
                                   "top_chunk": top.get("chunk_id")})

        print(f"{r.get('qid',''):<6} {qtype:<13} {ds:>7.4f} {rs:>7.4f}  {q[:36]}{mark}")

    def report(name: str, ds: list[float], rs: list[float]) -> None:
        print(f"\n【{name}】共 {len(ds)} 条")
        if not ds:
            return
        for label, xs in (("dense ", ds), ("rerank", rs)):
            print(f"  {label}  min {min(xs):.4f}  p10 {pct(xs,10):.4f}  "
                  f"中位 {statistics.median(xs):.4f}  p90 {pct(xs,90):.4f}  "
                  f"max {max(xs):.4f}")

    print("\n" + "=" * 76)
    report("可回答题", ans_d, ans_r)
    report("不可回答题", una_d, una_r)

    # 阈值建议
    print("\n" + "=" * 76)
    print("阈值建议")
    print("=" * 76)
    if ans_r and una_r:
        ans_low = pct(ans_r, 10)
        una_high = pct(una_r, 90)
        print(f"  可回答 rerank p10 = {ans_low:.4f}   ← 阈值高于此会误拒 10%")
        print(f"  不可回答 rerank p90 = {una_high:.4f}  ← 阈值低于此会漏拒 10%")
        if ans_low > una_high:
            mid = (ans_low + una_high) / 2
            print(f"\n  两组可分！建议 rerank 软阈值 ≈ {mid:.2f}")
            print(f"    硬阈值（单独即拒）建议 ≈ {una_high + (ans_low-una_high)*0.3:.2f}")
        else:
            print(f"\n  ⚠ 两组重叠（{una_high:.4f} > {ans_low:.4f}）")
            print(f"    任何单一阈值都会同时造成误拒和漏拒")
            print(f"    必须靠多信号组合（引用有效率 + 模型自陈）")

    if ans_d and una_d:
        print(f"\n  dense：可回答 p10={pct(ans_d,10):.4f} / "
              f"不可回答 p90={pct(una_d,90):.4f}")
        gap = pct(ans_d,10) - pct(una_d,90)
        print(f"    区分度 {'较好' if gap > 0.05 else '很窄'}"
              f"（空隙 {gap:+.4f}）—— dense 只适合做兜底，不能做主判据")

    if suspicious:
        print("\n" + "=" * 76)
        print(f"⚠ {len(suspicious)} 条不可回答题的重排分 ≥0.60，需要人工确认")
        print("=" * 76)
        for s in suspicious:
            print(f"\n  [{s['qid']}] {s['question'][:64]}")
            print(f"        dense={s['dense']:.4f} rerank={s['rerank']:.4f}")
            print(f"        最高分块: {s['top_chunk']}")
            print(f"        → 用 inspect_chunk.py 看该块，确认是否真能回答")
        out = ROOT / "eval" / "unanswerable_suspicious.json"
        out.write_text(json.dumps(suspicious, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n  明细 -> {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())