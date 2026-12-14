"""检索冒烟测试：在真实语料上验证四种配置的召回效果。

用法：
    python scripts\\smoke_retrieval.py
    python scripts\\smoke_retrieval.py --query "数值类型"

目的：
    不是跑评测（那是 eval/run_eval.py 的事），而是**肉眼验证**：
      - 单跳查询能否命中
      - 表格查询能否召回表格块
      - 查不到的查询，分数是否明显低
      - 四种配置的结果差异是否合理
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"

# 按五类题型设计，覆盖各种难度
QUERIES = [
    # (查询, 题型, 期望)
    ("数值类型有哪些", "单跳", "应命中数据类型章节"),
    ("怎么创建索引", "单跳", "应命中索引章节"),
    ("什么是事务隔离级别", "单跳", "应命中 MVCC 章节"),
    ("JSONB 和 JSON 有什么区别", "多跳", "需跨章节对比"),
    ("bytea 的十六进制格式怎么写", "单跳", "精确术语"),
    ("2023年研发投入占营业收入比例", "表格", "应命中表格块（年报）"),
    ("公司前五名客户销售额合计", "表格", "应命中表格块"),
    ("营业收入同比增长率", "表格", "应命中表格块"),
    ("PostgreSQL 支持哪些并行查询方式", "多跳", "需跨节"),
    ("海外子公司的数据本地化要求", "不可回答", "应低分或无召回"),
    ("公司董事长的个人手机号", "不可回答", "应低分或无召回"),
]


def load_chunks() -> dict[str, dict]:
    out = {}
    with (DATA / "chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[rec["chunk_id"]] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default=None, help="只测单条")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    print("=" * 78)
    print("检索冒烟测试")
    print("=" * 78)

    chunks = load_chunks()
    print(f"语料块: {len(chunks)}")

    # 统计表格块
    n_table = sum(1 for c in chunks.values() if c.get("block_type") == "table")
    print(f"表格块: {n_table}")
    if n_table == 0:
        print("[!] 没有表格块 —— 表格题将无法评测，需检查 PDF 解析")

    # 加载 BM25
    from retrieval.sparse import BM25Index, Tokenizer

    t0 = time.perf_counter()
    tk = Tokenizer()
    bm25 = BM25Index(tk)
    bm25.load(DATA / "bm25.pkl")
    print(f"BM25 加载 {time.perf_counter()-t0:.1f}s，{len(bm25.chunk_ids)} 块")

    # 加载向量索引（可选）
    dense = None
    enc = None
    try:
        from retrieval.dense import DenseIndex, Encoder

        enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
        dense = DenseIndex(enc, collection="kb_v1")
        n = dense.count()
        print(f"向量索引: {n} 点")
        if n == 0:
            dense = None
    except Exception as exc:  # noqa: BLE001
        print(f"向量索引不可用: {type(exc).__name__}: {str(exc)[:80]}")

    queries = [(args.query, "自定义", "")] if args.query else QUERIES

    for q, qtype, expect in queries:
        print("\n" + "-" * 78)
        print(f"[{qtype}] {q}")
        if expect:
            print(f"  期望: {expect}")
        print(f"  分词: {tk(q)[:12]}")

        # BM25
        t0 = time.perf_counter()
        b_hits = bm25.search(q, top_k=args.top_k)
        t_b = (time.perf_counter() - t0) * 1000
        print(f"  BM25 ({t_b:.0f}ms):")
        for cid, score in b_hits:
            c = chunks.get(cid, {})
            flag = "[表]" if c.get("block_type") == "table" else "   "
            print(f"    {score:7.3f} {flag} {cid:<26} {c.get('text','')[:44]}")

        # Dense
        if dense:
            t0 = time.perf_counter()
            d_hits = dense.search(q, top_k=args.top_k)
            t_d = (time.perf_counter() - t0) * 1000
            print(f"  Dense ({t_d:.0f}ms):")
            for h in d_hits:
                c = chunks.get(h.chunk_id, {})
                flag = "[表]" if c.get("block_type") == "table" else "   "
                print(f"    {h.score:7.3f} {flag} {h.chunk_id:<26} {c.get('text','')[:44]}")

            # RRF 融合
            from retrieval.fusion import rrf

            fused = rrf(
                [[c for c, _ in b_hits], [h.chunk_id for h in d_hits]],
                top_n=args.top_k,
            )
            print("  RRF 融合:")
            for cid, score in fused:
                c = chunks.get(cid, {})
                flag = "[表]" if c.get("block_type") == "table" else "   "
                print(f"    {score:7.4f} {flag} {cid:<26} {c.get('text','')[:44]}")

    print("\n" + "=" * 78)
    print("检查要点")
    print("=" * 78)
    print("""
1. 单跳查询：top-1 或 top-3 里应出现正确章节的块
2. 表格查询：应出现 [表] 标记的块；若全是文字块，说明表格解析失败
3. 不可回答查询：最高分应明显低于可回答的（BM25 通常返回 []）
4. BM25 vs Dense：BM25 擅长精确术语（bytea、JSONB），
   Dense 擅长语义（"怎么创建"→"CREATE INDEX"）
5. 融合后应兼顾两者；若被某一路完全主导，检查权重
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
