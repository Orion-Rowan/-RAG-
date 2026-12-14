"""只建向量索引（复用已解析的 chunks.jsonl）。

为什么要这个脚本：
    Docling 解析 6 份文档要 15 分钟（年报表格密，TabFormer 很慢）。
    调向量库、换 embedding 模型、改 collection 名时反复全量重建太浪费。
    这里直接从 data/chunks.jsonl 读块，跳过解析和分块。

用法：
    python scripts\\build_dense_only.py
    python scripts\\build_dense_only.py --batch-size 16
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--collection", default="kb_v1")
    args = ap.parse_args()

    chunks_path = DATA / "chunks.jsonl"
    if not chunks_path.exists():
        print(f"[X] {chunks_path} 不存在，先跑 build_index.py")
        return 1

    print("=" * 74)
    print("建向量索引（复用 chunks.jsonl）")
    print("=" * 74)

    payloads = []
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            payloads.append(json.loads(line))
    print(f"块数: {len(payloads)}")

    n_table = sum(1 for p in payloads if p.get("block_type") == "table")
    print(f"其中表格块: {n_table}")

    from retrieval.dense import DenseIndex, Encoder

    print("\n加载 bge-m3（本地）...")
    t0 = time.perf_counter()
    enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda",
                  batch_size=args.batch_size)
    print(f"  就绪 {time.perf_counter()-t0:.1f}s  维度 {enc.dim}")

    dense_path = DATA / "qdrant"
    print(f"\n初始化本地向量库: {dense_path}")
    dense = DenseIndex(enc, collection=args.collection, path=str(dense_path))
    dense.create(recreate=True)
    print(f"  集合 {args.collection} 已创建")

    print(f"\n编码并入库 {len(payloads)} 块（每批 {args.batch_size}）...")
    t0 = time.perf_counter()
    ok = 0
    fail = 0
    for i in range(0, len(payloads), 128):
        batch = payloads[i:i + 128]
        try:
            ok += dense.upsert(batch)
        except Exception as exc:  # noqa: BLE001
            fail += len(batch)
            print(f"  批次 {i} 失败: {type(exc).__name__}: {str(exc)[:80]}")
        done = min(i + 128, len(payloads))
        if done % 512 == 0 or done == len(payloads):
            el = time.perf_counter() - t0
            print(f"  {done:>5}/{len(payloads)}  {el:6.1f}s  "
                  f"{done/max(el,0.01):5.1f} 块/s")

    print(f"\n入库完成: 成功 {ok}, 失败 {fail}, "
          f"耗时 {time.perf_counter()-t0:.1f}s, count={dense.count()}")

    print("\n冒烟测试:")
    for q in ["数值类型有哪些", "怎么创建索引", "研发投入占营业收入比例",
              "公司董事长的手机号"]:
        t0 = time.perf_counter()
        hits = dense.search(q, top_k=3)
        ms = (time.perf_counter() - t0) * 1000
        print(f"  {q:<22} ({ms:.0f}ms)")
        for h in hits:
            flag = "[表]" if h.payload.get("block_type") == "table" else "   "
            print(f"     {h.score:.4f} {flag} {h.chunk_id:<22} "
                  f"{h.payload.get('text','')[:38]}")

    print("\n" + "=" * 74)
    print(f"[√] 向量索引完成：{dense.count()} 点")
    print("=" * 74)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
