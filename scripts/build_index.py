"""解析 + 分块 + 建索引，一条龙跑通。

用法：
    python scripts\\build_index.py
    python scripts\\build_index.py --only spec_01
    python scripts\\build_index.py --skip-dense

产出：
    data/chunks.jsonl      所有块（含 parent_text，供生成用）
    data/bm25.pkl          BM25 索引
    data/qdrant/           向量库（Qdrant 本地文件模式，无需 Docker）
    reports/index_stats.md 索引统计报告

真实 API（与常见写法不同，踩过坑）：
    Block(doc_id, page, text, block_type, level, bbox, section_path)
    ParentChildChunker().chunk(blocks) -> list[Chunk]
    parse_pdf(path, backend="docling") -> list[Block]
    Tokenizer() / BM25Index(tokenizer) / .build(list[dict])
    Encoder(model_name, device) / .encode_docs(texts) / .encode_query(text)
    DenseIndex(encoder, collection=, url=) / .create() / .upsert(list[dict])
        —— DenseIndex 自己调 encoder 编码，不接受预计算向量
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CORPUS = ROOT / "corpus"
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

from ingest.chunker import ParentChildChunker  # noqa: E402
from ingest.parser import Block, parse_pdf  # noqa: E402


def read_manifest() -> list[dict]:
    with (CORPUS / "manifest.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def blocks_from_text_file(path: Path, doc_id: str) -> list[Block]:
    """纯文本（爬取的规范手册）按标题/段落切 Block，顺带清理导航噪声。"""
    text = path.read_text(encoding="utf-8", errors="ignore")
    noise = {
        "版本：", "纠错本页面", "搜索", "目录导航", "目录", "前言",
        "上一页", "下一页", "Prev", "Up", "Next",
        "&#x276E;", "&#x276F;", "&lt;", "&gt;",
    }
    blocks: list[Block] = []
    buf: list[str] = []
    page = 1

    def flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body and len(body) >= 2:
            blocks.append(Block(doc_id=doc_id, page=page, text=body,
                                block_type="text", level=0))
        buf = []

    for raw in text.splitlines():
        s = raw.strip()

        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            title = s.lstrip("#").strip().rstrip("#").strip()
            if title:
                blocks.append(Block(doc_id=doc_id, page=page, text=title,
                                    block_type="heading", level=min(level, 3)))
            continue

        if s.startswith("=========="):
            flush()
            page += 1
            continue

        if not s or s in noise:
            flush()
            continue

        buf.append(s)

    flush()
    return blocks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只处理指定 doc_id")
    ap.add_argument("--skip-dense", action="store_true", help="跳过向量索引")
    ap.add_argument("--backend", default="docling", choices=["docling", "pypdf"])
    ap.add_argument("--max-pages", type=int, default=0,
                    help="每个 PDF 最多解析页数（0=全部）。年报 160 页全解析约 2-4 分钟")
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    manifest = read_manifest()
    if args.only:
        manifest = [m for m in manifest if m["doc_id"] == args.only]
        if not manifest:
            print(f"[X] manifest 里没有 doc_id={args.only}")
            return 1

    # 文档标题传给 chunker：表格转 Markdown 后常丢掉公司名/年份，
# 需要用它给表格块补检索上下文（否则"广咨国际 2025 年研发费用"召不回）
    doc_titles = {m["doc_id"]: m.get("title", "") for m in read_manifest()}
    chunker = ParentChildChunker(doc_titles=doc_titles)
    all_chunks = []
    stats: list[dict] = []

    print("=" * 76)
    print("构建索引")
    print("=" * 76)

    for row in manifest:
        doc_id = row["doc_id"]
        path = CORPUS / row["filename"]
        if not path.exists():
            print(f"\n[{doc_id}] 文件不存在: {path.name}")
            continue

        print(f"\n[{doc_id}] {row['title'][:46]}  ({row['type']})")
        t0 = time.perf_counter()

        try:
            if path.suffix.lower() == ".pdf":
                if args.backend == "docling" and args.max_pages > 0:
                    from ingest.parser import _parse_with_docling

                    blocks = _parse_with_docling(path, page_range=(1, args.max_pages))
                else:
                    blocks = parse_pdf(path, backend=args.backend)
                for b in blocks:
                    if not getattr(b, "doc_id", ""):
                        b.doc_id = doc_id
            else:
                blocks = blocks_from_text_file(path, doc_id)
        except Exception as exc:  # noqa: BLE001
            print(f"    解析失败: {type(exc).__name__}: {str(exc)[:120]}")
            stats.append({"doc_id": doc_id, "title": row["title"],
                          "type": row["type"], "error": str(exc)[:80]})
            continue

        t_parse = time.perf_counter() - t0
        n_table = sum(1 for b in blocks if getattr(b, "block_type", "") == "table")
        n_head = sum(1 for b in blocks if getattr(b, "block_type", "") == "heading")
        print(f"    解析 {t_parse:5.1f}s  块 {len(blocks):>4}"
              f"（标题 {n_head}，表格 {n_table}）")

        if not blocks:
            print("    [warn] 无块，跳过")
            continue

        t0 = time.perf_counter()
        try:
            chunks = chunker.chunk(blocks)
        except Exception as exc:  # noqa: BLE001
            print(f"    分块失败: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        t_chunk = time.perf_counter() - t0

        n_table_chunks = sum(1 for c in chunks if c.block_type == "table")
        lens = [len(c.text) for c in chunks]
        avg_len = sum(lens) / len(lens) if lens else 0
        n_hash = len({c.content_hash for c in chunks})

        print(f"    分块 {t_chunk:5.1f}s  块 {len(chunks):>4}"
              f"（表格块 {n_table_chunks}）均长 {avg_len:.0f} 字  去重 {n_hash}")

        all_chunks.extend(chunks)
        stats.append({
            "doc_id": doc_id, "title": row["title"], "type": row["type"],
            "pages": row["pages"], "blocks": len(blocks), "headings": n_head,
            "tables": n_table, "chunks": len(chunks),
            "table_chunks": n_table_chunks, "avg_chars": round(avg_len, 1),
            "parse_s": round(t_parse, 1), "chunk_s": round(t_chunk, 1),
        })

    if not all_chunks:
        print("\n[X] 没有任何块，检查解析是否失败")
        return 1

    # ---------------- 去重 ----------------
    seen: set[str] = set()
    unique = []
    for c in all_chunks:
        if c.content_hash in seen:
            continue
        seen.add(c.content_hash)
        unique.append(c)

    payloads = [c.to_payload() for c in unique]

    # ---------------- 写 jsonl ----------------
    out = DATA / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for p in payloads:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\n[1] chunks.jsonl: {len(unique)} 条"
          f"（原 {len(all_chunks)}，去重 {len(all_chunks)-len(unique)}）")

    # ---------------- BM25 ----------------
    from retrieval.sparse import BM25Index, Tokenizer

    print(f"\n[2] 建 BM25（{len(payloads)} 块）")
    t0 = time.perf_counter()
    tk = Tokenizer()
    idx = BM25Index(tk)
    idx.build(payloads)
    bm25_path = DATA / "bm25.pkl"
    idx.save(bm25_path)
    print(f"    {time.perf_counter()-t0:.1f}s -> {bm25_path.name}")

    print("    冒烟测试:")
    for q in ["数据类型", "索引", "事务隔离", "研发投入", "数值范围", "创建表"]:
        hits = idx.search(q, top_k=3)
        ids = [h[0] for h in hits]
        print(f"      {q:<10} -> {ids}")

    # ---------------- 向量索引 ----------------
    if not args.skip_dense:
        print(f"\n[3] 建向量索引（{len(payloads)} 块）")
        try:
            from retrieval.dense import DenseIndex, Encoder

            enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
            # 本地文件模式：本机未装 Docker，不需要 Qdrant 服务
            dense = DenseIndex(enc, collection="kb_v1", path=str(DATA / "qdrant"))
            dense.create(recreate=True)

            t0 = time.perf_counter()
            n = dense.upsert(payloads)
            print(f"    入库 {n} 点  耗时 {time.perf_counter()-t0:.1f}s  "
                  f"count={dense.count()}")

            print("    冒烟测试:")
            for q in ["数值类型有哪些", "怎么创建索引", "什么是事务隔离级别"]:
                hits = dense.search(q, top_k=3)
                print(f"      {q:<16} -> {[(h.chunk_id, round(h.score,3)) for h in hits]}")

        except Exception as exc:  # noqa: BLE001
            import traceback
            print(f"    [fail] {type(exc).__name__}: {str(exc)[:200]}")
            traceback.print_exc(limit=4)

    # ---------------- 报告 ----------------
    md = ["# 索引统计", "", f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    md.append("| doc_id | 类型 | 页 | 解析块 | 标题 | 表格 | 分块 | 表格块 | 均长 | 解析s | 分块s |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in stats:
        if "error" in s:
            md.append(f"| {s['doc_id']} | {s['type']} | - | 失败 | | | | | | | |")
            continue
        md.append(
            f"| {s['doc_id']} | {s['type']} | {s['pages']} | {s['blocks']} | "
            f"{s['headings']} | {s['tables']} | {s['chunks']} | {s['table_chunks']} | "
            f"{s['avg_chars']} | {s['parse_s']} | {s['chunk_s']} |"
        )
    md.append("")
    total_table = sum(s.get("table_chunks", 0) for s in stats)
    md.append(f"**总计**：{len(unique)} 块，表格块 {total_table}"
              f"（{total_table/max(len(unique),1)*100:.1f}%）")
    (REPORTS / "index_stats.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n[4] 统计 -> {REPORTS / 'index_stats.md'}")

    print("\n" + "=" * 76)
    print(f"[√] 索引完成：{len(unique)} 块 / 表格块 {total_table}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
