"""查看 chunk 原文，用于评测集人工审核。

人工审核评测集时，必须能快速确认「这个 gold_chunk_id 里到底写了什么」。
没有这个工具，审核就只能靠猜，Recall 指标会全错。

用法：
    # 看指定块
    python scripts\\inspect_chunk.py spec_01#p46#287#c4
    python scripts\\inspect_chunk.py "spec_01#p46#287#c4 spec_01#p20#126#c2"

    # 看某文档的块列表（带序号，便于挑样本）
    python scripts\\inspect_chunk.py --doc ar_01 --limit 20
    python scripts\\inspect_chunk.py --doc ar_01 --tables

    # 搜索包含某关键词的块
    python scripts\\inspect_chunk.py --grep 研发投入 --limit 10

    # 核对评测集里所有 gold_chunk_ids 是否真实存在
    python scripts\\inspect_chunk.py --verify eval\\candidates.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_chunks() -> dict[str, dict]:
    path = DATA / "chunks.jsonl"
    if not path.exists():
        print(f"[X] 缺 {path}，先跑 build_index.py")
        raise SystemExit(1)
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[rec["chunk_id"]] = rec
    return out


def show(rec: dict, max_chars: int = 1500) -> None:
    print("=" * 78)
    print(f"chunk_id : {rec['chunk_id']}")
    print(f"doc_id   : {rec.get('doc_id','')}    page: {rec.get('page','')}")
    print(f"type     : {rec.get('block_type','')}")
    sec = rec.get("section_path", "")
    if sec:
        print(f"section  : {sec}")
    meta = rec.get("meta") or {}
    if meta:
        print(f"meta     : {meta}")
    print("-" * 78)
    text = rec.get("text", "")
    if len(text) > max_chars:
        print(text[:max_chars])
        print(f"\n…（共 {len(text)} 字，已截断）")
    else:
        print(text)
    parent = rec.get("parent_text", "")
    if parent and parent != text:
        print("\n" + "-" * 78)
        print(f"[父块，共 {len(parent)} 字]")
        print(parent[:max_chars])
        if len(parent) > max_chars:
            print(f"…（已截断）")
    print()


def cmd_doc(chunks: dict[str, dict], doc: str, limit: int, tables_only: bool) -> None:
    items = [c for c in chunks.values() if c.get("doc_id") == doc]
    if tables_only:
        items = [c for c in items if c.get("block_type") == "table"]
    items.sort(key=lambda c: (c.get("page", 0), c["chunk_id"]))
    print(f"{doc}: 共 {len(items)} 块" + ("（仅表格）" if tables_only else ""))
    for c in items[:limit]:
        flag = "[表]" if c.get("block_type") == "table" else \
               "[目]" if c.get("block_type") == "toc" else "   "
        head = c.get("text", "").replace("\n", " ")[:64]
        print(f"  p{c.get('page',''):<4} {flag} {c['chunk_id']:<26} {head}")
    if len(items) > limit:
        print(f"  … 还有 {len(items) - limit} 条（用 --limit 调整）")


def cmd_grep(chunks: dict[str, dict], kw: str, limit: int,
             doc: str | None = None) -> None:
    items = [c for c in chunks.values() if kw in c.get("text", "")]
    if doc:
        items = [c for c in items if c.get("doc_id") == doc]
    scope = f"{doc} 中" if doc else ""
    print(f"{scope}包含「{kw}」的块: {len(items)}")
    for c in items[:limit]:
        flag = "[表]" if c.get("block_type") == "table" else \
               "[目]" if c.get("block_type") == "toc" else "   "
        idx = c["text"].find(kw)
        snippet = c["text"][max(0, idx - 30): idx + 70].replace("\n", " ")
        print(f"  {flag} {c['chunk_id']:<26} …{snippet}…")
    if len(items) > limit:
        print(f"  … 还有 {len(items) - limit} 条")


def cmd_verify(chunks: dict[str, dict], csv_path: Path) -> int:
    """核对评测集里的 gold_chunk_ids 是否都存在。"""
    if not csv_path.exists():
        print(f"[X] 文件不存在: {csv_path}")
        return 1
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print(f"核对 {csv_path.name}：{len(rows)} 条")
    bad = 0
    for row in rows:
        qid = row.get("qid", "?")
        raw = (row.get("gold_chunk_ids") or "").strip()
        if not raw:
            if row.get("answerable", "1") == "1":
                print(f"  [警告] {qid} 可回答但没有 gold_chunk_ids")
            continue
        ids = [x.strip() for x in raw.replace("，", "|").split("|") if x.strip()]
        missing = [i for i in ids if i not in chunks]
        if missing:
            bad += 1
            print(f"  [X] {qid} 缺失: {missing}")
        else:
            print(f"  [OK] {qid} {len(ids)} 块")

    print(f"\n{'全部通过' if bad == 0 else f'{bad} 条有问题'}")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chunk_ids", nargs="*", help="要查看的 chunk_id")
    ap.add_argument("--doc", default=None, help="列出某文档的块")
    ap.add_argument("--grep", default=None, help="搜索含关键词的块")
    ap.add_argument("--tables", action="store_true", help="只看表格块")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--verify", default=None, help="核对评测集 CSV 的 gold_chunk_ids")
    args = ap.parse_args()

    chunks = load_chunks()

    if args.verify:
        return cmd_verify(chunks, Path(args.verify))
    # grep 优先于 doc：同时给出时可以按文档过滤再搜
    if args.grep:
        cmd_grep(chunks, args.grep, args.limit, doc=args.doc)
        return 0
    if args.doc:
        cmd_doc(chunks, args.doc, args.limit, args.tables)
        return 0
    if args.chunk_ids:
        for cid in args.chunk_ids:
            if cid in chunks:
                show(chunks[cid], args.max_chars)
            else:
                print(f"[X] 不存在: {cid}")
        return 0

    ap.print_help()
    print(f"\n可用文档: ", end="")
    docs = sorted({c.get("doc_id", "") for c in chunks.values()})
    print("  ".join(docs))
    print(f"总块数: {len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())