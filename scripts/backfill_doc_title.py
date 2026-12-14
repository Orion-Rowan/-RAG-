"""给已有的 chunks.jsonl 补上 doc_title 字段（避免重跑 15 分钟的 Docling 解析）。

背景：
    chunker 现在会给每个块盖上 doc_title（来自 corpus/manifest.csv），
    但已经生成的 chunks.jsonl 里没有这个字段 —— 而重新解析需要 15 分钟。
    这个脚本从 manifest 读标题，直接回填，结果与重新构建完全一致。

幂等：已有 doc_title 的块不覆盖。

用法：
    python scripts\\backfill_doc_title.py            # 回填
    python scripts\\backfill_doc_title.py --dry-run  # 只看会改多少
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CORPUS = ROOT / "corpus"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    chunks_path = DATA / "chunks.jsonl"
    manifest_path = CORPUS / "manifest.csv"

    for p, name in ((chunks_path, "chunks.jsonl"), (manifest_path, "manifest.csv")):
        if not p.exists():
            print(f"[X] 找不到 {name}: {p}")
            return 1

    titles: dict[str, str] = {}
    with manifest_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            did = (row.get("doc_id") or "").strip()
            title = (row.get("title") or "").strip()
            if did and title:
                titles[did] = title

    print(f"manifest 标题: {len(titles)} 条")
    for did, t in sorted(titles.items()):
        print(f"  {did:<10} {t}")

    recs = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    print(f"\n块: {len(recs)}")

    filled = 0
    already = 0
    unknown_doc: set[str] = set()
    for r in recs:
        did = r.get("doc_id", "")
        if r.get("doc_title"):
            already += 1
            continue
        title = titles.get(did)
        if not title:
            unknown_doc.add(did)
            continue
        r["doc_title"] = title
        filled += 1

    print(f"  已有 doc_title : {already}")
    print(f"  本次回填       : {filled}")
    if unknown_doc:
        print(f"  [!] manifest 里没有这些 doc_id: {sorted(unknown_doc)}")

    # 表格块必须带头部上下文，否则表格检索会退回到"召不回"
    tables = [r for r in recs if r.get("block_type") == "table"]
    no_header = [t["chunk_id"] for t in tables if not t.get("text", "").startswith("【")]
    print(f"  表格块         : {len(tables)}（缺头部上下文 {len(no_header)} 个）")
    if no_header:
        print(f"  [!] 这些表格块没有【文档·页码·章节】头部，需要重跑 build_index:")
        for cid in no_header[:5]:
            print(f"      {cid}")
        print("      原因：头部是在 _make_table_chunk 里拼进 text 的，回填改不了 text。")

    if args.dry_run:
        print("\n[dry-run] 未写入")
        return 0

    if filled or any(not r.get("doc_title") for r in recs):
        backup = chunks_path.with_suffix(".jsonl.bak")
        shutil.copy2(chunks_path, backup)
        print(f"\n已备份 -> {backup.name}")
        with chunks_path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"已写入 {chunks_path}")
    else:
        print("\n无需改动")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())