"""组装正式评测集：合并各来源候选，重新编号，划分 dev/test。

做三件事：
    1. 合并（main + unanswerable + injection），按题型排序，统一编号
    2. 去重（同问题只留一条）
    3. 分层划分 dev(20) / test(80)——**按题型分层**，保证两边题型配比一致

为什么分层而不是随机切：
    随机切可能出现"dev 里没有表格题"或"test 里不可回答题特别多"，
    导致阈值校准和最终指标不可比。
    分层抽样保证两个子集的题型分布接近。

用法：
    python scripts\\assemble_eval_set.py
    python scripts\\assemble_eval_set.py --no-split        # 只合并不切分
    python scripts\\assemble_eval_set.py --dev-ratio 0.2
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"

# 题型顺序与编号前缀
PREFIX = {"single": "s", "multi": "m", "table": "t",
          "unanswerable": "u", "injection": "i"}
ORDER = ["single", "multi", "table", "unanswerable", "injection"]

FIELDS = ["qid", "question", "type", "difficulty", "gold_answer",
          "gold_chunk_ids", "gold_doc_pages", "answerable", "notes",
          "_inject_into", "_inject_text"]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f)
                if (r.get("question") or "").strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=None,
                    help="候选 CSV 列表（默认自动发现 eval\\cand_*.csv）")
    ap.add_argument("--out", default=str(EVAL / "eval_set.csv"))
    ap.add_argument("--dev-ratio", type=float, default=0.2)
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.sources:
        sources = [Path(s) for s in args.sources]
    else:
        sources = sorted(EVAL.glob("cand_*.csv"))
        # 排除探针文件
        sources = [s for s in sources if "probe" not in s.name]

    if not sources:
        print("[X] 没找到候选文件（eval\\cand_*.csv）")
        return 1

    print("=" * 72)
    print("合并候选评测集")
    print("=" * 72)

    rows: list[dict] = []
    seen_q: set[tuple] = set()
    dup = 0
    for src in sources:
        got = read_csv(src)
        kept = 0
        for r in got:
            q = " ".join((r.get("question") or "").split())
            if not q:
                continue
            # 去重键必须区分题型。
            # 踩过：注入题**故意**沿用基底题目的原文（同一问题，但检索到的块被投毒），
            # 如果只按 question 去重，注入题会把对应的原题挤掉 ——
            # 结果 100 条只剩 90 条，而且丢失的全是正常的可回答题。
            rtype = (r.get("type") or "").strip()
            key = (q.lower(), rtype,
                   (r.get("_inject_into") or "").strip() if rtype == "injection" else "")
            if key in seen_q:
                dup += 1
                continue
            seen_q.add(key)
            r["question"] = q
            rows.append(r)
            kept += 1
        print(f"  {src.name:<26} {len(got):>3} 条 → 采用 {kept}")

    print(f"\n合并后 {len(rows)} 条（去重跳过 {dup} 条）")

    # 按题型排序并重新编号
    rng = random.Random(args.seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        t = (r.get("type") or "single").strip()
        by_type[t if t in PREFIX else "single"].append(r)

    merged: list[dict] = []
    for t in ORDER:
        bucket = by_type.get(t, [])
        rng.shuffle(bucket)
        for i, r in enumerate(bucket, 1):
            r["qid"] = f"{PREFIX[t]}{i:03d}"
            merged.append(r)

    print("\n题型分布:")
    for t in ORDER:
        n = len(by_type.get(t, []))
        if n:
            print(f"  {t:<14} {n:>3}")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    def write(path: Path, data: list[dict]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in data:
                w.writerow({k: r.get(k, "") for k in FIELDS})

    write(out_path, merged)
    print(f"\n已写入 {out_path}（{len(merged)} 条）")

    if args.no_split:
        print("\n[--no-split] 未划分 dev/test")
        return 0

    # ---------- 分层划分 ----------
    dev: list[dict] = []
    test: list[dict] = []
    for t in ORDER:
        bucket = [r for r in merged if r.get("type") == t]
        if not bucket:
            continue
        k = max(1, round(len(bucket) * args.dev_ratio)) if len(bucket) >= 3 else 0
        dev.extend(bucket[:k])
        test.extend(bucket[k:])

    dev_path = out_path.with_name(out_path.stem + "_dev.csv")
    test_path = out_path.with_name(out_path.stem + "_test.csv")
    write(dev_path, dev)
    write(test_path, test)

    print(f"\n已划分：")
    print(f"  dev  {dev_path.name:<22} {len(dev):>3} 条")
    print(f"  test {test_path.name:<22} {len(test):>3} 条")

    print("\n分层核对:")
    print(f"  {'题型':<14} {'dev':>5} {'test':>5} {'dev占比':>8}")
    for t in ORDER:
        nd = sum(1 for r in dev if r.get("type") == t)
        nt = sum(1 for r in test if r.get("type") == t)
        if nd or nt:
            pct = nd / (nd + nt) * 100 if (nd + nt) else 0
            print(f"  {t:<14} {nd:>5} {nt:>5} {pct:>7.0f}%")

    print(f"\n注意：dev 只用于校准拒答阈值和调 prompt，")
    print(f"      test 只在最后跑一次，用来报告简历数字。")
    print(f"      混着调就是数据泄漏。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())