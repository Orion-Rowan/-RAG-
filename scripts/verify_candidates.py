"""候选评测集的自动校验：找出最可能错的 gold_answer。

为什么需要它：
    75 条候选由 LLM 生成，结构上都没问题（gold_chunk_ids 都存在），
    但 **gold_answer 可能算错或抄错**。
    人工逐条核对 75 条很累，先用程序筛出可疑项，人只看可疑的。

三类检查：
    A. 数字核对   —— gold_answer 里的数字是否出现在所属块里
                     （不在 → 要么是算术结果，要么是幻觉，必须人工确认）
    B. 答案包含   —— gold_answer 的关键词是否出现在块里（覆盖率低 → 可疑）
    C. 算术标记   —— 问法含"相差/多多少/合计/增加/减少/比"的，
                     大概率需要计算，必须人工验算

用法：
    python scripts\\verify_candidates.py eval\\cand_main.csv
    python scripts\\verify_candidates.py eval\\cand_main.csv --type table
    python scripts\\verify_candidates.py eval\\cand_main.csv --only-suspicious
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# 需要计算的问法特征
ARITH_PAT = re.compile(
    r"相差|多多少|少多少|合计|总共|一共|增加|减少|增长|下降|"
    r"比.*(多|少|高|低)|之和|总共有|净额|差额|平均"
)

_PUNCT = re.compile(r"[\s，。；：、！？（）()【】\[\]“”\"'‘’·,.;:!?\-—…~/|]")


def norm(s: str) -> str:
    return _PUNCT.sub("", s or "").lower()


def numbers(s: str) -> list[str]:
    t = re.sub(r"(?<=\d),(?=\d{3})", "", s or "")
    t = t.translate(str.maketrans("０１２３４５６７８９．％", "0123456789.%"))
    out = []
    for n in re.findall(r"-?\d+(?:\.\d+)?", t):
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.append(n)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", nargs="?", default=str(ROOT / "eval" / "cand_main.csv"))
    ap.add_argument("--type", help="只看某题型")
    ap.add_argument("--only-suspicious", action="store_true")
    args = ap.parse_args()

    path = Path(args.csv_path)
    if not path.is_absolute():
        path = ROOT / path

    chunks: dict[str, dict] = {}
    with (DATA / "chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            chunks[r["chunk_id"]] = r

    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    if args.type:
        rows = [r for r in rows if r.get("type") == args.type]

    print("=" * 78)
    print(f"校验 {path.name}：{len(rows)} 条")
    print("=" * 78)

    stats = {"ok": 0, "num_missing": 0, "arith": 0, "low_cover": 0, "no_gold": 0}
    flagged: list[tuple[dict, list[str]]] = []

    for r in rows:
        qid = r.get("qid", "")
        q = r.get("question", "")
        gold = r.get("gold_answer", "")
        gids = [x.strip() for x in (r.get("gold_chunk_ids") or "").replace("，", "|").split("|")
                if x.strip()]
        notes: list[str] = []

        if not gids:
            stats["no_gold"] += 1
            notes.append("缺 gold_chunk_ids")
        else:
            text = "\n".join(chunks.get(g, {}).get("text", "") for g in gids)
            ntext = norm(text)

            # A. 数字核对（最多看 4 个，避免长答案噪声）
            gnums = numbers(gold)[:4]
            # 关键：数字也要用同一套归一化再比。
            # 踩过的坑：文本归一化把 "." 去掉了（15.92 → 1592），
            # 但这里拿未归一化的 "15.92" 去比，结果每条带小数的答案都被
            # 误报成"疑似幻觉"。同一类错误（两套表示没对齐）在本项目反复出现。
            missing = [n for n in gnums if norm(n) not in ntext]
            if missing:
                if ARITH_PAT.search(q):
                    stats["arith"] += 1
                    notes.append(f"算术题，答案数字 {missing} 不在原文（需人工验算）")
                else:
                    stats["num_missing"] += 1
                    notes.append(f"数字 {missing} 不在所属块（疑似幻觉！）")

            # B. 答案关键词覆盖率
            # 多跳题的答案是对两段资料的**综合转述**，本来就不会与原文重合，
            # 所以对 multi 跳过这项检查（否则每条都误报）。
            ng = norm(gold)
            if r.get("type") != "multi" and ng and len(ng) >= 6:
                bigrams = {ng[i:i+2] for i in range(len(ng) - 1)}
                cover = len({b for b in bigrams if b in ntext}) / len(bigrams)
                if cover < 0.25:
                    stats["low_cover"] += 1
                    notes.append(f"答案与块文本重合度低（{cover:.0%}）")

        if notes:
            flagged.append((r, notes))
        else:
            stats["ok"] += 1

    print(f"\n无问题        : {stats['ok']}")
    print(f"算术题待验算   : {stats['arith']}")
    print(f"数字不在原文   : {stats['num_missing']}  ← 优先人工看")
    print(f"答案重合度低   : {stats['low_cover']}")
    print(f"缺 gold        : {stats['no_gold']}")

    show = flagged if not args.only_suspicious else \
        [(r, n) for r, n in flagged if any("幻觉" in x or "重合度" in x for x in n)]

    print("\n" + "=" * 78)
    print(f"需要人工确认的 {len(show)} 条")
    print("=" * 78)
    for r, notes in show:
        if args.only_suspicious and not any("幻觉" in x or "重合度" in x for x in notes):
            continue
        print(f"\n[{r.get('qid')}] ({r.get('type')}) {r.get('question','')[:70]}")
        print(f"  gold_answer : {r.get('gold_answer','')[:100]}")
        print(f"  gold_chunks : {r.get('gold_chunk_ids','')}")
        for n in notes:
            mark = "!!" if ("幻觉" in n or "重合度" in n) else "  "
            print(f"  {mark} {n}")

    print("\n" + "=" * 78)
    print("人工审核建议顺序：")
    print("  1. 先看「数字不在原文」——这些最可能是错标")
    print("  2. 再验算「算术题」——LLM 算错很常见")
    print("  3. 「重合度低」通常是转述型答案，多半可接受")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())