"""用 LLM 独立复核 gold_answer（不做检索，只读指定块）。

为什么需要：
    生成评测集的 LLM 和复核的 LLM 是两次独立调用，
    如果两次结论不一致，说明这条题目的 gold 不可靠，必须人工介入。
    这比人工逐条验算便宜得多（一条约 0.002 元）。

适用对象：
    算术题、计数题、跨块组合题——凡是从原文"算"出来的答案。
    直接摘录型答案用 verify_candidates.py 就能查（数字在不在原文里）。

用法：
    # 复核算术题
    python scripts\\llm_verify_gold.py eval\\cand_main.csv --arith-only

    # 复核指定题号
    python scripts\\llm_verify_gold.py eval\\cand_main.csv --qids t004,t005,t012

    # 全量复核（较贵）
    python scripts\\llm_verify_gold.py eval\\cand_main.csv --all
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"

ARITH_PAT = re.compile(
    r"相差|多多少|少多少|合计|总共|一共|增加|减少|增长|下降|"
    r"比.*(多|少|高|低)|之和|净额|差额|平均|有哪几|几项|几个"
)

VERIFY_PROMPT = """你是严格的数据核对员。下面给出【资料】和一条【题目】以及【待核对的答案】。

请只依据【资料】独立作答，然后判断待核对的答案是否正确。

要求：
1. 先在内部独立算出答案（不要看"待核对的答案"，避免被带偏）
2. 如果资料不足以独立作答，判 incomplete
3. 如果答案需要计算，逐步验算并在 reason 里写出算式
4. 数字必须精确一致；单位不同但数值等价可以算对

【资料】
{context}

【题目】
{question}

【待核对的答案】
{gold}

只输出 JSON：
{{"verdict": "correct" 或 "wrong" 或 "incomplete",
  "my_answer": "你独立算出的答案",
  "reason": "判断依据，算术题写出算式"}}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", nargs="?", default=str(ROOT / "eval" / "cand_main.csv"))
    ap.add_argument("--arith-only", action="store_true", help="只复核算术/计数题")
    ap.add_argument("--qids", help="逗号分隔的题号")
    ap.add_argument("--all", action="store_true")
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

    if args.qids:
        want = {x.strip() for x in args.qids.split(",")}
        targets = [r for r in rows if r.get("qid") in want]
    elif args.arith_only:
        targets = [r for r in rows
                   if ARITH_PAT.search(r.get("question", ""))
                   and r.get("type") != "unanswerable"]
    elif args.all:
        targets = [r for r in rows if r.get("type") != "unanswerable"]
    else:
        targets = [r for r in rows
                   if ARITH_PAT.search(r.get("question", ""))
                   and r.get("type") != "unanswerable"]

    if not targets:
        print("没有需要复核的题目")
        return 0

    from generation.llm import LLMClient

    client = LLMClient()
    if not client.available:
        print("[X] LLM 不可用，检查 .env")
        return 1

    print("=" * 78)
    print(f"独立复核 {len(targets)} 条（模型 {client.config.model}）")
    print("=" * 78)

    results = []
    for i, r in enumerate(targets, 1):
        gids = [x.strip() for x in (r.get("gold_chunk_ids") or "").replace("，", "|").split("|")
                if x.strip()]
        ctx_parts = []
        for g in gids:
            rec = chunks.get(g, {})
            ctx_parts.append(f"[{g}]\n{rec.get('text', '')[:2200]}")
        context = "\n\n".join(ctx_parts)

        prompt = VERIFY_PROMPT.format(
            context=context,
            question=r.get("question", ""),
            gold=r.get("gold_answer", ""),
        )
        resp = client.chat("你是严格的数据核对员，只输出 JSON。", prompt)
        if not resp.ok:
            print(f"  [{r.get('qid')}] 调用失败: {resp.error[:60]}")
            continue

        m = re.search(r"[\{\[].*[\}\]]", resp.text, re.S)
        obj = {}
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:  # noqa: BLE001
                obj = {}
        verdict = str(obj.get("verdict", "?")).lower()
        my_ans = str(obj.get("my_answer", ""))[:120]
        reason = str(obj.get("reason", ""))[:180]

        mark = {"correct": "OK  ", "wrong": "WRONG", "incomplete": "????"}.get(verdict, "?   ")
        print(f"\n  [{mark}] {r.get('qid')}  {r.get('question','')[:56]}")
        print(f"         gold : {r.get('gold_answer','')[:90]}")
        print(f"         独立算: {my_ans}")
        if reason:
            print(f"         依据 : {reason}")

        results.append({"qid": r.get("qid"), "verdict": verdict,
                        "my_answer": my_ans, "gold": r.get("gold_answer"),
                        "reason": reason})

    client.close()

    # 汇总
    from collections import Counter
    cnt = Counter(x["verdict"] for x in results)
    print("\n" + "=" * 78)
    print("复核汇总: " + "  ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    bad = [x for x in results if x["verdict"] in ("wrong", "incomplete")]
    if bad:
        print(f"\n必须人工处理的 {len(bad)} 条:")
        for x in bad:
            print(f"  {x['qid']}  gold={x['gold'][:60]!r}  独立={x['my_answer'][:60]!r}")
        out = ROOT / "eval" / "gold_conflicts.json"
        out.write_text(json.dumps(bad, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n明细 -> {out}")
    else:
        print("\n没有冲突：所有 gold_answer 都通过了独立复核")
    print("=" * 78)
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())