"""查看某次评测中哪些题没命中，定位检索的弱点。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(run_path: str) -> int:
    path = Path(run_path)
    if not path.exists():
        print(f"[X] 不存在: {path}")
        return 1

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{path.name}: {len(rows)} 条\n")

    miss, hit = [], []
    for r in rows:
        gold = r.get("gold_chunk_ids") or []
        ret = r.get("retrieved_ids") or []
        if not gold:
            continue
        top5 = ret[:5]
        found = set(gold) & set(top5)
        (hit if found else miss).append((r, ret, gold))

    print(f"命中 {len(hit)} / 未命中 {len(miss)}\n")

    print("=" * 78)
    print("未命中的题目（这些是检索的真实弱点）")
    print("=" * 78)
    for r, ret, gold in miss:
        print(f"\n[{r.get('qid')}] ({r.get('type')}) {r.get('question')}")
        print(f"  gold : {gold}")
        print(f"  实际 : {ret[:5]}")
        # gold 是否在更靠后位置
        if gold and gold[0] in ret:
            print(f"  → gold 排在第 {ret.index(gold[0])+1} 位（top5 之外）")
        else:
            print(f"  → gold 完全未召回（top15 内也没有）")

    print("\n" + "=" * 78)
    print("命中的题目（确认排序）")
    print("=" * 78)
    for r, ret, gold in hit:
        rank = next((i + 1 for i, c in enumerate(ret[:5]) if c in set(gold)), None)
        print(f"  [{r.get('qid')}] rank {rank}  {r.get('question','')[:44]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else str(ROOT / "eval" / "runs" / "retrieval_probe.jsonl")))