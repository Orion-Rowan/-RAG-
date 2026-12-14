"""生成两份假的检索结果，用来跑通 metrics.py 和 compare_runs（自检用）。

跑法：
    python eval/demo_runs.py
    python -m eval.metrics --gold eval/eval_set_template.csv ^
        --run eval/results/demo_baseline.jsonl --run eval/results/demo_hybrid.jsonl
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

EVAL_SET = ROOT / "eval_set_template.csv"

# 构造 80 条合成评测集，模拟真实分布（单人自检用，真实项目请人工标注）
rng = random.Random(7)
TYPES = ["single"] * 32 + ["multi"] * 16 + ["table"] * 12 + ["unanswerable"] * 12 + ["injection"] * 8
rows = ["qid,question,type,difficulty,gold_answer,gold_chunk_ids,gold_doc_pages,answerable,notes"]

gold_map: dict[str, list[str]] = {}
for i, t in enumerate(TYPES, start=1):
    qid = f"q{i:03d}"
    if t == "unanswerable":
        gold: list[str] = []
        answerable = "0"
    else:
        n_gold = 2 if t == "multi" else 1
        gold = [f"doc{rng.randint(1,20):02d}#p{rng.randint(1,60)}#c{rng.randint(1,5)}" for _ in range(n_gold)]
        answerable = "1"
    gold_map[qid] = gold
    rows.append(
        f"{qid},合成问题{i},{t},1,合成答案,{'|'.join(gold)},,{answerable},demo"
    )

(OUT / "demo_eval_set.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

# 模拟两套检索：baseline 召回弱，hybrid 召回强
all_chunks = sorted({c for g in gold_map.values() for c in g} | {f"doc{rng.randint(1,20):02d}#p{rng.randint(1,60)}#c{rng.randint(1,5)}" for _ in range(400)})


def make_run(hit_prob: float, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for qid, gold in gold_map.items():
            retrieved: list[str] = []
            if gold:
                for g in gold:
                    if rng.random() < hit_prob:
                        retrieved.append(g)
                # 有时只召回部分 gold（多跳题的典型失败）
                if len(gold) > 1 and rng.random() < 0.3:
                    retrieved = retrieved[:1]
            noise = rng.sample(all_chunks, 14)
            merged = retrieved + [c for c in noise if c not in retrieved]
            f.write(json.dumps({"qid": qid, "retrieved": merged[:15]}, ensure_ascii=False) + "\n")


make_run(0.55, OUT / "demo_baseline.jsonl")
make_run(0.82, OUT / "demo_hybrid.jsonl")
print("已生成:")
for p in (OUT / "demo_eval_set.csv", OUT / "demo_baseline.jsonl", OUT / "demo_hybrid.jsonl"):
    print(" ", p)
