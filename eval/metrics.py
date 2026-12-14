"""RAG 评测指标：检索指标 + 配对显著性检验。

零依赖（仅标准库），可直接用于你的 RAG 项目评测管线，也可复用到 Agent 项目。

用法示例
--------
>>> recall_at_k(["a", "b", "c"], ["b", "z"], k=5)
0.5
>>> mrr(["x", "a", "b"], ["a"])
0.5
>>> from eval.metrics import compare_runs
>>> compare_runs("run_a.jsonl", "run_b.jsonl")

命令行
------
python -m eval.metrics --gold eval_set.csv --run baseline.jsonl --run rerank.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "recall_at_k",
    "mrr",
    "ndcg_at_k",
    "hit_rate_at_k",
    "aggregate_retrieval",
    "mcnemar",
    "bootstrap_ci",
    "wilson_ci",
    "load_eval_set",
    "evaluate_retrieval",
    "compare_runs",
]


# --------------------------------------------------------------------------- #
# 1. 检索指标
# --------------------------------------------------------------------------- #

def recall_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int = 5) -> float:
    """Recall@k = 命中的 gold 数 / gold 总数。

    多跳题有多个 gold，只命中一个时 Recall 只有 1/|gold|。
    gold 为空（不可回答题）时返回 1.0，表示"不存在该被召回的证据"。
    """
    gold_set = set(gold)
    if not gold_set:
        return 1.0
    hit = len(gold_set & set(retrieved[:k]))
    return hit / len(gold_set)


def mrr(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    """Mean Reciprocal Rank：首个相关结果排名的倒数；未命中记 0。"""
    gold_set = set(gold)
    for rank, cid in enumerate(retrieved, start=1):
        if cid in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int = 10) -> float:
    """nDCG@k（二值相关性）。多 gold 场景比 MRR 更公平。

    注意：IDCG 按 min(|gold|, k) 计算，避免 gold 多于 k 时永远达不到 1。
    """
    gold_set = set(gold)
    if not gold_set:
        return 1.0

    dcg = 0.0
    for i, cid in enumerate(retrieved[:k], start=1):
        if cid in gold_set:
            dcg += 1.0 / math.log2(i + 1)

    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def hit_rate_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int = 5) -> float:
    """Hit@k：top-k 里至少有一个相关即 1。比 Recall 宽松，适合看"能不能找到"。"""
    gold_set = set(gold)
    if not gold_set:
        return 1.0
    return 1.0 if gold_set & set(retrieved[:k]) else 0.0


# --------------------------------------------------------------------------- #
# 2. 统计工具
# --------------------------------------------------------------------------- #

def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """对均值做 bootstrap 置信区间。返回 (mean, low, high)。

    样本量 80 时，正确率的标准误约 5.6pt，95% CI 宽度可达 ±11pt。
    所以"涨了 3 个点"很可能只是噪声 —— 做配对检验，别只看均值。
    """
    if not values:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return (sum(values) / n, lo, hi)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 区间：小样本比例的正确置信区间（比正态近似稳）。"""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _binom_two_sided_p(k: int, n: int) -> float:
    """精确二项检验的双侧 p 值（H0: p=0.5）。"""
    if n == 0:
        return 1.0
    # 双侧：2 * P(X <= min(k, n-k))，截断到 1
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def mcnemar(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> dict[str, float]:
    """配对 McNemar 精确检验。

    比较两个配置在**同一批问题**上的对错。只看不一致对（一个对一个错），
    检验力远高于比较两个独立均值 —— 这是 80 条样本下唯一能得出可信结论的做法。

    返回 dict: b, c, n_pairs, p_value, significant(α=0.05)
        b = A 对 B 错的数量
        c = A 错 B 对的数量
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("配对检验要求两个列表等长且按同一顺序对齐")
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    p = _binom_two_sided_p(b, n)
    return {
        "b": float(b),
        "c": float(c),
        "n_pairs": float(len(correct_a)),
        "n_discordant": float(n),
        "p_value": round(p, 6),
        "significant": float(p < 0.05),
    }


# --------------------------------------------------------------------------- #
# 3. 聚合与评测
# --------------------------------------------------------------------------- #

@dataclass
class RetrievalReport:
    n: int = 0
    recall5: float = 0.0
    recall10: float = 0.0
    mrr10: float = 0.0
    ndcg10: float = 0.0
    hit5: float = 0.0
    recall5_ci: tuple[float, float, float] = (0.0, 0.0, 0.0)
    per_type: dict[str, dict[str, float]] = field(default_factory=dict)
    per_query: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "recall@5": round(self.recall5, 4),
            "recall@5_ci95": [round(self.recall5_ci[1], 4), round(self.recall5_ci[2], 4)],
            "recall@10": round(self.recall10, 4),
            "mrr@10": round(self.mrr10, 4),
            "ndcg@10": round(self.ndcg10, 4),
            "hit@5": round(self.hit5, 4),
            "per_type": self.per_type,
        }


def aggregate_retrieval(rows: Iterable[dict]) -> RetrievalReport:
    """rows 每项: {qid, type, retrieved/retrieved_ids: [...], gold/gold_chunk_ids: [...]}

    字段别名容错（踩过的坑）：
        run_eval.py 写的是 retrieved_ids / gold_chunk_ids，
        而这里最早只认 retrieved / gold。
        结果两边都读成空列表 → gold 为空时 recall_at_k 返回 1.0、
        mrr 返回 0.0，报告显示 "recall@5=100% 但 mrr=0"，看似完美实则全错。
        这是"空值恰好命中兜底逻辑"造成的静默错误，非常危险。
    """
    rep = RetrievalReport()
    r5, r10, m, nd, h5 = [], [], [], [], []
    by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n_no_gold_answerable = 0

    for row in rows:
        ret = row.get("retrieved") or row.get("retrieved_ids") or []
        gold = row.get("gold") or row.get("gold_chunk_ids") or []
        qtype = row.get("type", "unknown")

        # 可回答题却没有 gold，说明评测集或字段映射有问题，不能静默算 100%
        if not gold and row.get("answerable", True):
            n_no_gold_answerable += 1

        v5 = recall_at_k(ret, gold, 5)
        v10 = recall_at_k(ret, gold, 10)
        vm = mrr(ret, gold)
        vnd = ndcg_at_k(ret, gold, 10)
        vh = hit_rate_at_k(ret, gold, 5)

        r5.append(v5); r10.append(v10); m.append(vm); nd.append(vnd); h5.append(vh)
        rep.per_query[row.get("qid", f"#{len(r5)}")] = round(v5, 4)
        for name, val in (("recall@5", v5), ("mrr@10", vm), ("ndcg@10", vnd)):
            by_type[qtype][name].append(val)
        rep.n += 1

    if n_no_gold_answerable:
        import warnings
        warnings.warn(
            f"{n_no_gold_answerable} 条可回答题没有 gold，"
            f"这些行的 Recall 会被算成 1.0（虚高），请检查评测集字段",
            stacklevel=2,
        )
        rep.warnings = getattr(rep, "warnings", []) + [
            f"{n_no_gold_answerable} 条可回答题缺 gold_chunk_ids，指标虚高"
        ]

    if not rep.n:
        return rep

    rep.recall5 = sum(r5) / rep.n
    rep.recall10 = sum(r10) / rep.n
    rep.mrr10 = sum(m) / rep.n
    rep.ndcg10 = sum(nd) / rep.n
    rep.hit5 = sum(h5) / rep.n
    rep.recall5_ci = bootstrap_ci(r5)
    rep.per_type = {
        t: {k: round(sum(v) / len(v), 4) for k, v in d.items()}
        for t, d in sorted(by_type.items())
    }
    return rep


def evaluate_retrieval(
    eval_set_path: str,
    run_path: str,
) -> tuple[RetrievalReport, list[tuple[dict, list[str]]]]:
    """读评测集 + 某次运行的检索结果，返回报告与配对用的对错序列。

    eval_set.csv 字段: qid, question, type, difficulty, gold_answer,
                       gold_chunk_ids, gold_doc_pages, answerable, notes
        gold_chunk_ids 以 '|' 分隔

    run.jsonl 每行: {"qid": "q001", "retrieved": ["doc07#p12#c3", ...]}
    """
    gold_map = load_eval_set(eval_set_path)
    runs: dict[str, list[str]] = {}
    with open(run_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            runs[obj["qid"]] = obj.get("retrieved", [])

    rows, detail = [], []
    for qid, meta in gold_map.items():
        ret = runs.get(qid, [])
        rows.append({
            "qid": qid,
            "type": meta["type"],
            "retrieved": ret,
            "gold": meta["gold"],
        })
        detail.append((meta, ret))
    return aggregate_retrieval(rows), detail


def load_eval_set(path: str) -> dict[str, dict]:
    """加载评测集 CSV，返回 qid -> {type, gold, answerable, question}。"""
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qid = (row.get("qid") or "").strip()
            if not qid:
                continue
            raw_gold = (row.get("gold_chunk_ids") or "").strip()
            gold = [g.strip() for g in raw_gold.replace(",", "|").split("|") if g.strip()]
            out[qid] = {
                "question": (row.get("question") or "").strip(),
                "type": (row.get("type") or "unknown").strip(),
                "gold": gold,
                "answerable": (row.get("answerable") or "1").strip() not in {"0", "false", "False"},
                "difficulty": (row.get("difficulty") or "").strip(),
            }
    return out


def compare_runs(
    eval_set_path: str,
    run_a: str,
    run_b: str,
    label_a: str = "A",
    label_b: str = "B",
) -> dict:
    """比较两次运行，给出各自指标 + 配对 McNemar 检验。

    判定口径：某条问题"检索正确" = Recall@5 >= 1.0（gold 全部召回）。
    """
    rep_a, detail_a = evaluate_retrieval(eval_set_path, run_a)
    rep_b, detail_b = evaluate_retrieval(eval_set_path, run_b)

    correct_a = [recall_at_k(ret, meta["gold"], 5) >= 1.0 for meta, ret in detail_a]
    correct_b = [recall_at_k(ret, meta["gold"], 5) >= 1.0 for meta, ret in detail_b]

    test = mcnemar(correct_a, correct_b)
    delta = rep_b.recall5 - rep_a.recall5

    return {
        label_a: rep_a.as_dict(),
        label_b: rep_b.as_dict(),
        "delta_recall@5": round(delta, 4),
        "delta_significant": bool(test["significant"]),
        "mcnemar": test,
        "verdict": (
            f"Recall@5 {rep_a.recall5:.3f} → {rep_b.recall5:.3f} "
            f"(Δ={delta:+.3f}), McNemar p={test['p_value']:.4f} "
            f"→ {'显著' if test['significant'] else '不显著，不能声称提升'}"
        ),
    }


# --------------------------------------------------------------------------- #
# 4. CLI
# --------------------------------------------------------------------------- #

def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="RAG 检索评测")
    p.add_argument("--gold", required=True, help="评测集 CSV 路径")
    p.add_argument("--run", action="append", required=True,
                   help="运行结果 JSONL，可给多个以做配对比较")
    args = p.parse_args(argv)

    if len(args.run) == 1:
        rep, _ = evaluate_retrieval(args.gold, args.run[0])
        print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2))
        return 0

    base = args.run[0]
    for other in args.run[1:]:
        cmp = compare_runs(args.gold, base, other,
                           label_a="baseline", label_b=other)
        print(json.dumps(cmp, ensure_ascii=False, indent=2))
        print(cmp["verdict"])
        print("-" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
