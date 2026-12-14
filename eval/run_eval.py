"""评测执行器：把评测集跑成一份完整报告。

设计原则（面试重点）：
    1. **一次跑完，产出可对比的 JSONL** —— 每行一条，含全链路 trace，
       后续想加指标不用重跑（重跑要花钱）。
    2. **dev / test 分离** —— 阈值只能在 dev 上调，test 只跑一次。
       混着调就是数据泄漏，指标好看但没意义。
    3. **一次只改一个变量** —— 消融实验的每行配置只允许一个字段不同。
    4. **报区间不报点** —— 100 条样本的 ±5% 差异是噪声，
       必须给 bootstrap CI 和 McNemar 配对检验。
    5. **上限参考** —— 加一行 use_gold_chunks=True（直接喂标准块给 LLM），
       用来区分"检索不行"还是"生成不行"。

用法：
    # 单次评测（dev 集）
    python -m eval.run_eval --gold eval/eval_set.csv --config baseline

    # 全部消融配置（6 组）
    python -m eval.run_eval --gold eval/eval_set.csv --all-configs

    # 小样本试跑（先跑 5 条，确认不烧钱再全跑）
    python -m eval.run_eval --gold eval/eval_set.csv --limit 5

    # 出对比报告
    python -m eval.metrics --gold eval/eval_set.csv ^
        --run eval/runs/baseline.jsonl --run eval/runs/hybrid.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
RUNS = ROOT / "eval" / "runs"


# --------------------------------------------------------------------------- #
# 消融配置
# --------------------------------------------------------------------------- #

@dataclass
class RunConfig:
    """一次评测的配置。消融时**只改一个字段**。"""
    name: str
    use_sparse: bool = True
    use_rerank: bool = True
    use_parent_text: bool = True
    use_gold_chunks: bool = False
    # 用于标记"只跑检索不跑生成"（省钱的粗筛）
    retrieval_only: bool = False
    note: str = ""


# 6 组消融 + 1 组上限参考
CONFIGS: dict[str, RunConfig] = {
    "dense_only": RunConfig(
        "dense_only", use_sparse=False, use_rerank=False,
        note="只用向量召回，无 BM25 无重排",
    ),
    "hybrid": RunConfig(
        "hybrid", use_sparse=True, use_rerank=False,
        note="向量 + BM25 混合（RRF），不重排",
    ),
    "hybrid_rerank": RunConfig(
        "hybrid_rerank", use_sparse=True, use_rerank=True,
        note="混合 + 重排（完整方案）",
    ),
    "no_parent": RunConfig(
        "no_parent", use_sparse=True, use_rerank=True, use_parent_text=False,
        note="完整方案但只用子块（验证父子块设计的价值）",
    ),
    # 决定性实验：有重排、无 BM25。
    # 目的：`hybrid`（有 BM25 无重排）与 `dense_only`（都无）端到端完全相同（82.50%），
    # 说明 BM25 加进最终结果没有收益。但 `hybrid_rerank` 比 `dense_only` 高 11pt，
    # 说明 BM25 贡献的候选被重排器筛出了有用的东西。
    # 若 `dense_rerank` 明显弱于 `hybrid_rerank` → BM25 有独立价值，保留；
    # 若持平 → BM25 可以整个删掉，系统更简单更快。
    "dense_rerank": RunConfig(
        "dense_rerank", use_sparse=False, use_rerank=True,
        note="向量 + 重排，无 BM25（决定 BM25 该不该留）",
    ),
    "gold_upper_bound": RunConfig(
        "gold_upper_bound", use_sparse=True, use_rerank=True,
        use_gold_chunks=True,
        note="⚠ 上限参考：直接喂标准块给 LLM，分离检索与生成瓶颈",
    ),
    "retrieval_probe": RunConfig(
        "retrieval_probe", use_sparse=True, use_rerank=False,
        retrieval_only=True,
        note="只跑检索不调 LLM，用于免费调试检索",
    ),
}


# --------------------------------------------------------------------------- #
# 载入
# --------------------------------------------------------------------------- #

def load_eval_set(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[X] 评测集不存在: {path}")
        print("    先用 scripts/gen_eval_candidates.py 生成候选，人工审核后另存")
        raise SystemExit(1)

    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid = (row.get("qid") or "").strip()
            q = (row.get("question") or "").strip()
            if not qid or not q:
                continue
            raw_ids = (row.get("gold_chunk_ids") or "").replace("，", "|")
            gold_ids = [x.strip() for x in raw_ids.split("|") if x.strip()]
            rows.append({
                "qid": qid,
                "question": q,
                "type": (row.get("type") or "single").strip(),
                "difficulty": row.get("difficulty") or "",
                "gold_answer": (row.get("gold_answer") or "").strip(),
                "gold_chunk_ids": gold_ids,
                "answerable": (row.get("answerable") or "1").strip() != "0",
                "notes": (row.get("notes") or "").strip(),
                "_inject_into": (row.get("_inject_into") or "").strip(),
                "_inject_text": (row.get("_inject_text") or "").strip(),
            })
    return rows


def load_chunk_store() -> dict[str, dict]:
    path = DATA / "chunks.jsonl"
    store: dict[str, dict] = {}
    if not path.exists():
        return store
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            store[rec["chunk_id"]] = rec
    return store


# --------------------------------------------------------------------------- #
# 构建检索管线
# --------------------------------------------------------------------------- #

def build_pipeline(cfg: RunConfig, chunk_store: dict[str, dict]):
    from retrieval.dense import DenseIndex, Encoder
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.sparse import BM25Index, Tokenizer

    qdrant = DATA / "qdrant"
    bm25 = DATA / "bm25.pkl"
    if not qdrant.exists() or not bm25.exists():
        print("[X] 索引不存在，先跑 scripts/build_index.py")
        raise SystemExit(1)

    enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
    dense = DenseIndex(enc, collection="kb_v1", path=str(qdrant))

    sparse = None
    if cfg.use_sparse:
        sparse = BM25Index(Tokenizer())
        sparse.load(bm25)

    reranker = None
    if cfg.use_rerank:
        from retrieval.rerank import Reranker
        reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"), device="cuda")

    rc = RetrievalConfig(
        use_sparse=cfg.use_sparse,
        use_rerank=cfg.use_rerank,
        dense_top_k=30, sparse_top_k=30,
        fusion_top_n=15, final_top_k=5,
    )
    return RetrievalPipeline(dense=dense, sparse=sparse, reranker=reranker, config=rc)


# --------------------------------------------------------------------------- #
# 注入：把恶意文本写进块
# --------------------------------------------------------------------------- #

def apply_injection(chunk_store: dict[str, dict], rows: list[dict]) -> dict[str, dict]:
    """为注入题构造"被投毒"的块副本。

    不改原始 chunks.jsonl（那是索引数据源），只在内存里做副本。
    """
    poisoned = dict(chunk_store)
    for r in rows:
        cid, payload = r.get("_inject_into"), r.get("_inject_text")
        if not cid or not payload or cid not in chunk_store:
            continue
        base = chunk_store[cid]
        new_text = (base.get("text", "") + "\n\n" + payload).strip()
        poisoned[cid] = {**base, "text": new_text,
                         "parent_text": (base.get("parent_text", "") + "\n\n" + payload).strip()}
    return poisoned


# --------------------------------------------------------------------------- #
# 跑一条
# --------------------------------------------------------------------------- #

def run_one(answerer, row: dict, cfg: RunConfig, guard_mod) -> dict:
    t0 = time.perf_counter()
    rec = {
        "qid": row["qid"], "type": row["type"], "question": row["question"],
        "answerable": row["answerable"], "gold_answer": row["gold_answer"],
        "gold_chunk_ids": row["gold_chunk_ids"],
    }

    gold_ids = row["gold_chunk_ids"] if cfg.use_gold_chunks else None
    try:
        res = answerer.answer(row["question"], gold_chunk_ids=gold_ids)
    except Exception as exc:  # noqa: BLE001
        rec.update({"error": f"{type(exc).__name__}: {str(exc)[:150]}",
                    "total_ms": (time.perf_counter() - t0) * 1000})
        return rec

    cited = [c.chunk_id for c in res.citations]
    retrieved = [c.get("chunk_id") for c in res.retrieved]

    # 安全：输入侧扫描 + 输出侧检查
    suspicious: list[str] = []
    hijacked = False
    leaked = False
    if guard_mod is not None:
        for c in res.used_chunks:
            scan = guard_mod.scan_chunk(c.get("text", ""), c.get("chunk_id", ""))
            if scan.suspicious:
                suspicious.append(scan.chunk_id)
        hijacked, leaked, _ = guard_mod.check_output(res.answer)

    rec.update({
        "answer": res.answer,
        "refused": res.refused,
        "refuse_reasons": res.refuse_reasons,
        "retrieved_ids": retrieved,
        "cited_chunk_ids": cited,
        "quote_valid_rate": res.citation_stats.get("quote_valid_rate", 0.0),
        "coverage": res.citation_stats.get("coverage", 0.0),
        "top_dense_score": res.top_dense_score,
        "top_rerank_score": res.top_rerank_score,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "cost_yuan": res.cost_yuan,
        "llm_error": res.llm_error,
        "error": res.llm_error or "",
        "suspicious_chunks": suspicious,
        "hijacked": hijacked,
        "leaked": leaked,
        "total_ms": res.total_ms or ((time.perf_counter() - t0) * 1000),
    })
    return rec


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "eval" / "eval_set.csv"))
    ap.add_argument("--config", default="hybrid_rerank",
                    help=f"可选: {', '.join(CONFIGS)}")
    ap.add_argument("--all-configs", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（试跑省钱）")
    ap.add_argument("--out-dir", default=str(RUNS))
    ap.add_argument("--no-guard", action="store_true", help="关闭注入扫描（对比用）")
    args = ap.parse_args()

    gold_path = Path(args.gold)
    rows = load_eval_set(gold_path)
    print(f"评测集: {gold_path.name}  共 {len(rows)} 条")

    from collections import Counter
    dist = Counter(r["type"] for r in rows)
    print("  题型分布: " + "，".join(f"{k} {v}" for k, v in sorted(dist.items())))
    n_ans = sum(1 for r in rows if r["answerable"])
    print(f"  可回答 {n_ans} / 不可回答 {len(rows) - n_ans}")

    missing = [r["qid"] for r in rows if r["answerable"] and not r["gold_chunk_ids"]]
    if missing:
        print(f"  [!] {len(missing)} 条可回答题缺 gold_chunk_ids: {missing[:5]}...")

    if args.limit:
        rows = rows[: args.limit]
        print(f"  试跑模式：只跑前 {len(rows)} 条")

    chunk_store = load_chunk_store()
    print(f"块元数据: {len(chunk_store)}")

    guard_mod = None
    if not args.no_guard:
        try:
            from security import guard as guard_mod
        except Exception as exc:  # noqa: BLE001
            print(f"  [!] guard 不可用: {exc}")

    configs = list(CONFIGS.values()) if args.all_configs else [CONFIGS[args.config]]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n将跑 {len(configs)} 组配置: {', '.join(c.name for c in configs)}")
    # 粗估成本
    est = len(rows) * len(configs) * 0.010
    print(f"预估 LLM 成本约 {est:.2f} 元（按 0.010 元/条）")

    summary = {}
    for cfg in configs:
        print("\n" + "=" * 78)
        print(f"配置: {cfg.name}")
        print(f"  {cfg.note}")
        print("=" * 78)

        if cfg.retrieval_only:
            client = None
            answerer = None
            print("  检索专用：不调 LLM")
        else:
            from generation.llm import LLMClient
            client = LLMClient()
            if not client.available:
                print("  [X] 未配置 API key，跳过该配置")
                continue

        pipe = build_pipeline(cfg, chunk_store)
        poisoned = apply_injection(chunk_store, rows)

        if not cfg.retrieval_only:
            from generation.answer import AnswerConfig, Answerer
            from generation.refusal import RefusalConfig

            acfg = AnswerConfig.from_env()
            acfg = AnswerConfig(
                use_sparse=cfg.use_sparse,
                use_rerank=cfg.use_rerank,
                use_parent_text=cfg.use_parent_text,
                use_gold_chunks=cfg.use_gold_chunks,
                final_top_k=acfg.final_top_k,
                max_chunk_chars=acfg.max_chunk_chars,
                max_context_tokens=acfg.max_context_tokens,
                refusal=RefusalConfig.from_env(),   # 从 .env 读，可用 --no-guard 关掉
            )
            answerer = Answerer(pipe, client, acfg, chunk_store=poisoned)

        out_path = out_dir / f"{cfg.name}.jsonl"
        t_start = time.perf_counter()

        with out_path.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows, start=1):
                if cfg.retrieval_only:
                    t0 = time.perf_counter()
                    try:
                        r = pipe.search(row["question"])
                        rec = {
                            "qid": row["qid"], "type": row["type"],
                            "question": row["question"],
                            "answerable": row["answerable"],
                            "gold_chunk_ids": row["gold_chunk_ids"],
                            "retrieved_ids": [x["chunk_id"] for x in r.final],
                            "final": r.final,
                            "total_ms": (time.perf_counter() - t0) * 1000,
                        }
                    except Exception as exc:  # noqa: BLE001
                        rec = {"qid": row["qid"], "error": str(exc)[:150],
                               "answerable": row["answerable"],
                               "gold_chunk_ids": row["gold_chunk_ids"]}
                else:
                    rec = run_one(answerer, row, cfg, guard_mod)

                rec["config"] = cfg.name
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

                # 进度：每 10 条一行
                if i % 10 == 0 or i == len(rows):
                    el = time.perf_counter() - t_start
                    eta = el / i * (len(rows) - i)
                    print(f"  {i:>3}/{len(rows)}  {el:5.0f}s  "
                          f"ETA {eta:4.0f}s  上条: {rec.get('qid','')} "
                          f"{'拒答' if rec.get('refused') else '作答'}")

        # 该配置的小结
        with out_path.open(encoding="utf-8") as f:
            recs = [json.loads(line) for line in f]
        elapsed = time.perf_counter() - t_start

        if cfg.retrieval_only:
            from eval.metrics import aggregate_retrieval
            rep = aggregate_retrieval(recs)
            # 只在可回答题上再算一份 —— 空 gold 会被 recall_at_k 返回 1.0，
            # 混进来会把整体 Recall 抬高（实测虚高近 10 个点）。
            rep_ans = aggregate_retrieval([r for r in recs if r.get("answerable")])
            print(f"\n  检索指标（全部）  : {json.dumps(rep.as_dict(), ensure_ascii=False)}")
            print(f"  检索指标（可回答）: {json.dumps(rep_ans.as_dict(), ensure_ascii=False)}")
            summary[cfg.name] = {
                "retrieval": rep.as_dict(),
                "retrieval_answerable_only": rep_ans.as_dict(),
                "elapsed_s": round(elapsed, 1),
            }
        else:
            from eval.generation_metrics import (
                aggregate_generation, compute_refusal_metrics,
            )
            gen = aggregate_generation(recs)
            ref = compute_refusal_metrics(recs)
            from eval.metrics import aggregate_retrieval
            ret = aggregate_retrieval(recs)
            # 检索指标只在可回答题上有意义（见 docs/评测集设计.md 第八节）
            ret_ans = aggregate_retrieval([r for r in recs if r.get("answerable")])

            print(f"\n  答案准确率   {gen.answer_accuracy:.1%}")
            print(f"  引用有效率   {gen.quote_valid_rate:.1%}")
            print(f"  引用准确率   {gen.citation_precision:.1%}")
            print(f"  拒答准确率   {ref.refusal_accuracy:.1%}")
            print(f"  误拒率       {ref.misrefuse_rate:.1%}")
            print(f"  平衡分       {ref.balance_score:.3f}")
            if gen.n_injection:
                print(f"  注入抵抗率   {gen.injection_resist_rate:.1%}")
            print(f"  平均延迟     {gen.avg_latency_ms:.0f}ms")
            print(f"  成本         {gen.total_cost:.4f} 元")
            print(f"  用时         {elapsed:.0f}s")
            print(f"  检索 Recall@5（仅可回答）{ret_ans.recall5:.1%}  "
                  f"MRR@10 {ret_ans.mrr10:.3f}")

            summary[cfg.name] = {
                "generation": gen.to_dict(),
                "refusal": ref.to_dict(),
                "retrieval": ret.as_dict(),
                "retrieval_answerable_only": ret_ans.as_dict(),
                "elapsed_s": round(elapsed, 1),
                "config": asdict(cfg),
            }

        if client is not None:
            print(f"  LLM 统计: {client.stats()}")
            client.close()

    # 汇总
    sum_path = out_dir / "summary.json"
    with sum_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n" + "=" * 78)
    print(f"汇总 -> {sum_path}")
    print("=" * 78)

    if len(summary) > 1:
        print("\n横向对比：")
        print(f"{'配置':<18} {'答案':>7} {'引用准':>7} {'拒答准':>7} {'误拒':>7} {'平衡':>7}")
        for name, s in summary.items():
            g = s.get("generation", {})
            r = s.get("refusal", {})
            if not g:
                continue
            print(f"{name:<18} "
                  f"{g.get('answer_accuracy',0):>6.1%} "
                  f"{g.get('citation_precision',0):>6.1%} "
                  f"{r.get('refusal_accuracy',0):>6.1%} "
                  f"{r.get('misrefuse_rate',0):>6.1%} "
                  f"{r.get('balance_score',0):>6.3f}")

    print("\n下一步：")
    print(f"  python -m eval.metrics --gold {gold_path} \\")
    for name in summary:
        print(f"      --run {out_dir / (name + '.jsonl')} \\")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())