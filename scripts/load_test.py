#!/usr/bin/env python
"""压测：/ask 端到端吞吐与延迟，以及检索侧基准。

两种模式，测的是完全不同的东西，必须分开看：

  e2e        经 HTTP 打 /ask，含检索 + 真实 LLM 调用。
             延迟被外部 LLM API 支配（单次约 4 秒），QPS 反映的是
             「一个 LLM Key 能撑多少并发」，不是本服务的代码性能。

  retrieval  进程内直接调 RetrievalPipeline.search()，不调 LLM、零成本。
             这才是本服务自己的吞吐上限。

用法：
    # 端到端（需先启动 API）
    python scripts/load_test.py --mode e2e --n 50 --concurrency 1
    python scripts/load_test.py --mode e2e --n 40 --concurrency 4

    # 检索侧（不需要 API）
    python scripts/load_test.py --mode retrieval --n 200 --concurrency 1
    python scripts/load_test.py --mode retrieval --n 200 --concurrency 4

统计口径：
  - QPS = 成功请求数 / 墙钟时间（含排队等待，不是单次延迟的倒数）
  - 百分位用 numpy 线性插值，不用「取最大值」冒充 P99
  - 预热请求不计入统计
  - 样本数 < 100 时 P99 实际接近最大值，脚本会在输出里标注
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #

def pct(vals: list[float], q: float) -> float:
    """百分位。vals 为空时返回 nan，而不是假装是 0。"""
    if not vals:
        return float("nan")
    return float(np.percentile(vals, q))


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 1),
        "min": round(min(vals), 1),
        "p50": round(pct(vals, 50), 1),
        "p90": round(pct(vals, 90), 1),
        "p95": round(pct(vals, 95), 1),
        "p99": round(pct(vals, 99), 1),
        "max": round(max(vals), 1),
    }


def load_questions(path: Path, limit: int | None = None) -> list[str]:
    """从评测集取可回答题（单跳/多跳/表格）。

    排除 unanswerable 与 injection：前者可能在生成前就短路拒答，
    后者走的是安全分支，都不能代表正常问答的耗时。
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    qs = [
        r["question"].strip()
        for r in rows
        if r.get("answerable", "1").strip() in {"1", "true", "True"}
        and r.get("type", "") in {"single", "multi", "table"}
        and r.get("question", "").strip()
    ]
    if limit:
        qs = qs[:limit]
    return qs


# --------------------------------------------------------------------------- #
# 模式一：端到端 HTTP 压测
# --------------------------------------------------------------------------- #

def check_health(base: str, timeout: float) -> dict:
    import httpx

    with httpx.Client(base_url=base, timeout=timeout) as c:
        r = c.get("/health")
        r.raise_for_status()
        return r.json()


def run_e2e(base: str, questions: list[str], n: int, concurrency: int,
            warmup: int, timeout: float, top_k: int) -> dict:
    import httpx

    _local = threading.local()

    def client() -> "httpx.Client":
        # 每线程独立 client：共享 client 的连接池在并发下会互相排队，
        # 测出来的是连接池瓶颈而不是服务瓶颈。
        c = getattr(_local, "c", None)
        if c is None:
            c = httpx.Client(base_url=base, timeout=timeout,
                             limits=httpx.Limits(max_connections=8))
            _local.c = c
        return c

    def one(q: str) -> dict:
        t0 = time.perf_counter()
        try:
            r = client().post("/ask", json={"question": q, "top_k": top_k})
            wall = (time.perf_counter() - t0) * 1000
            body: dict = {}
            try:
                body = r.json()
            except Exception:  # noqa: BLE001
                pass
            return {
                "ok": r.status_code == 200,
                "status": r.status_code,
                "wall_ms": wall,
                "server_ms": float(body.get("latency_ms") or 0.0),
                "cost": float(body.get("cost_yuan") or 0.0),
                "refused": bool(body.get("refused")),
                "error": "" if r.status_code == 200 else str(body)[:200],
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False, "status": 0,
                "wall_ms": (time.perf_counter() - t0) * 1000,
                "server_ms": 0.0, "cost": 0.0, "refused": False,
                "error": f"{type(exc).__name__}: {exc}"[:200],
            }

    # 预热：模型与连接池冷启动
    for i in range(warmup):
        r = one(questions[i % len(questions)])
        print(f"  预热 {i + 1}/{warmup}: {r['wall_ms']:.0f}ms "
              f"{'ok' if r['ok'] else r['error'][:60]}")

    random.seed(42)
    batch = [random.choice(questions) for _ in range(n)]

    t_start = time.perf_counter()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one, q) for q in batch]
        done = 0
        for f in as_completed(futs):
            results.append(f.result())
            done += 1
            if done % max(1, n // 10) == 0:
                print(f"  进度 {done}/{n}")
    wall_total = time.perf_counter() - t_start

    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    status_counts: dict[str, int] = {}
    for r in bad:
        status_counts[str(r["status"])] = status_counts.get(str(r["status"]), 0) + 1

    return {
        "mode": "e2e",
        "base_url": base,
        "concurrency": concurrency,
        "n_requested": n,
        "n_ok": len(ok),
        "n_failed": len(bad),
        "status_counts": status_counts,
        "wall_seconds": round(wall_total, 2),
        "qps": round(len(ok) / wall_total, 3) if wall_total > 0 else 0.0,
        "latency_ms": summarize([r["wall_ms"] for r in ok]),
        "server_latency_ms": summarize([r["server_ms"] for r in ok if r["server_ms"] > 0]),
        "refused": sum(1 for r in ok if r["refused"]),
        "cost_total_yuan": round(sum(r["cost"] for r in results), 4),
        "cost_per_req_yuan": round(sum(r["cost"] for r in results) / max(1, len(ok)), 4),
        "errors_sample": [r["error"] for r in bad[:5]],
    }


# --------------------------------------------------------------------------- #
# 模式二：检索侧基准（进程内，零 LLM 成本）
# --------------------------------------------------------------------------- #

def run_retrieval(questions: list[str], n: int, concurrency: int,
                  warmup: int, top_k: int) -> dict:
    # 延迟导入：只用 retrieval 模式时才加载模型
    import os

    from retrieval.dense import DenseIndex, Encoder
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.rerank import Reranker
    from retrieval.sparse import BM25Index, Tokenizer

    device = os.getenv("LOADTEST_DEVICE", "cuda")
    t0 = time.perf_counter()
    data = ROOT / "data"
    enc = Encoder(str(ROOT / "models" / "bge-m3"), device=device)
    dense = DenseIndex(enc, collection="kb_v1", path=str(data / "qdrant"))
    sparse = BM25Index(Tokenizer())
    sparse.load(data / "bm25.pkl")
    reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"), device=device)
    pipe = RetrievalPipeline(
        dense=dense, sparse=sparse, reranker=reranker,
        config=RetrievalConfig(dense_top_k=30, sparse_top_k=30,
                               fusion_top_n=15, final_top_k=top_k),
    )
    load_s = time.perf_counter() - t0
    print(f"  模型加载 {load_s:.1f}s (device={device})")

    def one(q: str) -> dict:
        t = time.perf_counter()
        try:
            res = pipe.search(q)
            # search() 返回 RetrievalResult（不是 list），结果在 .final，
            # 分阶段耗时在 .timings_ms —— 顺手采下来，报告能拆各阶段占比。
            hits = res.final
            return {"ok": True, "ms": (time.perf_counter() - t) * 1000,
                    "hits": len(hits), "error": "",
                    "timings": dict(res.timings_ms or {})}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "ms": (time.perf_counter() - t) * 1000,
                    "hits": 0, "timings": {},
                    "error": f"{type(exc).__name__}: {exc}"[:200]}

    for i in range(warmup):
        r = one(questions[i % len(questions)])
        print(f"  预热 {i + 1}/{warmup}: {r['ms']:.0f}ms "
              f"{'ok' if r['ok'] else r['error'][:60]}")

    random.seed(42)
    batch = [random.choice(questions) for _ in range(n)]

    t_start = time.perf_counter()
    results: list[dict] = []
    # 检索是 GPU 推理，多线程不一定更快（GIL + GPU 串行化），
    # 线程数如实按参数跑，结果反映真实可扩展性。
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one, q) for q in batch]
        for f in as_completed(futs):
            results.append(f.result())
    wall_total = time.perf_counter() - t_start

    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    # 串行耗时：单次延迟之和，用于和墙钟对比看并行收益
    serial_ms = sum(r["ms"] for r in ok)

    # 分阶段平均耗时（dense / sparse / fuse / rerank …）
    stage_sum: dict[str, float] = {}
    stage_n: dict[str, int] = {}
    for r in ok:
        for k, v in (r.get("timings") or {}).items():
            stage_sum[k] = stage_sum.get(k, 0.0) + float(v)
            stage_n[k] = stage_n.get(k, 0) + 1
    stage_avg = {
        k: round(stage_sum[k] / stage_n[k], 1)
        for k in sorted(stage_sum, key=lambda x: -stage_sum[x])
    }

    return {
        "mode": "retrieval",
        "device": device,
        "concurrency": concurrency,
        "n_requested": n,
        "n_ok": len(ok),
        "n_failed": len(bad),
        "model_load_seconds": round(load_s, 1),
        "wall_seconds": round(wall_total, 2),
        "qps": round(len(ok) / wall_total, 3) if wall_total > 0 else 0.0,
        "serial_sum_seconds": round(serial_ms / 1000, 2),
        "parallel_speedup": round(serial_ms / 1000 / wall_total, 2) if wall_total > 0 else 0.0,
        "latency_ms": summarize([r["ms"] for r in ok]),
        "avg_hits": round(statistics.fmean([r["hits"] for r in ok]), 2) if ok else 0,
        "stage_avg_ms": stage_avg,
        "errors_sample": [r["error"] for r in bad[:5]],
    }


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #

def print_result(res: dict) -> None:
    print("\n" + "=" * 66)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("=" * 66)

    lat = res.get("latency_ms") or {}
    if lat:
        print(f"\n延迟(ms)  P50={lat['p50']}  P90={lat['p90']}  "
              f"P95={lat['p95']}  P99={lat['p99']}  max={lat['max']}")
        print(f"QPS={res['qps']}  成功={res['n_ok']}/{res['n_requested']}  "
              f"墙钟={res['wall_seconds']}s")
        if lat["n"] < 100:
            print(f"[注意] 样本数 {lat['n']} < 100，P99 实际接近最大值，"
                  f"不宜写进简历当稳定指标")


def main() -> int:
    ap = argparse.ArgumentParser(description="RAG 服务压测")
    ap.add_argument("--mode", choices=["e2e", "retrieval"], default="e2e")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=20, help="请求总数（不含预热）")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--questions", default=str(ROOT / "eval" / "eval_set_test.csv"))
    ap.add_argument("--out", default="", help="结果 JSON 输出路径")
    args = ap.parse_args()

    questions = load_questions(Path(args.questions))
    if not questions:
        print("[X] 评测集里没有可回答题，检查 --questions 路径", file=sys.stderr)
        return 1
    print(f"题库 {len(questions)} 条（single/multi/table）")

    if args.mode == "e2e":
        print(f"检查服务 {args.base_url} ...")
        try:
            h = check_health(args.base_url, args.timeout)
        except Exception as exc:  # noqa: BLE001
            print(f"[X] 服务不可达: {type(exc).__name__}: {exc}", file=sys.stderr)
            print("    先启动：python -m uvicorn app.api:app --port 8000", file=sys.stderr)
            return 2
        print(f"  ready={h.get('ready')}  load={h.get('load_seconds')}s")
        if not h.get("ready"):
            print(f"[X] 服务未就绪: {h.get('load_error')}", file=sys.stderr)
            return 3
        res = run_e2e(args.base_url, questions, args.n, args.concurrency,
                      args.warmup, args.timeout, args.top_k)
    else:
        print("加载检索管线 ...")
        res = run_retrieval(questions, args.n, args.concurrency,
                            args.warmup, args.top_k)

    print_result(res)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0 if res.get("n_failed", 0) == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main())