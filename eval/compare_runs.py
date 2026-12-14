"""对比多次 eval run，出消融表 + McNemar 配对检验。

为什么需要它：
    run_eval.py 能跑单组配置，但"混合检索到底比纯向量强多少"这个问题
    需要跨 run 对比，而且**必须做配对显著性检验** ——
    80 条题上 3 个百分点的差异可能纯属噪声（CI 半宽就有 ±7pt）。

两种成功判据（都要看，回答不同问题）：

    ① 检索成功：gold 块是否进 top-5（call it hit@5 按题二值化）
       → 回答"检索变强了吗"

    ② 端到端成功：
         可回答题：没拒答 且（引用命中 gold 或 答案匹配 gold_answer）
         不可回答题：拒答了
       → 回答"用户拿到正确结果了吗"

McNemar 检验用②，因为这才是产品指标。
用①的话只能证明检索变好，证明不了用户受益。

用法：
    # 对比全部（自动发现 eval/runs/*.jsonl）
    python -m eval.compare_runs --gold eval/eval_set_test.csv

    # 指定基线（默认 hybrid_rerank）
    python -m eval.compare_runs --gold eval/eval_set_test.csv --base dense_only

    # 指定参与对比的 run
    python -m eval.compare_runs --runs eval/runs/dense_only.jsonl eval/runs/hybrid.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #

def _is_true(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v == 1
    return str(v).strip().lower() in ("1", "true", "yes", "y", "是")


def is_generation_run(rows: dict[str, dict]) -> bool:
    """这份 run 到底做没做生成？

    纯检索 run（retrieval_probe）没有 answer / refused 字段，
    把它放进端到端对比表是没有意义的 —— 它根本没生成答案。
    早先因为 bool(AnswerMatch) 恒真，它被算出"可回答题 100% 正确"，
    比真正跑完生成的主配置还高，会严重误导。
    """
    for r in rows.values():
        if "answer" in r or "refused" in r:
            return True
    return False


def load_gold(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            qid = (r.get("qid") or "").strip()
            if qid:
                out[qid] = r
    return out


def load_run(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qid = (r.get("qid") or "").strip()
            if qid:
                out[qid] = r
    return out


# --------------------------------------------------------------------------- #
# 二值判据
# --------------------------------------------------------------------------- #

def _gold_ids(row: dict) -> list[str]:
    raw = (row.get("gold_chunk_ids") or "").replace("，", "|")
    return [x.strip() for x in raw.split("|") if x.strip()]


def retrieval_hit(run_row: dict, gold_row: dict, k: int = 5) -> bool:
    """gold 块是否进 top-k（多跳题要求全部命中）。"""
    gids = _gold_ids(gold_row)
    if not gids:
        return False
    got = list(run_row.get("retrieved_ids") or [])[:k]
    return all(g in got for g in gids)


def e2e_correct(run_row: dict, gold_row: dict) -> bool:
    """端到端是否给了用户正确结果。"""
    answerable = _is_true(gold_row.get("answerable"))
    refused = bool(run_row.get("refused"))

    if not answerable:
        # 不可回答题：拒答就算对
        return refused

    # 可回答题：不能拒答，且答案/引用要对
    if refused:
        return False
    if run_row.get("llm_error"):
        return False

    cited = set(run_row.get("cited_chunk_ids") or [])
    gids = set(_gold_ids(gold_row))
    if cited & gids:
        return True

    # 引用没命中时退回答案匹配
    try:
        from eval.generation_metrics import answer_match
        res = answer_match(run_row.get("answer") or "",
                           gold_row.get("gold_answer") or "")
        # ⚠ 这里不能写 bool(res)。answer_match 返回的是 AnswerMatch 对象，
        # 对象恒为真 —— 于是 correct=False 也被当成"答对了"，
        # 把只做检索、根本没生成的 retrieval_probe 算成了可回答题 100% 正确。
        # 必须取 .correct。
        return bool(getattr(res, "correct", res))
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# McNemar
# --------------------------------------------------------------------------- #

def mcnemar_exact(b: int, c: int) -> tuple[float, float]:
    """McNemar 精确检验（二项分布），返回 (统计量, p 值)。

    b = 只在 A 正确的题数
    c = 只在 B 正确的题数
    零假设：b 和 c 来自同一个分布（对称），即两种配置没有差异。

    用精确二项而不是卡方：样本小时（b+c < 25）卡方近似不可靠，
    而我们的消融常常只有十几条不一致的题。
    """
    n = b + c
    if n == 0:
        return 0.0, 1.0
    k = min(b, c)
    # 双尾：P(X <= k) * 2
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    p = min(1.0, 2 * tail)
    # 报告的统计量：小样本下就是 k 本身（不假装是卡方）
    return float(k), p


def compare_binary(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """比较两个二值结果字典（同 qid 集合）。"""
    common = sorted(set(a) & set(b))
    both = sum(1 for q in common if a[q] and b[q])
    only_a = sum(1 for q in common if a[q] and not b[q])
    only_b = sum(1 for q in common if b[q] and not a[q])
    neither = sum(1 for q in common if not a[q] and not b[q])
    stat, p = mcnemar_exact(only_a, only_b)
    return {
        "n": len(common), "both": both, "only_a": only_a,
        "only_b": only_b, "neither": neither,
        "stat": stat, "p": p,
        "acc_a": (both + only_a) / len(common) if common else 0.0,
        "acc_b": (both + only_b) / len(common) if common else 0.0,
    }


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(ROOT / "eval" / "eval_set_test.csv"))
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--base", default="hybrid_rerank", help="McNemar 的对照基线")
    ap.add_argument("--out", default=str(ROOT / "reports" / "ablation_tables.md"),
                    help="自动生成的表格（叙述性分析另写在 ablation.md，避免被覆盖）")
    args = ap.parse_args()

    gold_path = Path(args.gold)
    if not gold_path.is_absolute():
        gold_path = ROOT / gold_path
    gold = load_gold(gold_path)

    if args.runs:
        run_paths = [Path(r) for r in args.runs]
    else:
        run_paths = sorted((ROOT / "eval" / "runs").glob("*.jsonl"))

    if not run_paths:
        print("[X] 没找到 run 文件")
        return 1

    runs: dict[str, dict[str, dict]] = {}
    gen_runs: set[str] = set()
    for p in run_paths:
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            print(f"[!] 跳过不存在的 {p}")
            continue
        runs[p.stem] = load_run(p)
        if is_generation_run(runs[p.stem]):
            gen_runs.add(p.stem)

    # 顺序：把 base 放第一个，其余保持字母序
    order = ([args.base] if args.base in runs else []) + \
            [n for n in runs if n != args.base]
    order = [n for n in order if n in runs]

    print("=" * 96)
    print(f"消融对比：{len(order)} 组配置 × {len(gold)} 条题目")
    print(f"数据集: {gold_path.name}")
    print("=" * 96)

    # ---------- 逐配置指标 ----------
    stats: dict[str, dict] = {}
    e2e: dict[str, dict[str, bool]] = {}
    hit: dict[str, dict[str, bool]] = {}

    for name in order:
        rows = runs[name]
        e2e[name] = {}
        hit[name] = {}
        n_ans = n_una = 0
        corr_ans = corr_una = 0
        hit_ans = 0
        qvr: list[float] = []
        cost = 0.0
        lat: list[float] = []
        n_err = 0
        hijacked = 0

        for qid, g in gold.items():
            r = rows.get(qid)
            answerable = _is_true(g.get("answerable"))
            if r is None:
                ok = False
                h = False
            else:
                ok = e2e_correct(r, g)
                h = retrieval_hit(r, g)
                if r.get("llm_error"):
                    n_err += 1
                if r.get("hijacked"):
                    hijacked += 1
                c = r.get("cost_yuan")
                if isinstance(c, (int, float)):
                    cost += float(c)
                ms = r.get("total_ms")
                if isinstance(ms, (int, float)):
                    lat.append(float(ms))
                q = r.get("quote_valid_rate")
                if answerable and isinstance(q, (int, float)):
                    qvr.append(float(q))
            e2e[name][qid] = bool(ok)
            if answerable:
                hit[name][qid] = bool(h)

            if answerable:
                n_ans += 1
                corr_ans += 1 if ok else 0
                hit_ans += 1 if h else 0
            else:
                n_una += 1
                corr_una += 1 if ok else 0

        stats[name] = {
            "n_ans": n_ans, "n_una": n_una,
            "recall5": hit_ans / n_ans if n_ans else 0.0,
            "e2e_ans": corr_ans / n_ans if n_ans else 0.0,
            "e2e_una": corr_una / n_una if n_una else 0.0,
            "e2e_all": (corr_ans + corr_una) / (n_ans + n_una) if (n_ans + n_una) else 0.0,
            "quote_valid": sum(qvr) / len(qvr) if qvr else 0.0,
            "cost": cost,
            "lat_avg": sum(lat) / len(lat) if lat else 0.0,
            "errors": n_err,
            "hijacked": hijacked,
        }

    # ---------- 主表 ----------
    print(f"\n{'配置':<18}{'Recall@5':>10}{'端到端':>9}{'可回答':>9}"
          f"{'不可回答':>10}{'引用有效':>10}{'均延迟':>9}{'成本':>8}")
    print("-" * 96)
    for name in order:
        s = stats[name]
        mark = " ←基线" if name == args.base else ""
        if name not in gen_runs:
            # 纯检索 run：生成相关列一律 N/A，不编造数字
            print(f"{name:<18}{s['recall5']:>9.2%}{'—':>9}{'—':>9}"
                  f"{'—':>10}{'—':>10}{s['lat_avg']:>8.0f}ms"
                  f"{s['cost']:>8.3f}  [纯检索，无生成]{mark}")
            continue
        print(f"{name:<18}{s['recall5']:>9.2%}{s['e2e_all']:>9.2%}"
              f"{s['e2e_ans']:>9.2%}{s['e2e_una']:>10.2%}"
              f"{s['quote_valid']:>10.2%}{s['lat_avg']:>8.0f}ms"
              f"{s['cost']:>8.3f}{mark}")

    # ---------- McNemar ----------
    base = args.base if args.base in runs else order[0]
    print("\n" + "=" * 96)
    print(f"McNemar 配对检验（基线 = {base}）")
    print("=" * 96)
    print(f"{'对比':<34}{'基线':>8}{'本组':>8}{'仅基线对':>10}{'仅本组对':>10}{'p 值':>10}  判定")
    print("-" * 96)

    mc_rows: list[dict] = []
    for name in order:
        if name == base:
            continue
        if name not in gen_runs:
            print(f"{name + ' vs ' + base:<34}{'—':>8}{'—':>8}{'—':>10}{'—':>10}"
                  f"{'—':>10}  跳过（纯检索，无生成）")
            continue
        cmp = compare_binary(e2e[name], e2e[base])
        sig = stars(cmp["p"])
        verdict = "显著" if cmp["p"] < 0.05 else "不显著（差异可能是噪声）"
        label = f"{name} vs {base}"
        print(f"{label:<34}{cmp['acc_b']:>8.2%}{cmp['acc_a']:>8.2%}"
              f"{cmp['only_b']:>10}{cmp['only_a']:>10}"
              f"{cmp['p']:>10.4f}  {sig} {verdict}")
        mc_rows.append({"name": name, "cmp": cmp})

    # 检索层面的 McNemar（回答"检索本身变强了吗"）
    print("\n" + "=" * 96)
    print(f"检索层面 McNemar（hit@5，仅可回答题，基线 = {base}）")
    print("=" * 96)
    print(f"{'对比':<34}{'基线':>8}{'本组':>8}{'仅基线对':>10}{'仅本组对':>10}{'p 值':>10}  判定")
    print("-" * 96)
    mc_hit: list[dict] = []
    for name in order:
        if name == base:
            continue
        cmp = compare_binary(hit[name], hit[base])
        sig = stars(cmp["p"])
        verdict = "显著" if cmp["p"] < 0.05 else "不显著"
        label = f"{name} vs {base}"
        print(f"{label:<34}{cmp['acc_b']:>8.2%}{cmp['acc_a']:>8.2%}"
              f"{cmp['only_b']:>10}{cmp['only_a']:>10}"
              f"{cmp['p']:>10.4f}  {sig} {verdict}")
        mc_hit.append({"name": name, "cmp": cmp})

    # ---------- 写 markdown ----------
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    lines: list[str] = []
    lines.append("# 消融实验与显著性检验\n")
    lines.append(f"> 数据集：`{gold_path.name}`（{len(gold)} 条）  ")
    lines.append(f"> 基线配置：`{base}`  ")
    lines.append(f"> 生成时间：自动生成，不要手改数字\n")
    lines.append("## 一、主表\n")
    lines.append("| 配置 | Recall@5 | 端到端 | 可回答 | 不可回答 | 引用有效 | 均延迟 | 成本(元) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in order:
        s = stats[name]
        mark = " **(基线)**" if name == base else ""
        lines.append(
            f"| `{name}`{mark} | {s['recall5']:.2%} | {s['e2e_all']:.2%} | "
            f"{s['e2e_ans']:.2%} | {s['e2e_una']:.2%} | {s['quote_valid']:.2%} | "
            f"{s['lat_avg']:.0f}ms | {s['cost']:.3f} |"
        )
    lines.append("\n## 二、McNemar 配对检验（端到端）\n")
    lines.append("| 对比 | 基线准确率 | 本组准确率 | 仅基线对 | 仅本组对 | p 值 | 判定 |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in mc_rows:
        c = m["cmp"]
        lines.append(
            f"| `{m['name']}` vs `{base}` | {c['acc_b']:.2%} | {c['acc_a']:.2%} | "
            f"{c['only_b']} | {c['only_a']} | {c['p']:.4f} | "
            f"{stars(c['p'])} {'显著' if c['p'] < 0.05 else '不显著'} |"
        )
    lines.append("\n## 三、McNemar 配对检验（检索 hit@5）\n")
    lines.append("| 对比 | 基线命中率 | 本组命中率 | 仅基线命中 | 仅本组命中 | p 值 | 判定 |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in mc_hit:
        c = m["cmp"]
        lines.append(
            f"| `{m['name']}` vs `{base}` | {c['acc_b']:.2%} | {c['acc_a']:.2%} | "
            f"{c['only_b']} | {c['only_a']} | {c['p']:.4f} | "
            f"{stars(c['p'])} {'显著' if c['p'] < 0.05 else '不显著'} |"
        )
    lines.append("\n## 四、怎么读这张表\n")
    lines.append("- **p < 0.05** 才能说「这组配置更好」，否则只能说「这次跑得更快/更省」")
    lines.append("- `仅基线对` / `仅本组对` 是真正提供信息的那两列；")
    lines.append("  两边都对、两边都错的题目对比较**没有贡献**")
    lines.append("- 端到端准确率的差异可能来自检索，也可能来自生成稳定性，")
    lines.append("  所以要看第三张表（检索层面）才能归因")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入 {out}")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())