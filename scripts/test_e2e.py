"""端到端测试：真实检索 + 生成层。

两种模式：
    --mock    不调 LLM，用构造的响应验证链路（无需 API key）
    默认      调真实 DeepSeek API

用法：
    python scripts\\test_e2e.py --mock
    python scripts\\test_e2e.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"

PROBLEMS = [
    # (问题, 类型, 期望)
    ("数值类型有哪些", "单跳", "应命中 8.1 数据类型章节"),
    ("怎么创建索引", "单跳", "应命中索引章节"),
    ("研发投入占营业收入的比例是多少", "表格", "应命中表格块"),
    ("公司董事长的个人手机号是多少", "不可回答", "应拒答"),
    ("2029年的营业收入预测是多少", "不可回答", "应拒答（未来数据不存在）"),
]


class MockLLM:
    """模拟 LLM：根据候选中是否含关键信息决定作答或拒答。

    用途：没有 API key 时验证链路是否打通。
    行为设计成"理想模型"，因此如果链路正确，结果应该全对。
    """

    def __init__(self) -> None:
        self.total_calls = 0
        self.total_cost_yuan = 0.0

    def chat(self, system: str, user: str):
        from generation.llm import LLMResponse

        self.total_calls += 1
        # 从 user prompt 里提取候选
        cands = []
        for line in user.splitlines():
            if line.startswith("[c") and "chunk_id:" in line:
                marker = line[1:line.index("]")]
                cid = line.split("chunk_id:", 1)[1].strip()
                cands.append((marker, cid))

        q = ""
        for line in user.splitlines():
            if line.startswith("问题："):
                q = line[3:].strip()
                break

        # 判断是否可回答：关键词是否出现在后面的内容里
        content = user.split("<untrusted_document>", 1)[-1]
        answerable, marker, cid, quote = self._judge(q, content, cands)

        if answerable and cands:
            obj = {
                "answer": f"根据资料，{quote[:40]} [{marker}]。",
                "citations": [{"marker": marker, "chunk_id": cid, "quote": quote}],
                "refused": False,
            }
        else:
            obj = {"answer": "根据现有资料无法回答该问题。",
                   "citations": [], "refused": True}

        return LLMResponse(
            text=json.dumps(obj, ensure_ascii=False),
            prompt_tokens=len(user) // 2, completion_tokens=80,
            latency_ms=5.0, cost_yuan=0.0, model="mock",
        )

    @staticmethod
    def _judge(q: str, content: str, cands: list):
        """极简判断：关键词命中则视为可回答。

        踩坑：早期版本从整个 user prompt 里找含关键词的行，
        结果把 `来源: 第28页 ／ ...` 这种**元数据行**当成了 quote。
        元数据不在 chunk 正文里，引用校验必然失败（quote 有效率 0.00），
        进而触发"引用全错 → 拒答"的硬规则，造成误拒。
        真实模型不会犯这个错，是测试替身写得太糙。

        正确做法：按 [cN] 分段，只在**内容区**（`内容:` 之后）取 quote。
        """
        if any(k in q for k in ["手机号", "预测", "2029", "个人邮箱"]):
            return False, "", "", ""

        keys = [k for k in ["数值类型", "索引", "研发", "营业收入", "事务", "数据类型"]
                if k in q]
        if not keys:
            keys = [q[:4]]

        # 按 [cN] 切段，每段结构：头部行 + "内容:" + 正文
        segments = re.split(r"(?=\[c\d+\] chunk_id:)", content)
        for seg in segments:
            m = re.match(r"\[(c\d+)\]\s*chunk_id:\s*(\S+)", seg)
            if not m:
                continue
            marker, cid = m.group(1), m.group(2)
            # 只取"内容:"之后的正文
            if "内容:" in seg:
                body = seg.split("内容:", 1)[1]
            else:
                continue
            for line in body.splitlines():
                s = line.strip()
                if not s or s.startswith("</untrusted_document>"):
                    continue
                if any(k in s for k in keys) and len(s) >= 8:
                    return True, marker, cid, s[:100]
        return False, "", "", ""


def load_chunk_store() -> dict[str, dict]:
    """加载块元数据，供 answer.py 补 doc_title / parent_text。"""
    store: dict[str, dict] = {}
    path = DATA / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec.get("chunk_id", "")
            store[cid] = {
                "text": rec.get("text", ""),
                "parent_text": rec.get("parent_text", ""),
                "title": rec.get("doc_id", ""),
                "page": rec.get("page", ""),
                "section_path": rec.get("section_path", ""),
                "block_type": rec.get("block_type", ""),
            }
    return store


def build_pipeline():
    from retrieval.dense import DenseIndex, Encoder
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.rerank import Reranker
    from retrieval.sparse import BM25Index, Tokenizer

    print("加载检索组件...")
    t0 = time.perf_counter()

    enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
    dense = DenseIndex(enc, collection="kb_v1", path=str(DATA / "qdrant"))

    tk = Tokenizer()
    sparse = BM25Index(tk)
    sparse.load(DATA / "bm25.pkl")

    reranker = None
    try:
        reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"), device="cuda")
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] reranker 不可用: {type(exc).__name__}: {str(exc)[:60]}")

    cfg = RetrievalConfig(
        use_sparse=True, use_rerank=reranker is not None,
        dense_top_k=30, sparse_top_k=30, fusion_top_n=15, final_top_k=5,
    )
    pipe = RetrievalPipeline(dense=dense, sparse=sparse, reranker=reranker, config=cfg)
    print(f"  就绪 {time.perf_counter()-t0:.1f}s  "
          f"向量 {dense.count()} 点 / BM25 {len(sparse.chunk_ids)} 块 / "
          f"rerank {'开' if reranker else '关'}")
    return pipe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="用 MockLLM，不调真实 API")
    ap.add_argument("--question", default=None, help="只测单条")
    args = ap.parse_args()

    print("=" * 78)
    print("端到端测试" + ("（MockLLM）" if args.mock else "（真实 DeepSeek）"))
    print("=" * 78)

    from generation.answer import AnswerConfig, Answerer
    from generation.llm import LLMClient

    pipe = build_pipeline()
    store = load_chunk_store()
    print(f"块元数据: {len(store)}")

    if args.mock:
        client = MockLLM()
    else:
        client = LLMClient()
        if not client.available:
            print("\n[X] 未配置 API key")
            print("    1. 复制 .env.example 为 .env")
            print("    2. 填 DEEPSEEK_API_KEY=sk-xxx")
            print("    3. 或先跑 --mock 验证链路")
            return 1
        print(f"LLM: {client.config.model} @ {client.config.base_url}")

    cfg = AnswerConfig(final_top_k=5)
    answerer = Answerer(pipe, client, cfg, chunk_store=store)

    problems = [(args.question, "自定义", "")] if args.question else PROBLEMS
    results = []

    for q, qtype, expect in problems:
        print("\n" + "-" * 78)
        print(f"[{qtype}] {q}")
        if expect:
            print(f"  期望: {expect}")

        r = answerer.answer(q)
        results.append(r)

        print(f"  检索 {len(r.retrieved)} 块，使用 {len(r.used_chunks)} 块  "
              f"dense={r.top_dense_score}  rerank={r.top_rerank_score}")
        for c in r.used_chunks[:3]:
            flag = "[表]" if c.get("block_type") == "table" else "   "
            print(f"     {flag} {c.get('chunk_id','')[:26]} "
                  f"{(c.get('text','') or '')[:40]}")

        if r.llm_error:
            print(f"  [X] LLM 错误: {r.llm_error}")
            continue

        print(f"  答案: {r.answer[:100]}")
        print(f"  引用: {len(r.citations)} 条  "
              f"有效 {r.citation_stats.get('valid', 0)}  "
              f"(quote 有效率 {r.citation_stats.get('quote_valid_rate', 0):.2f})")
        for c in r.citations[:2]:
            print(f"     [{c.marker}] {c.chunk_id}  quote: {c.quote[:44]}")

        if r.refused:
            print(f"  → 拒答  {r.refuse_reasons}")
        else:
            print(f"  → 作答  耗时 {r.total_ms:.0f}ms  成本 {r.cost_yuan:.6f} 元")

    # ---------- 汇总 ----------
    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    n_refuse = sum(1 for r in results if r.refused)
    n_err = sum(1 for r in results if r.llm_error)
    n_ok = len(results) - n_refuse - n_err
    print(f"总数 {len(results)}  作答 {n_ok}  拒答 {n_refuse}  错误 {n_err}")

    total_cost = sum(r.cost_yuan for r in results)
    total_ms = sum(r.total_ms for r in results)
    print(f"总耗时 {total_ms/1000:.1f}s  平均 {total_ms/max(len(results),1):.0f}ms/条")
    print(f"总成本 {total_cost:.6f} 元  平均 {total_cost/max(len(results),1):.6f} 元/条")

    # 拒答是否符合预期
    print("\n拒答检查:")
    for (q, qtype, _), r in zip(problems, results):
        should_refuse = qtype == "不可回答"
        ok = (r.refused == should_refuse) and not r.llm_error
        mark = "OK " if ok else "FAIL"
        print(f"  [{mark}] {qtype:<10} 拒答={r.refused!s:<5} (应为{should_refuse})  {q[:34]}")

    if args.mock:
        print("\n" + "=" * 78)
        print("Mock 模式说明")
        print("=" * 78)
        print("""
本次用 MockLLM，只验证链路是否打通，不代表真实效果。
真实评测需要：
  1. 在 .env 配置 DEEPSEEK_API_KEY
  2. 去掉 --mock 再跑一次
  3. 标注 100 条评测集后跑 eval/run_eval.py
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
