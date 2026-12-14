"""诊断：为什么真实 LLM 输出会导致"引用有效率 0"的误拒。

假设：JSON 输出被 max_tokens 截断 → 解析失败 → 退化成原文当答案
      → 引用为 0 → 硬规则拒答。

验证方法：直接调一次 LLM，打印 finish_reason / token 数 / 尾部字符。

用法：
    python scripts\\diagnose_llm_output.py
    python scripts\\diagnose_llm_output.py --question "PostgreSQL 的整数类型有哪几种？"
    python scripts\\diagnose_llm_output.py --max-tokens 2048
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_Q = "怎么在分区表上创建索引，有什么限制？"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default=DEFAULT_Q)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="覆盖 max_tokens（0=用 .env 配置）")
    args = ap.parse_args()

    from generation.answer import build_user_prompt, load_system_prompt
    from generation.citation import parse_answer_json
    from generation.llm import LLMClient
    from retrieval.dense import DenseIndex, Encoder
    from retrieval.pipeline import RetrievalConfig, RetrievalPipeline
    from retrieval.rerank import Reranker
    from retrieval.sparse import BM25Index, Tokenizer

    data = ROOT / "data"
    enc = Encoder(str(ROOT / "models" / "bge-m3"), device="cuda")
    dense = DenseIndex(enc, collection="kb_v1", path=str(data / "qdrant"))
    sparse = BM25Index(Tokenizer()); sparse.load(data / "bm25.pkl")
    reranker = Reranker(str(ROOT / "models" / "bge-reranker-v2-m3"), device="cuda")
    pipe = RetrievalPipeline(dense=dense, sparse=sparse, reranker=reranker,
                             config=RetrievalConfig(dense_top_k=30, sparse_top_k=30,
                                                    fusion_top_n=15, final_top_k=5))

    client = LLMClient()
    print("=" * 74)
    print(f"模型    : {client.config.model}")
    print(f"端点    : {client.config.base_url}")
    print(f"max_tok : {client.config.max_tokens}"
          + (f"  → 覆盖为 {args.max_tokens}" if args.max_tokens else ""))
    print(f"问题    : {args.question}")
    print("=" * 74)

    if args.max_tokens:
        client.config.max_tokens = args.max_tokens

    res = pipe.search(args.question)
    chunks = res.final[:5]
    print(f"\n检索 {len(chunks)} 块:")
    for c in chunks:
        print(f"  {c['chunk_id']:<24} rerank={c.get('rerank_score', 0):.4f}")

    system = load_system_prompt()
    user = build_user_prompt(args.question, chunks)
    resp = client.chat(system, user)

    print("\n" + "-" * 74)
    print("LLM 响应")
    print("-" * 74)
    if not resp.ok:
        print(f"[X] 调用失败: {resp.error}")
        return 1

    raw = resp.text or ""
    finish = ""
    if isinstance(resp.raw, dict):
        ch = (resp.raw.get("choices") or [{}])[0]
        finish = ch.get("finish_reason", "")

    print(f"finish_reason : {finish!r}")
    print(f"completion_tok: {resp.completion_tokens}")
    print(f"prompt_tok    : {resp.prompt_tokens}")
    print(f"文本长度      : {len(raw)} 字符")
    print(f"以 '{{' 开头   : {raw.strip().startswith('{')}")
    print(f"以 '}}' 结尾   : {raw.strip().endswith('}')}")
    print(f"含 ``` 代码块  : {'```' in raw}")

    print(f"\n尾部 120 字符:\n  ...{raw[-120:]!r}")

    # 关键判定
    print("\n" + "-" * 74)
    print("解析结果")
    print("-" * 74)
    parsed = parse_answer_json(raw)
    print(f"answer 长度    : {len(parsed.answer)}")
    print(f"citations      : {len(parsed.citations)}")
    print(f"refused        : {parsed.refused}")

    truncated = finish == "length" or not raw.strip().endswith("}")
    if truncated and not parsed.citations:
        print("\n[诊断] JSON 被截断 → 解析失败 → 无引用 → 硬规则误拒")
        print("       修复：提高 max_tokens，或检测 finish_reason='length' 后重试")
    elif parsed.citations:
        print("\n[诊断] 解析正常")
    else:
        print("\n[诊断] 解析成功但无引用（可能是模型认为资料不足）")

    print("\n原始输出前 500 字符:")
    print(raw[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())