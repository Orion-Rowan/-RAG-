"""真实模型加载 + GPU 推理验证（使用本地已下载的模型）。

跑法：python setup\\test_models.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

EMBED_DIR = ROOT / "models" / "bge-m3"
RERANK_DIR = ROOT / "models" / "bge-reranker-v2-m3"


def gb(n: float) -> str:
    return f"{n / 1024**3:.2f} GB"


def main() -> int:
    print("=" * 76)
    print("真实模型 GPU 推理验证")
    print("=" * 76)
    print(f"CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"显卡: {torch.cuda.get_device_name(0)}")

    failure = 0

    # ------------------------------------------------------------------ #
    print("\n[1] Embedding: bge-m3")
    # ------------------------------------------------------------------ #
    try:
        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        emb = SentenceTransformer(str(EMBED_DIR), device="cuda")
        print(f"    加载 {time.perf_counter() - t0:.1f}s  维度 {emb.get_sentence_embedding_dimension()}")

        docs = [
            "第十二条 安全事件发生后，应当在二十四小时内向监管部门报告。",
            "本规定适用于在中华人民共和国境内处理自然人个人信息的活动。",
            "2023 年公司研发投入 1200 万元，占营业收入的 12.4%。",
            "员工出差住宿标准：一线城市每晚不超过 600 元。",
        ]

        t0 = time.perf_counter()
        dvec = emb.encode(docs, normalize_embeddings=True, convert_to_tensor=True)
        print(f"    编码 {len(docs)} 条文档: {(time.perf_counter()-t0)*1000:.0f}ms")

        cases = [
            ("报告时限是多久？", 0),
            ("研发投入占营收多少？", 2),
            ("出差住宿报销上限？", 3),
            ("个人信息处理规定适用哪？", 1),
        ]
        all_ok = True
        for q, expect in cases:
            t0 = time.perf_counter()
            qv = emb.encode([q], normalize_embeddings=True, convert_to_tensor=True)
            ms = (time.perf_counter() - t0) * 1000
            sims = (dvec @ qv.T).squeeze(-1)
            best = int(torch.argmax(sims).item())
            ok = best == expect
            all_ok &= ok
            print(f"    [{'OK' if ok else 'MISS'}] {q:<18} -> 第{best+1}条(期望{expect+1}) "
                  f"sim={sims[best].item():.3f}  {ms:.0f}ms")

        if not all_ok:
            print("    [!] 有未命中，检查模型加载是否正确")
            failure += 1
        print(f"    显存: {gb(torch.cuda.memory_allocated())}")

    except Exception as exc:  # noqa: BLE001
        print(f"    [FAIL] {type(exc).__name__}: {exc}")
        failure += 1

    # ------------------------------------------------------------------ #
    print("\n[2] Reranker: bge-reranker-v2-m3")
    # ------------------------------------------------------------------ #
    try:
        from sentence_transformers import CrossEncoder

        t0 = time.perf_counter()
        # CrossEncoder 直接读 local dir；bge-reranker 与 CrossEncoder 接口兼容
        import os

        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        reranker = CrossEncoder(str(RERANK_DIR), max_length=512, device="cuda")
        print(f"    加载 {time.perf_counter() - t0:.1f}s")

        q = "报告时限是多久？"
        cands = [
            "第十二条 安全事件发生后，应当在二十四小时内向监管部门报告。",
            "本规定适用于在中华人民共和国境内处理自然人个人信息的活动。",
            "2023 年公司研发投入 1200 万元。",
            "员工出差住宿标准：一线城市每晚不超过 600 元。",
        ]

        t0 = time.perf_counter()
        scores = reranker.predict([[q, c] for c in cands])
        ms = (time.perf_counter() - t0) * 1000
        print(f"    重排 {len(cands)} 候选: {ms:.0f}ms")

        order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
        for rank, i in enumerate(order, 1):
            print(f"        #{rank} {float(scores[i]):+.4f}  {cands[i][:30]}")
        if order[0] == 0:
            print("    [OK] 正确识别最相关段落")
        else:
            print("    [!] 首名不是期望段落")
            failure += 1

    except Exception as exc:  # noqa: BLE001
        print(f"    [FAIL] {type(exc).__name__}: {exc}")
        failure += 1

    # ------------------------------------------------------------------ #
    print("\n[3] 双模型常驻显存")
    # ------------------------------------------------------------------ #
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        free, total = torch.cuda.mem_get_info()
        print(f"    PyTorch 分配 {gb(alloc)}  保留 {gb(reserved)}")
        print(f"    驱动可用 {gb(free)} / {gb(total)}")
        if free / 1024**3 < 1.0:
            print("    [!] 余量不足 1GB，批处理需谨慎")
            failure += 1
        else:
            print(f"    [OK] 余量 {gb(free)}，足够并发")

    print("\n" + "=" * 76)
    if failure == 0:
        print("[√] 模型层全部验证通过")
    else:
        print(f"[X] {failure} 项失败")
    print("=" * 76)
    return 0 if failure == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
