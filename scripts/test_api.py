"""API 冒烟测试：验证端点契约、编码、错误处理。

覆盖的检查（不需要有效 API key）：
    /health          就绪状态与真实点数
    /documents       6 份文档、标题非空（踩过 title 恒为空的坑）
    /chunk           用 query 参数取块（踩过 chunk_id 含 # 被当 URL 片段丢弃的坑）
    /chunk 不存在    应 404
    /ask 空问题      应 422（pydantic 校验）
    /ask 超长问题    应 422
    UTF-8 中文字段   不能被 Latin-1 破坏

用法：
    python scripts\\test_api.py
    python scripts\\test_api.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys

import httpx

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    mark = "OK  " if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f"  {detail}" if detail else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    with httpx.Client(base_url=args.url, timeout=120) as c:
        # ---------- /health ----------
        print("\n[1] /health")
        try:
            h = c.get("/health")
        except Exception as exc:  # noqa: BLE001
            print(f"  [X] 连不上 {args.url}: {exc}")
            print("      先启动：uvicorn app.api:app --port 8000")
            return 1
        check("返回 200", h.status_code == 200, f"status={h.status_code}")
        hj = h.json()
        check("ready 为 true", hj.get("ready") is True,
              f"load_error={hj.get('load_error')!r}")
        pts = hj.get("dense_points", 0)
        check("向量点数 > 1000", isinstance(pts, int) and pts > 1000, f"points={pts}")
        check("重排已启用", hj.get("rerank_enabled") is True)
        check("稀疏检索已启用", hj.get("sparse_enabled") is True)

        # ---------- /documents ----------
        print("\n[2] /documents")
        d = c.get("/documents")
        check("返回 200", d.status_code == 200)
        dj = d.json()
        docs = dj.get("documents", [])
        check("文档数为 6", dj.get("n") == 6, f"n={dj.get('n')}")

        expected = {"spec_01", "ar_01", "ar_03", "tech_01", "tech_02", "tech_03"}
        got = {x["doc_id"] for x in docs}
        check("doc_id 集合正确", got == expected, f"缺 {expected - got} 多 {got - expected}")

        # 标题非空 —— 踩过 title 恒为 "" 的坑（API 从 meta 读，但序列化在顶层）
        titled = [x for x in docs if x.get("title")]
        check("每份文档都有标题", len(titled) == len(docs),
              f"{len(docs) - len(titled)} 份缺标题")
        for x in docs:
            print(f"       {x['doc_id']:<9} {x['chunks']:>4} 块  "
                  f"{x['tables']:>3} 表格  {x.get('title', '')}")

        # 中文标题没被编码破坏
        zh_ok = any("年报" in x.get("title", "") or "手册" in x.get("title", "")
                    for x in docs)
        check("中文标题编码正确", zh_ok)

        # ---------- /chunk ----------
        print("\n[3] /chunk 溯源")
        cid = "ar_01#p28#t37"
        ck = c.get("/chunk", params={"chunk_id": cid})
        check("返回 200", ck.status_code == 200, f"status={ck.status_code}")
        if ck.status_code == 200:
            ckj = ck.json()
            check("chunk_id 回显一致", ckj.get("chunk_id") == cid)
            check("页码为 28", ckj.get("page") == 28, f"page={ckj.get('page')}")
            check("类型为 table", ckj.get("block_type") == "table")
            check("文本含表格头上下文", ckj.get("text", "").startswith("【"),
                  ckj.get("text", "")[:40])
            check("文本含公司名", "太湖远大" in ckj.get("text", ""))
            check("有原文", len(ckj.get("text", "")) > 100)

        # 不存在应 404
        r404 = c.get("/chunk", params={"chunk_id": "no_such#p1#c1"})
        check("不存在的块返回 404", r404.status_code == 404, f"status={r404.status_code}")

        # ---------- 参数校验 ----------
        print("\n[4] /ask 参数校验（不消耗 LLM 额度）")
        r_empty = c.post("/ask", json={"question": ""})
        check("空问题返回 422", r_empty.status_code == 422, f"status={r_empty.status_code}")

        r_long = c.post("/ask", json={"question": "啊" * 600})
        check("超长问题返回 422", r_long.status_code == 422, f"status={r_long.status_code}")

        r_bad = c.post("/ask", json={"question": "测试", "top_k": 99})
        check("top_k 越界返回 422", r_bad.status_code == 422, f"status={r_bad.status_code}")

        # ---------- 真实问答（需要有效 key） ----------
        print("\n[5] /ask 真实问答")
        r = c.post("/ask", json={"question": "PostgreSQL 的整数类型有哪几种？",
                                 "top_k": 5, "return_context": True})
        if r.status_code == 200:
            rj = r.json()
            check("返回 200", True)
            check("未拒答", not rj.get("refused"),
                  f"reasons={rj.get('refuse_reasons')}")
            check("有答案", len(rj.get("answer", "")) > 5,
                  rj.get("answer", "")[:60])
            check("有引用", len(rj.get("citations", [])) > 0,
                  f"n={len(rj.get('citations', []))}")
            check("有召回上下文", len(rj.get("context", [])) > 0)
            print(f"       答案: {rj.get('answer','')[:80]}")
            print(f"       延迟: {rj.get('latency_ms')}ms  成本: {rj.get('cost_yuan')}元")
        else:
            body = r.text[:260]
            print(f"  [!] status={r.status_code}  {body}")
            # 关键契约：LLM 故障必须报 5xx，不能返回 200 + "生成失败"
            check("LLM 故障返回 502", r.status_code == 502, f"status={r.status_code}")
            if r.status_code == 502:
                try:
                    detail = r.json().get("detail", {})
                    check("错误体标明不是拒答",
                          "拒答" in str(detail.get("note", "")))
                    check("错误体保留检索结果",
                          len(detail.get("retrieved_chunk_ids", [])) > 0,
                          f"n={len(detail.get('retrieved_chunk_ids', []))}")
                except Exception:  # noqa: BLE001
                    check("错误体是 JSON", False)
            if "401" in body or "invalid" in body.lower() or "authentic" in body.lower():
                print("      → API key 无效。这是目前唯一的阻塞项。")
                print("      → 到 https://platform.deepseek.com/api_keys 创建新 key，")
                print("        填进 rag-kb\\.env 的 DEEPSEEK_API_KEY（格式 sk- + 32 位十六进制）")
                print("      → 换 key 后本测试应从 26/26 通过")
            # 402 余额不足 也是可能的
            elif r.status_code == 402:
                print("      → 账户余额不足，充值后重试")

    # ---------- 汇总 ----------
    print("\n" + "=" * 70)
    print(f"通过 {len(PASS)}  失败 {len(FAIL)}  共 {len(PASS) + len(FAIL)}")
    if FAIL:
        print("失败项:")
        for f in FAIL:
            print(f"  - {f}")
    print("=" * 70)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())