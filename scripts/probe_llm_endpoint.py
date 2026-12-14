"""探测 LLM 端点：找出当前 key 到底能调通哪个服务商、哪个模型。

为什么需要这个脚本：
    API key 的格式不能可靠地判断服务商，
    而 DeepSeek 官方 / 阿里云百炼(DashScope) / 智谱 / 月之暗面 的
    OpenAI 兼容端点各不相同。
    猜地址是最浪费时间的排障方式，所以直接穷举探测。

做法：
    1. GET {base}/models  —— 最轻的鉴权探测，成功就能拿到模型清单
    2. POST {base}/chat/completions 用一个极短的请求验证真实可用
    3. 报告每个组合的 HTTP 状态码与错误摘要

不打印完整 key（只显示前 8 位与末 4 位）。

用法：
    python scripts\\probe_llm_endpoint.py
    python scripts\\probe_llm_endpoint.py --base https://dashscope.aliyuncs.com/compatible-mode/v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 常见服务商的 OpenAI 兼容端点
ENDPOINTS = [
    ("阿里云百炼 DashScope（国内）", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    ("阿里云百炼 DashScope（国际）", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
    ("DeepSeek 官方", "https://api.deepseek.com/v1"),
    ("DeepSeek 官方（无 /v1）", "https://api.deepseek.com"),
    ("智谱 BigModel", "https://open.bigmodel.cn/api/paas/v4"),
    ("月之暗面 Moonshot", "https://api.moonshot.cn/v1"),
]

# 各服务商的 DeepSeek 模型名差异很大
MODEL_CANDIDATES = [
    "deepseek-chat",
    "deepseek-v3",
    "deepseek-v3.1",
    "deepseek-r1",
    "deepseek-reasoner",
    "qwen-plus",
]


def load_key() -> str:
    """从 .env 读 key，不依赖 python-dotenv。"""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "LLM_API_KEY"):
            v = v.strip().strip('"').strip("'")
            if v and "xxx" not in v.lower():
                return v
    return ""


def mask(key: str) -> str:
    if len(key) <= 12:
        return "***"
    return f"{key[:8]}{'*' * 8}{key[-4:]}（长度 {len(key)}）"


def probe_models(client: httpx.Client, base: str, key: str) -> tuple[bool, list[str], str]:
    """GET /models —— 最轻量的鉴权探测。"""
    try:
        r = client.get(f"{base}/models",
                       headers={"Authorization": f"Bearer {key}"},
                       timeout=20)
    except Exception as exc:  # noqa: BLE001
        return False, [], f"连接失败 {type(exc).__name__}: {str(exc)[:80]}"

    if r.status_code != 200:
        return False, [], f"HTTP {r.status_code}: {r.text[:160]}"

    try:
        data = r.json()
        ids = [m.get("id", "") for m in data.get("data", [])]
        return True, ids, "ok"
    except Exception:  # noqa: BLE001
        return True, [], f"200 但非标准 JSON: {r.text[:120]}"


def probe_chat(client: httpx.Client, base: str, key: str, model: str) -> tuple[bool, str]:
    """POST /chat/completions —— 真正验证模型可用。"""
    try:
        r = client.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": "只回复两个字：正常"}],
                "max_tokens": 16,
                "temperature": 0,
            },
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"连接失败 {type(exc).__name__}: {str(exc)[:80]}"

    if r.status_code != 200:
        return False, f"HTTP {r.status_code}: {r.text[:200]}"

    try:
        obj = r.json()
        content = obj["choices"][0]["message"]["content"]
        usage = obj.get("usage", {})
        return True, (f"回复={content[:30]!r}  "
                      f"tokens in/out={usage.get('prompt_tokens')}/{usage.get('completion_tokens')}")
    except Exception as exc:  # noqa: BLE001
        return True, f"200 但解析失败: {type(exc).__name__}: {r.text[:150]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="只测指定端点")
    ap.add_argument("--model", help="只测指定模型")
    ap.add_argument("--skip-chat", action="store_true", help="只做 /models 探测")
    args = ap.parse_args()

    key = load_key()
    if not key:
        print("[X] 没在 .env 里找到 API key")
        return 1

    print("=" * 74)
    print(f"探测 key: {mask(key)}")
    print("=" * 74)

    endpoints = ENDPOINTS
    if args.base:
        endpoints = [(args.base, args.base.rstrip("/"))]

    working: list[tuple[str, str, list[str]]] = []

    with httpx.Client(follow_redirects=True) as client:
        for label, base in endpoints:
            print(f"\n[{label}]")
            print(f"  {base}/models")
            ok, models, msg = probe_models(client, base, key)
            if not ok:
                print(f"  [X] {msg}")
                continue

            print(f"  [OK] 鉴权通过，可用模型 {len(models)} 个")
            if models:
                # 只打印与 deepseek/qwen 相关的
                interesting = [m for m in models
                               if any(t in m.lower() for t in ("deepseek", "qwen"))]
                show = interesting or models
                for m in show[:14]:
                    print(f"       - {m}")
                if len(show) > 14:
                    print(f"       … 还有 {len(show)-14} 个")

            working.append((label, base, models))

            if args.skip_chat:
                continue

            # 选模型：优先用户指定 → 服务商真实列表 → 候选表
            if args.model:
                to_try = [args.model]
            else:
                pool = [m for m in models if "deepseek" in m.lower()]
                to_try = pool[:3] if pool else []
                for cand in MODEL_CANDIDATES:
                    if cand not in to_try:
                        to_try.append(cand)
                to_try = to_try[:4]

            for model in to_try:
                ok2, msg2 = probe_chat(client, base, key, model)
                mark = "OK  " if ok2 else "X   "
                print(f"  [{mark}] chat model={model:<22} {msg2}")
                if ok2:
                    print("\n" + "=" * 74)
                    print("找到可用组合，写入 .env：")
                    print(f"  LLM_BASE_URL={base}")
                    print(f"  LLM_MODEL={model}")
                    print("=" * 74)
                    if working:
                        print(f"服务商: {working[-1][0]}")
                    return 0

    print("\n" + "=" * 74)
    if not working:
        print("[X] 所有端点的 /models 都失败")
        print("    可能原因：")
        print("      1. key 已失效或复制不完整")
        print("      2. 该 key 属于未列出的服务商（请确认控制台地址）")
        print("      3. 需要把 192.168.x.x 之类的 IP 加入白名单")
        print("      4. 账户未开通对应模型 / 欠费")
    else:
        print("[!] 鉴权有的通，但 chat 没通")
        print("    通常表示 key 有效但没有开通该模型的调用权限，")
        print("    或模型名不对（以上面列出的真实模型名为准）")
    print("=" * 74)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())