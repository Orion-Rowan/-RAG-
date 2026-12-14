"""LLM 调用层：统一接口、重试、token 计量、成本核算。

设计理由：
    1. 用 **OpenAI 兼容协议**（httpx 直接发请求，不引 openai SDK）——
       DeepSeek / Qwen / Moonshot / 智谱都兼容，换 base_url 即可，不绑死厂商。
       不引 SDK 的好处：依赖少、pydantic 版本冲突少、行为透明。
    2. 必须计量 token 与成本 —— 企业场景第一个被问"这东西一个月烧多少钱"。
    3. 必须重试 —— LLM API 偶发 429/5xx，单次失败不能让整条评测中断。
    4. 必须支持流式 —— 前端逐字显示，P95 首字延迟才是用户真实感受。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["LLMConfig", "LLMClient", "LLMResponse", "estimate_cost"]


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

@dataclass
class LLMConfig:
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com"
    api_key: str = ""
    temperature: float = 0.0        # 评测必须 0，否则不可复现
    # 注意：推理模型（deepseek-v4.1 / r1 系列）的 reasoning_tokens
    # **也计入 max_tokens**。设 1024 时推理过程会吃光预算，
    # content 被截成空串或半截 JSON —— 实测踩过，导致引用有效率 0
    # 进而触发误拒。所以默认放宽到 4096。
    max_tokens: int = 4096
    timeout: float = 120.0
    max_retries: int = 4
    # 成本单价（元 / 百万 token）
    price_input: float = 2.0
    price_output: float = 8.0

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> LLMConfig:
        """从 .env 读取。找不到就用默认值（此时 api_key 为空，调用会报错）。"""
        env = _load_env(env_path)
        # key 的变量名各家不同：DeepSeek 官方用 DEEPSEEK_API_KEY，
        # 阿里云百炼(DashScope) 用 DASHSCOPE_API_KEY。
        # 统一按优先级取，避免换服务商时要改代码。
        key = (env.get("LLM_API_KEY") or env.get("DEEPSEEK_API_KEY")
               or env.get("DASHSCOPE_API_KEY")
               or os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
               or os.environ.get("DASHSCOPE_API_KEY", ""))
        return cls(
            model=env.get("LLM_MODEL") or os.environ.get("LLM_MODEL", "deepseek-chat"),
            base_url=(env.get("LLM_BASE_URL") or
                      os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")).rstrip("/"),
            api_key=key,
            temperature=float(env.get("LLM_TEMPERATURE", 0.0)),
            max_tokens=int(env.get("LLM_MAX_TOKENS", 1024)),
            timeout=float(env.get("LLM_TIMEOUT", 60.0)),
            price_input=float(env.get("LLM_PRICE_INPUT", 2.0)),
            price_output=float(env.get("LLM_PRICE_OUTPUT", 8.0)),
        )


def _load_env(path: str | Path | None = None) -> dict[str, str]:
    """极简 .env 解析（不引 python-dotenv）。"""
    candidates = []
    if path:
        candidates.append(Path(path))
    candidates.append(Path(__file__).resolve().parent.parent / ".env")

    out: dict[str, str] = {}
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            v = v.strip().strip('"').strip("'")
            if v and not v.startswith("sk-xxx"):     # 跳过模板占位符
                out[k.strip()] = v
        break
    return out


# --------------------------------------------------------------------------- #
# 响应
# --------------------------------------------------------------------------- #

@dataclass
class LLMResponse:
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_yuan: float = 0.0
    model: str = ""
    attempts: int = 1
    error: str = ""
    raw: dict = field(default_factory=dict)
    # 推理模型的思考 token（计入 completion_tokens，也计入 max_tokens 预算）
    reasoning_tokens: int = 0
    reasoning_text: str = ""
    finish_reason: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.text)


def estimate_cost(prompt_tokens: int, completion_tokens: int,
                  price_input: float, price_output: float) -> float:
    """成本（元）。单价单位是 元/百万 token。"""
    return round(
        prompt_tokens / 1_000_000 * price_input
        + completion_tokens / 1_000_000 * price_output,
        6,
    )


# --------------------------------------------------------------------------- #
# 客户端
# --------------------------------------------------------------------------- #

class LLMClient:
    """OpenAI 兼容的 chat/completions 客户端。"""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._client = None
        # 累计统计（评测结束后汇总成本用）
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost_yuan = 0.0

    @property
    def available(self) -> bool:
        return bool(self.config.api_key)

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("需要 httpx：pip install httpx") from exc

        self._client = httpx.Client(
            base_url=self.config.base_url,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.config.timeout,
        )
        return self._client

    def chat(self, system: str, user: str) -> LLMResponse:
        """单轮对话，带重试。返回结构化响应（含成本）。"""
        if not self.available:
            return LLMResponse(error="未配置 API key（在 .env 里设 DEEPSEEK_API_KEY）")

        client = self._ensure_client()
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }

        last_err = ""
        for attempt in range(1, self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = client.post("/chat/completions", json=payload)
                latency = (time.perf_counter() - t0) * 1000

                if resp.status_code == 429:
                    last_err = "429 限流"
                    time.sleep(min(2 ** attempt, 20))
                    continue
                if resp.status_code >= 500:
                    last_err = f"{resp.status_code} 服务端错误"
                    time.sleep(min(2 ** attempt, 20))
                    continue
                if resp.status_code >= 400:
                    # 400 通常是请求问题（key 错、模型名错），重试无意义
                    body = resp.text[:300]
                    return LLMResponse(
                        error=f"HTTP {resp.status_code}: {body}",
                        latency_ms=latency, attempts=attempt,
                    )

                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = msg.get("content", "") or ""
                reasoning = msg.get("reasoning_content", "") or ""
                finish = choice.get("finish_reason", "") or ""
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                rdet = usage.get("completion_tokens_details") or {}
                rt = int(rdet.get("reasoning_tokens", 0) or 0)
                cost = estimate_cost(pt, ct,
                                     self.config.price_input, self.config.price_output)

                self.total_calls += 1
                self.total_prompt_tokens += pt
                self.total_completion_tokens += ct
                self.total_cost_yuan += cost

                # 内容为空或 JSON 被截断，必须显式报错。
                # 如果静默返回空 text，上层会当成"模型拒答"或"解析失败"，
                # 最终表现成一次**误拒** —— 指标被污染且难以归因。
                err = ""
                if not text.strip():
                    if rt and rt >= self.config.max_tokens * 0.8:
                        err = (f"模型返回空内容：推理消耗了 {rt} 个 token，"
                               f"max_tokens={self.config.max_tokens} 被耗尽，请调大上限")
                    else:
                        err = f"模型返回空内容（finish_reason={finish!r}）"
                elif finish == "length":
                    err = (f"输出被截断（finish_reason='length'，"
                           f"completion_tokens={ct}，推理 {rt}），JSON 大概率不完整")

                return LLMResponse(
                    text=text, prompt_tokens=pt, completion_tokens=ct,
                    latency_ms=latency, cost_yuan=cost,
                    model=self.config.model, attempts=attempt, raw=data,
                    reasoning_tokens=rt, reasoning_text=reasoning,
                    finish_reason=finish, error=err,
                )

            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {str(exc)[:120]}"
                if attempt < self.config.max_retries:
                    time.sleep(min(2 ** attempt, 20))

        return LLMResponse(error=last_err or "未知错误", attempts=self.config.max_retries)

    def chat_stream(self, system: str, user: str):
        """流式对话，逐块 yield 文本增量。用于前端首字延迟优化。"""
        if not self.available:
            raise RuntimeError("未配置 API key")

        client = self._ensure_client()
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }
        with client.stream("POST", "/chat/completions", json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", "ignore")[:300]
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                chunk = line[6:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield piece

    def stats(self) -> dict:
        return {
            "calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "cost_yuan": round(self.total_cost_yuan, 4),
            "avg_cost_per_call": round(
                self.total_cost_yuan / self.total_calls, 6
            ) if self.total_calls else 0.0,
        }

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    cfg = LLMConfig.from_env()
    print("配置:")
    print(f"  模型     {cfg.model}")
    print(f"  base_url {cfg.base_url}")
    print(f"  api_key  {'已配置（' + cfg.api_key[:8] + '...）' if cfg.api_key else '❌ 未配置'}")
    print(f"  温度     {cfg.temperature}")
    print(f"  单价     输入 {cfg.price_input} 元/M，输出 {cfg.price_output} 元/M")

    print("\n成本估算示例:")
    for pt, ct in [(1000, 200), (5000, 500), (8000, 800)]:
        c = estimate_cost(pt, ct, cfg.price_input, cfg.price_output)
        print(f"  输入 {pt:>5} + 输出 {ct:>4} token -> {c:.6f} 元")

    if not cfg.api_key:
        print("\n[!] 未配置 key，跳过真实调用测试")
        print("    在 rag-kb/.env 里填入 DEEPSEEK_API_KEY=sk-xxx")
        raise SystemExit(0)

    print("\n真实调用测试:")
    client = LLMClient(cfg)
    r = client.chat(
        system="你是一个简洁的助手，只输出 JSON。",
        user='请输出 {"ok": true, "msg": "连接成功"}',
    )
    if r.ok:
        print(f"  [OK] {r.text[:100]}")
        print(f"  延迟 {r.latency_ms:.0f}ms  token {r.prompt_tokens}+{r.completion_tokens}"
              f"  成本 {r.cost_yuan:.6f} 元")
    else:
        print(f"  [FAIL] {r.error}")
