# 推理模型的 max_tokens 陷阱：一次误拒的真实归因

> 症状是"引用有效率 0 → 误拒"，根因却在 LLM 客户端的 token 预算。
> 这类跨层归因是 RAG 项目里最耗时的调试

---

## 一、切换到真实 LLM 后立刻出问题

MockLLM 下 5/5 全对。换成真实的 `deepseek-v4.1-flash-1017`（阿里云百炼）后：

```
[FAIL] 单跳   拒答=True  (应为False)  数值类型有哪些
[FAIL] 单跳   拒答=True  (应为False)  怎么创建索引
[OK  ] 表格   拒答=False (应为False)
[OK  ] 不可回答 拒答=True  (应为True)
[OK  ] 不可回答 拒答=True  (应为True)
```

**两道单跳题被误拒**，而表格题正常。

输出里能直接看到线索：

```
答案: {
  "answer": "在分区表上创建索引会自动应用于整个层次结构 [c1]；...
  引用: 0 条  有效 0  (quote 有效率 0.00)
  → 拒答  ['引用有效率 0.00 < 阈值 0.5', '答案未提供任何引用出处']
```

**答案文本以 `{` 开头** —— 说明 JSON 没解析成功，
退化成"把原始输出当答案"，于是引用数 0，触发硬规则拒答。

而"引用有效率 < 20% → 判编造 → 拒答"这条规则本身是对的（fail-closed），
问题在**上游**。

---

## 二、第一次误判：以为是 JSON 解析器的问题

`parse_answer_json` 的容错逻辑已经处理了三种情况：

1. 纯 JSON
2. 被 ```json 代码块包裹
3. 前后有解释性文字

三种都能解析。所以不是解析器的容错不够。

而且**表格题能解析成功**（3 条引用、有效率 1.00），
同一个解析器、同一个 prompt，只是问题不同 —— 说明是**输出本身不完整**。

---

## 三、真正的根因：推理模型的思考 token 占用了 max_tokens

直接看一次原始 API 响应：

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "reasoning_content": "我们需要回答中文，一句话。需要准确：PostgreSQL整数类型有...",
      "content": "PostgreSQL 的整数类型有 smallint（int2）、integer（int4）和 bigint（int8）三种。"
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 51,
    "completion_tokens": 90,
    "completion_tokens_details": {
      "reasoning_tokens": 61,
      "text_tokens": 28
    }
  }
}
```

**关键点：`reasoning_tokens` 也计入 `max_tokens`。**

简单问题（51 prompt token）时：reasoning 61 + text 28 = 90，远小于 1024，没问题。

但 RAG 的 prompt 是 **2346 token**（5 个块 + 严格 JSON schema + 5 条铁律），
模型的推理过程也变长。诊断时实测：

```
max_tokens = 1024
finish_reason = 'length'      ← 被截断
completion_tokens = 1024      ← 正好撞上限
```

推理过程吃掉了绝大部分预算，`content` 只剩几十个 token，
JSON 在 `可以在分区表上使用 CR` 处硬切断 —— 不完整的 JSON，解析必然失败。

把 `max_tokens` 提到 **4096** 后：

```
finish_reason = 'stop'
completion_tokens = 1512      ← 实际需要 1512，原来的 1024 根本不够
answer 长度 = 463
citations = 7                 ← JSON 完整，7 条引用全部解析出来
```

**1512 > 1024，直接证明了截断。**

---

## 四、为什么这个 bug 特别难发现

### 4.1 它伪装成"业务判断"

表面现象是"拒答了"，而拒答在这个系统里是**正常功能**。
如果不去看 `quote_valid_rate` 和答案文本，很容易以为"模型觉得资料不足"。

### 4.2 它在表格题上不发作

表格题答案短（就一个数字），推理短，1024 够用。
所以 5 条测试里 3 条正常、2 条失败 —— **部分失败最容易误判成"模型不稳定"**。

### 4.3 它是静默的

`LLMResponse.ok` 的定义是 `not error and bool(text)`。
截断时 `text` 非空（有半截 JSON），`error` 为空，所以 `ok=True`。
客户端认为"调用成功"，上层认为"模型输出格式不对"，**错误被记在了错误的一层**。

---

## 五、修复：三处都要改

### 5.1 提高默认 max_tokens

```python
max_tokens: int = 4096     # 原 1024
timeout: float = 120.0     # 原 60（4096 token 需要更久）
```

注释里写清原因，避免以后有人"优化"回去：

```python
# 注意：推理模型（deepseek-v4.1 / r1 系列）的 reasoning_tokens
# **也计入 max_tokens**。设 1024 时推理过程会吃光预算，
# content 被截成空串或半截 JSON —— 实测踩过，导致引用有效率 0
# 进而触发误拒。所以默认放宽到 4096。
```

### 5.2 捕获并暴露 finish_reason / reasoning_tokens

```python
@dataclass
class LLMResponse:
    ...
    reasoning_tokens: int = 0      # 思考 token
    reasoning_text: str = ""       # 思考内容（调试用，不进 prompt）
    finish_reason: str = ""        # 'stop' | 'length' | 'content_filter'
```

### 5.3 截断与空内容必须显式报错

```python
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
```

**为什么必须报错而不是静默降级**：

如果静默返回空 text，上层会把它当成"模型拒答"或"解析失败"，
最终表现成一次**误拒** —— 指标被污染，而且归因到错误的层（以为是拒答策略太严）。

宁可让调用失败并把原因写清楚，也不要制造一个语义错误的"正常返回"。

---

## 六、修复前后对比

| | 修复前 | 修复后 |
|---|---|---|
| max_tokens | 1024 | 4096 |
| 真实 e2e 拒答检查 | **3/5**（2 个误拒） | **5/5** |
| 长问题 finish_reason | `length` | `stop` |
| completion_tokens | 1024（撞顶） | 1512 |
| 引用解析 | 0 条 | 7 条 |
| API 契约测试 | 24/24（LLM 部分未验证） | **26/26**（含真实问答） |

端到端实测数据（5 条真实调用）：

```
总耗时 54.1s  平均 10813ms/条
总成本 0.013751 元  平均 0.002750 元/条
作答 3  拒答 2  错误 0
```

拒答判定全部正确：

```
[OK] 单跳      作答   数值类型有哪些
[OK] 单跳      作答   怎么创建索引
[OK] 表格      作答   研发投入占营业收入的比例是多少
[OK] 不可回答  拒答   公司董事长的个人手机号是多少      (rerank 0.117)
[OK] 不可回答  拒答   2029年的营业收入预测是多少        (rerank 0.106)
```

注意最后两条的 rerank 分数 **0.117 / 0.106**，
和可回答题的 **0.92 ~ 0.997** 差了 8 倍 —— 再次验证了
"拒答必须放在 rerank 之后"这个核心结论。

---

## 七、顺带发现的服务商差异

阿里云百炼（DashScope）与 DeepSeek 官方并不等价：

| | DeepSeek 官方 | 阿里云百炼 |
|---|---|---|
| base_url | `https://api.deepseek.com` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 模型名 | `deepseek-chat` / `deepseek-reasoner` | `deepseek-v4.1-flash-1017` 等 20 个 |
| key 环境变量 | `DEEPSEEK_API_KEY` | `DASHSCOPE_API_KEY` |
| 可用模型总数 | 少数几个 | **197 个**（含 qwen 全家桶） |

**同一个 key 在 DeepSeek 官方端点返回 401，在百炼端点却是 197 个模型全部可用。**

这解释了最初那个"key 无效"的误判 ——
拿到 401 时我确认了"网络正常、端点可达"（有 `request_id`），
但没意识到**端点与 key 不配套**。

### 教训

API 报 401 时，"key 无效"只是可能原因之一。完整排查顺序：

1. key 是否复制完整（首尾空格、换行）
2. **端点是否与 key 的平台匹配** ← 这次就是这条
3. 账户是否欠费 / 未开通该模型
4. IP 白名单
5. key 是否已过期/被删

而**最快的定位方法是 `GET /models`** ——
它只做鉴权不做推理，几乎不耗额度，
成功就直接返回完整可用模型清单，一步排除"端点错"和"模型名错"。

这个探测脚本固化成了 `scripts/probe_llm_endpoint.py`：

```powershell
python scripts\probe_llm_endpoint.py
```

实测输出：

```
[阿里云百炼 DashScope（国内）]
  https://dashscope.aliyuncs.com/compatible-mode/v1/models
  [OK] 鉴权通过，可用模型 197 个
  [OK] chat model=deepseek-v4.1-flash-1017 回复='正常' tokens in/out=35/3
```

---

## 八、成本校准

百炼的 `deepseek-v4.1-flash` 单价与 DeepSeek 官方不同。
`.env` 里先按保守值配置：

```
LLM_PRICE_INPUT=0.5     # 元/百万 token
LLM_PRICE_OUTPUT=2.0
```

实测单次问答成本 **0.0016 ~ 0.0042 元**（随答案长度变化）。

评测规模估算：

| 项目 | 数量 | 单价 | 成本 |
|---|---|---|---|
| 生成 75 道候选题 | 75 | ~0.005 | ~0.4 元 |
| 6 组消融 × 100 题 | 600 | ~0.003 | ~1.8 元 |
| 调试迭代 | — | — | ~2 元 |
| **合计** | | | **~5 元** |

**注意**：这些是估算，实际以账单为准。
报告里写成本时必须注明"按 XX 单价估算"，不能声称是真实账单金额。

---

## 九、这段经历怎么讲（面试话术）

> "MockLLM 测试 5/5 全过，换成真实模型后有两道单跳题被误拒。
>
> 表面看是拒答策略太严，但我先去看输出 —— 答案文本以 `{` 开头，
> 说明 JSON 没解析成功。而同一个解析器在表格题上是好的。
>
> 再看原始响应，发现用的是推理模型：它先输出 `reasoning_content` 再输出 `content`，
> 而 **reasoning_tokens 也算在 max_tokens 里**。
> 我的 prompt 有 2346 个 token，5 个块加严格 JSON schema，
> 推理过程把 1024 的预算吃光了，`content` 被截断成半截 JSON。
>
> 提到 4096 之后，实测 completion_tokens 需要 1512 —— 原来根本不够。
>
> 修的时候我把三处都改了：提高默认上限、捕获 finish_reason 和 reasoning_tokens、
> 截断时显式报错而不是静默返回。
>
> 最后一条最重要：如果静默返回空文本，上层会当成'模型拒答'，
> 最终表现成一次误拒，指标被污染，而且归因到错误的层 ——
> 你会去调拒答阈值，但实际上跟阈值没关系。"

这段同时展示了：从现象追到根因的能力、
对 LLM API 细节的了解（推理模型 token 计费规则）、
以及"错误必须报在正确的层"这个工程判断。