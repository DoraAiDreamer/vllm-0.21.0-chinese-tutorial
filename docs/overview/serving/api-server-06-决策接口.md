# API Server 之六：决策接口（`/v1/systemone` 与 `/v1/decisions`）

> 版本基线：vLLM **v0.32.1rc1 及以上**。本仓库代码停留在 0.21.0，不含本篇所述代码；以下分析基于上游 vLLM `main` 分支及 MOMA 镜像 `jiutian-moma:1113`（`v0.32.1rc1.dev27+gdcf8158cd`，Python 3.12）的整文件备份核对。
>
> 相关源码（上游）：
> - `vllm/entrypoints/openai/decisions/` —— 决策 API 共享内核（8 个文件）
> - `vllm/entrypoints/generate/structured_decisions/` —— `/v1/systemone` 薄包装（4 个文件）
> - `vllm/entrypoints/launchers/api_server/routers.py` —— 路由挂载
> - `vllm/entrypoints/launchers/api_server/app_state.py` —— 启动期 state 初始化
> - `vllm/model_executor/models/decisions/`（上游）/ `decision_pointer.py`（MOMA 补丁）—— 决策头模型层
>
> 配套阅读：本仓库 [DATAFLOW](../../../../moma-decision-27b/vllm-patches/DATAFLOW.md) / [OPTIMIZATION](../../../../moma-decision-27b/vllm-patches/OPTIMIZATION.md)（MOMA 27B 补丁数据流向与优化路线图）。
>
> **上一篇**：[API Server 之五：配置与部署](./api-server-05-配置与部署.md)

本篇介绍 vLLM 的**结构化决策 API（Structured Decisions）**——一种区别于 Chat/Completions 的"读出"型端点。它不生成自然语言，而是**让模型对一组带标签选项做单步读取，直接返回每个选项的概率**，适用于判断题、分类、评分等"做决定"的场景。服务对外暴露两个并列入口：

| 入口 | 代码位置 | 请求模型 | 定位 |
|---|---|---|---|
| `POST /v1/systemone`（主入口） | `generate/structured_decisions/` | `StructuredDecisionRequest` | Jev 风格决策 API，含诊断字段，日志标记 `[SYSTEMONE]` |
| `POST /v1/decisions` | `openai/decisions/` | `DecisionRequest` | OpenAI 风格决策 API |

两个端点的 serving 类都继承 `BaseServingDecisions`，最终调用**同一个 `strategy.read()`**——同一模型架构对两条路径同时生效，差异只在请求/响应 schema 与 URL。

---

## 1. 它与生成类端点的根本区别

生成类端点（Chat/Completions，见[之三](./api-server-03-openai-接口.md)）走 `engine_client.generate(...)` + `SamplingParams`，产出 token 流。决策端点走的是另一条路：

- **生成类策略（`NextTokenStrategy` 等，`task="generate"`）**：仍然是 `generate(...)`，但 `max_tokens=1`、`temperature=0`，并用 `logprob_token_ids=<标签 token>` 只取标签位置的对数概率；答案 = 标签概率的 softmax。
- **池化类策略（`JointSchemaStrategy`/`D3Strategy`/`DecisionPointerStrategy` 等，`task="token_classify"`/`"classify"`）**：走 `engine_client.encode(...)` + `PoolingParams`，模型骨干 prefill 后由**决策头（decision head / pooler）**在指定 token 位置打分，直接返回每个候选的 logit，softmax 在策略层做。

一句话：**决策 API = 渲染一段结构化 prompt（state + 问题 + 带标签选项）→ 取"标签 token"或"候选位置"的概率 → 归一化成答案**。没有自回归解码，因此延迟低、吞吐高，但要求模型支持对应的读取方式（见 §3 策略注册表）。

---

## 2. 共享内核：`entrypoints/openai/decisions/`

这个目录承载决策 API 的**全部核心逻辑**（问题类型、策略注册表、serving 基类），两套 HTTP 入口都复用它；它自己也通过 `/v1/decisions` 暴露一个 OpenAI 风格端点。

### 2.1 `protocol.py` —— OpenAI 风格请求/响应契约

`DecisionRequest`（pydantic，`extra="forbid"`）核心字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `model` | `ShortText` | 模型名 |
| `input` | `InputText \| list[DecisionInputMessage]` | 决策对象：纯文本或 user 消息数组（上限 131072）；**仅文本**，传 `input_image` 会被 `reject_images` 校验拒绝 |
| `questions` | `list[DecisionQuestion]` | 1–200 个问题，三种类型见 §2.3 |
| `safety_identifier` | `str \| None` | 安全标识符（透传，上限 128） |
| `joint` | `StrictBool` | vLLM 扩展：联合读取，**仅 DiffusionGemma 支持** |
| `read_kwargs` | `dict \| None` | vLLM 扩展：传给模型读取策略的选项 |
| `cache_salt` | `str \| None` | 多租户前缀缓存隔离盐值（建议 43 字符 base64 / 256bit） |

`DecisionResponse`：`model` + `answers: list[DecisionAnswer]` + `OpenAIDecisionUsage`（含 `input_tokens`/`output_tokens`/`total_tokens` 及 cached/cache_write 明细）。

### 2.2 `api_router.py` —— OpenAI 风格入口

```python
router = APIRouter()

@router.post("/v1/decisions",
             dependencies=[Depends(validate_json_request)],
             response_model=DecisionResponse,
             responses={400/404/500/501: ErrorResponse})
@with_cancellation
@load_aware_call
async def create_decision(request: DecisionRequest, raw_request: Request):
    handler = getattr(raw_request.app.state, "openai_serving_decisions", None)
    if handler is None:
        return JSONResponse(... NotImplementedError("The model does not support the Decisions API"))
    result = await handler.create_decisions(request, raw_request)
    ...
```

`register_decisions_api_router(app)` 仅做 `app.include_router(router)`。注意三件套装饰器：`validate_json_request`（强制 JSON body）、`with_cancellation`（客户端断连传播 `CancelledError`）、`load_aware_call`（过载保护，见[之四](./api-server-04-批处理与扩展.md)）。

### 2.3 `question_types.py` —— 问题类型系统

三种注册的问题类型，每种把请求的 `criteria` 转成**带标签的选项**，并定义如何把标签概率组装成答案：

| 类型 | `name` | 标签集 | 语义 | 答案组装 |
|---|---|---|---|---|
| `ChoiceQuestion` | `choice` | `A`–`Z` | 多选一 | `argmax` 选项 + 全选项概率 + `confidence = p_top × label_mass` |
| `NoulQuestion` | `noul` | `("yes","no")` | 是/否 | `noul = p_yes` + yes/no 概率 + confidence |
| `ScoreQuestion` | `score` | `0`–`9` | 有序量表 | `score = Σ i·p_i`（期望分） + 逐级概率 + confidence |

关键约定：**每个标签必须在该 prompt 后恰好是一个独立 token**（`reply_label_ids()` 校验，失败抛 `StructuredDecisionError`）。否则"读标签 token 概率"就无意义。`label_mass` 是标签在全词表上的总概率——低 `label_mass` 表示模型把概率花在了非标签 token 上，答案不可信，故 `confidence` 要乘上它。

注册机制：`@register_question_type` 把类实例化进 `QUESTION_TYPES` 字典；`build_question(qid, type_name, instructions, criteria, max_options, labeled)` 是工厂函数，做选项数上限、重名、类型校验。

### 2.4 `adapters.py` —— 内外模型转换

把 `/v1/decisions` 的 pydantic 问题转成策略层使用的内部 `Question`：

- `make_read_question(i, question, max_options, labeled=True)`：`PredicateQuestion`（OpenAI 的"是/否"）映射成内部 `noul`（yes→no）；`ChoiceQuestion`/`ScoreQuestion` 映射成内部 `choice`/`score`；同时校验选项数 ≤ `min(max_options, label_set)`。
- `input_text(input)`：字符串或消息数组 → 单一文本 state。
- `make_answer(question, probs, label_mass)`：策略层概率数组 → `PredicateAnswer`/`ChoiceAnswer`/`ScoreAnswer`。

### 2.5 `state.py` —— 启动期状态初始化

`init_decisions_state(engine_client, state, request_logger, supported_tasks)`：
1. `select_read_strategy(model_config, supported_tasks)` 选策略；选不到（架构不在注册表）抛 `ValueError` → 返回 `None`。
2. 构造策略实例（`ReadContext`）；构造失败（如需要 fast tokenizer 而没有）记 warning 并返回 `None`——端点随后回 501。
3. 若 `strategy.task == "generate"`，挂 `state.openai_serving_decisions = OpenAIServingDecisions(...)`。
4. 返回 `strategy`，供 `/v1/systemone` 复用。

> **双重职责**：它既选策略，又挂 OpenAI 风格 handler；返回的 `strategy` 又被 `init_structured_decisions_state` 用来挂 systemone handler。所以两条路径共享**同一个 strategy 实例**，这是"两套端点、一个内核"的接线点。

### 2.6 `serving.py` —— 端点服务类

`BaseServingDecisions(BaseServing)` 持有 `models`、`strategy`、`limits`（`strategy.limits()`）。

`OpenAIServingDecisions.create_decisions(request, raw_request)` 时序：

1. `_check_model()` 校验模型名；
2. `request_id = f"decision-{base_request_id}"`；
3. 校验问题数 ≤ `limits.max_questions`；
4. `make_read_question(...)` 列表推导完成全部入参转换；
5. `_read_kwargs(request.read_kwargs)` → `strategy.check_read_kwargs()` 校验后透传；
6. `_maybe_get_adapters()` 处理 LoRA；
7. `_admit(questions, request.joint)`：若 `joint=True` 但策略不支持联合读取则报错；否则 `engine.check_admission(num_requests(questions, joint=joint))` 并发准入；
8. `input_text()` 展平 state；
9. `read_fn = strategy.read_joint if joint else strategy.read`，**进入策略层（核心调用）**；
10. `make_answer()` 组装 `DecisionResponse`，汇总 token 用量；
11. 捕获 `StructuredDecisionError` → 错误响应；`CancelledError` → 客户端断连响应。

---

## 3. 策略层：`strategies.py`（决策 API 最核心的文件）

### 3.1 基础数据结构

| 类 | 职责 |
|---|---|
| `ReadContext` | 策略运行上下文：`engine_client`、`online_renderer`（上游）/ 加 `chat_template`、默认模板参数（MOMA 补丁） |
| `DecisionLimits` | 容量约束：`max_questions`、`max_options`、`labeled`（是否按标签 token 打分） |
| `QuestionRead` | 一次读取结果：`probs`、`label_mass`、`argmax_is_label`、`input_tokens`、`output_tokens`、`cached_tokens`、`cache_write_tokens` |
| `ReadPromptRequest` | 一次读取的 chat 选项；强制 `enable_thinking=False`、`add_generation_prompt=True`、`max_output_tokens=1` |

### 3.2 `ReadStrategy` 抽象基类

所有策略继承 `ReadStrategy`，必须实现 `limits()` 与 `read()`；默认 `num_requests(questions)` = 每问题一个引擎请求。`read(questions, instructions, state, *, request_id, chat_template_kwargs, lora_request, priority, cache_salt, trace_headers, media, ...)` 返回 `list[QuestionRead]`（一题一个，按序）。

### 3.3 策略注册表 `READ_STRATEGIES` 与 `select_read_strategy`

上游 `main` 注册表（按模型架构选策略）：

| 架构 | 策略类 | task | 特征 |
|---|---|---|---|
| `Qwen3ForCausalLM` / `Qwen3_5ForConditionalGeneration` / `Qwen3_5MoeForConditionalGeneration` | `NextTokenStrategy` | generate | 每问题一个 `max_tokens=1` label read，靠前缀缓存共享 state |
| `Gemma4ForCausalLM` / `Gemma4ForConditionalGeneration` / `Gemma4UnifiedForConditionalGeneration` | `NextTokenStrategy` | generate | 同上 |
| `Gemma4ForSlotDecision` / `Qwen3_5ForSlotDecision` | `SlotLMStrategy` | generate | slot 决策模型 |
| `DiffusionGemmaForBlockDiffusion` | `DiffusionGemmaCanvasStrategy` | generate | 去噪画布只读一步；**唯一支持 `joint` 联合读取** |
| `Lfm2VlForConditionalGeneration` | `LiquidStrategy` | generate | Liquid d1，含图，自定义 Yes/No 与 A-Z 编码 |
| `ClefOmniForJointSchema` | `JointSchemaStrategy` | token_classify | **整请求一次 pooling read**，schema span 驱动，`num_requests=1`，支持图/音/视频 |
| `ClefFlashForJointSchema` | `ClefFlashStrategy` | token_classify | 继承 JointSchema，换 Qwen3.5 视觉处理 |
| `D3ForSequenceClassification` | `D3Strategy` | classify | Decision 3.0 code-readout，末 token 给所有 code 打分 |
| `NemotronForDecision` | `NemotronDecisionStrategy` | classify | Nemotron 决策模型 |

`select_read_strategy(model_config, supported_tasks)` 做三道校验，任一失败抛 `ValueError`（端点随之关闭、回 501）：
1. 架构在 `READ_STRATEGIES` 里；
2. `strategy.task` 被引擎 `supported_tasks` 支持；
3. `generate` 类还要求 `--logprobs-mode raw_logprobs` 或 `processed_logprobs`（否则拿不到标签概率）。

**模型架构在这条链路里到底起什么作用？** 它不只是配置里的一个名字，而是整个决策 API 的分发依据，具体承担五个角色：

1. **策略分发的唯一 key**：`select_read_strategy` 拿 `model_config.architectures` 去查 `READ_STRATEGIES`。查不到就抛 `ValueError` → `init_decisions_state` 返回 `None` → 两个 handler 都为 `None` → 端点存在但运行时回 501（见 §5）。这就是"同一套路由代码，换个模型就表现不同"的根因。
2. **决定引擎走哪条路径**：注册表的每个策略类都带 `task`。`generate` 策略走 `engine_client.generate()` + `SamplingParams`（需要 Sampler、logprobs 模式）；`classify`/`token_classify` 策略走 `engine_client.encode()` + `PoolingParams`（需要 `--runner pooling`，模型自带 pooler/决策头，不初始化 Sampler）。架构不认识时，连引擎需要哪些组件都无从决定。
3. **决定运行期容量约束**：策略的 `limits()` 给出 `max_questions`/`max_options`/`labeled`——例如标签读取类受 A–Z 单 token 标签数限制，而 MOMA pointer 类 `labeled=False`、候选上限可到 255（见 §6）。构造期的探针校验（标签必须是单 token、sentinel 模板探针）也由架构配套的 tokenizer 与 chat template 决定。
4. **三处名字必须严格一致**：HF `config.json` 里的 `architectures` ↔ `model_executor/models/registry.py` 的模型注册名 ↔ `READ_STRATEGIES` 的 key。MOMA 的 `DecisionForSequenceClassification` 正是在三处用同一个字符串，才把 HTTP 层策略与模型层 `decision_pointer.py` 接起来（见 §6.5）；任何一处对不上，决策端点都会关闭。
5. **决定权重结构**：`classify` 类架构的模型定义内嵌 `DecisionPooler`/决策头（如 `SparseDecisionMoE` + `DynamicPointerHead`），骨干权重与头权重物理分离、分别加载；纯 CausalLM 架构则没有任何决策头，只能走生成式标签读取。

### 3.4 两类读取范式

**生成式标签读取（`NextTokenStrategy` 系）**：
1. 用 `apply_chat_template` 探针算出"generation prompt 的尾巴" `self.tail` 与每个标签在该位置的单 token id `self.label_ids`（启动期一次性，`reply_label_ids`/`type_label_ids`）；
2. 每个问题渲染成 `{state}\n\n{question}` 的 user turn，套同一 chat template；
3. `SamplingParams(max_tokens=1, temperature=0, logprob_token_ids=<标签 id>)`，只取标签 token 的 logprob；
4. `label_softmax` 归一化成答案概率；`label_mass = Σ exp(lp)`（标签在全词表的总概率）。
5. 多问题共享 state 前缀，靠前缀缓存只 prefill 一次。

**池化式位置读取（`JointSchemaStrategy` / `D3Strategy` / `DecisionPointerStrategy` 系）**：
1. 把整段结构化 prompt（state + 问题 + 候选行）按模型训练布局拼好并 tokenize；
2. 记录每个候选（及决策锚点）对应的 **token 位置**；
3. `PoolingParams(task=..., use_activation=False, extra_kwargs={"decision": {...位置...}})` 走 `engine_client.encode(...)`；
4. 模型骨干 prefill 后，**决策头**在那些位置取 hidden state 打分，返回每个候选的 raw logit；
5. 策略层除以 `temperature` 后 `label_softmax` 得到概率。

> `use_activation=False` 是关键：引擎返回 raw logits 而非 softmax，让策略层自己控制 temperature 与归一化。

---

## 4. Jev 风格主入口：`generate/structured_decisions/`

`/v1/systemone` 在这一层（对标 Jev 的 System One API）。它是**薄包装**，不含独立业务逻辑，继承复用 §2 的共享内核，只换请求 schema 与 URL。

| 文件 | 符号 | 说明 |
|---|---|---|
| `protocol.py` | `QuestionSpec`、`StructuredDecisionRequest`、`StructuredDecisionResponse`、`DecisionUsage`、`QuestionDiagnostics`、`JointCanvas`/`JointDiagnostics` | systemone 契约，字段更偏诊断：`state`（任意文本/JSON）、`questions` 是 `dict[str, QuestionSpec]`（按 id 取，保持顺序）、`instructions`、`images/audio/videos`、`joint`、`read_kwargs` |
| `serving.py` | `parse_questions()` | 把 systemone schema 转成共享内核的 `Question`（校验问题数、未知字段） |
| | `ServingStructuredDecisions(BaseServingDecisions)` | 继承基类，覆写 `_media()`（提取图/音/视频字段并校验模型是否支持该模态）与 `create_decision()` |
| `api_router.py` | `create_structured_decision()`（`@router.post("/v1/systemone")`）、`structured_decisions(request)` 依赖、`register_structured_decisions_api_router(app)`、`init_structured_decisions_state()` | 挂路由 + 启动期 state 初始化 |

`create_decision` 与 `create_decisions` 的关键差异：
- systemone 的 `questions` 是 **dict**（按 id 取、保持插入顺序），OpenAI 风格是 **list**；
- systemone 支持 **多模态**（`images/audio/videos`），OpenAI 风格 `DecisionInputMessage.reject_images` 明确拒绝图片；
- systemone 多了 `validate_chat_template()`、`render_state()`、`_log_inputs()` 显式日志，以及 `joint` 联合读取的 `JointCanvas`/`JointDiagnostics` 诊断（记录每题在画布中的位置）；
- MOMA 补丁在 `api_router.py` 额外加了 `[SYSTEMONE] INPUT/OUTPUT` 的 `logger.info`，便于线上追踪主入口流量。

### 目录与端点的非对称关系（容易看错）

核心策略代码（`strategies.py`、`question_types.py`）放在 `openai/decisions/`，而主入口端点在 `generate/structured_decisions/`。**维护要点**：改策略逻辑只需改 `openai/decisions/strategies.py`，两套端点同时生效；但两个 `protocol.py` 的字段差异要同步评估。

---

## 5. 启动期接线：路由挂载 vs state 初始化

这两条路径在启动期各自独立完成，**互不调用**：

**① 路由挂载** —— `launchers/api_server/routers.py:register_api_routers(args, app, supported_tasks, model_config)`（lines 28-38）：

```python
# 无条件挂载两个决策端点（无论模型架构是什么）
from vllm.entrypoints.generate.structured_decisions.api_router import (
    register_structured_decisions_api_router,
)
register_structured_decisions_api_router(app)        # /v1/systemone

from vllm.entrypoints.openai.decisions.api_router import (
    register_decisions_api_router,
)
register_decisions_api_router(app)                   # /v1/decisions
```

**② state 初始化** —— `app_state.py:init_app_state(...)`（lines 169-178）：

```python
# 无条件调用 init_structured_decisions_state（不在 if task in supported_tasks 分支里）
from vllm.entrypoints.generate.structured_decisions.api_router import (
    init_structured_decisions_state,
)
init_structured_decisions_state(engine_client, state, request_logger, supported_tasks)
```

`init_structured_decisions_state` 内部调用链：

```text
init_structured_decisions_state(...)
  → init_decisions_state(...)  # §2.5 /tmp/up_state.py:16-45
       ├─ select_read_strategy() → 失败抛 ValueError → 返回 None
       ├─ 构造 strategy(ReadContext) → 失败记 warning → 返回 None
       └─ 若 strategy.task == "generate":
            state.openai_serving_decisions = OpenAIServingDecisions(...)
       └─ 返回 strategy（无论 success/failure）
  → 若 strategy 非 None:
       state.serving_structured_decisions = ServingStructuredDecisions(...)
```

结果：

| 阶段 | 行为 | 失败处理 |
|---|---|---|
| 路由挂载 | 两条 `include_router()` 永远执行 | —— |
| `init_structured_decisions_state` | 永远调用，但内部可能返回 `None` | 架构不在注册表 / strategy 构造失败 → `None` |
| handler 属性 | `state.openai_serving_decisions` / `state.serving_structured_decisions` | handler 为 `None` 时，端点回 **501 NotImplemented** |

> **为什么这样设计**：路由与初始化分离，让端点**优雅降级**——模型架构不支持决策 API 时不是启动失败，而是运行时回 501。`init_structured_decisions_state` 不在 task-gated 分支里（对比 `init_generate_state` / `init_pooling_state` 是 task-gated），因此无论 `supported_tasks` 含什么都会执行，失败时静默返回 `None`。

---

## 6. MOMA 27B 补丁：`DecisionPointerStrategy`（本地扩展）

> 以下基于 MOMA 镜像 `jiutian-moma:1113`（`v0.32.1rc1.dev27`）的补丁，**不在上游 main**。上游的等价物是 `NemotronDecisionStrategy` + `NemotronDecisionPrompt`，实现思路不同。若你用的是上游主线，可跳过本节。

MOMA 的 `DecisionForSequenceClassification`（Qwen3.5-27B 骨干 + 94MB 的 SparseDecisionMoE-pointer 读出头）走 `DecisionPointerStrategy`，`task="classify"`，`labeled=False`（候选数不再受 A–Z 标签数限制，最多 255）。

### 6.1 初始化

1. 读 `hf_config.decision_config`，校验 `prompt_layout == "chat"`，取出 `system_prompt`、`max_length`、`temperature`、候选 `codes`；
2. 要求 fast tokenizer（要用 `offset_mapping` 做字符→token 对齐）；
3. **sentinel 探针**：用固定字符串 `DECISION_PAYLOAD_5dd47d32` 跑一遍 chat template，断言它恰好出现一次，再拆成 `before_text`/`after_text`——保证模板原样包裹 user payload，候选位置才可对齐；
4. **读合并开关** `MOMA_DECISION_POINTER_MERGE`（空/0=关闭逐题；正整数 N=每组 N 题；其他非空=全合并）。

### 6.2 单问题编码 `_encode(state, instruction, candidates)`

1. `escape_controls()` 把 state/instruction/候选里的特殊 token 拼写转义（防角色注入）；
2. 按训练布局拼 payload：`State:\n{instruction}\n\n用户请求: {state}\n\nOptions:\n` + 逐行 `A: xxx` + CLOSING_LINE；
3. 套 chat template，断言结果 == `before + payload + after`；
4. tokenizer 带 `return_offsets_mapping=True` 编码；
5. 对每个候选行末字符，在 offset_mapping 里反查覆盖它的 token 下标，得到**候选位置数组**；
6. 装进 `PoolingParams.extra_kwargs["decision"]`（单问题格式）：

```python
{
    "decision_position": -1,                # prompt 末 token（决策锚点）
    "candidate_positions": [-12, -8],       # 相对 prompt 末尾的负索引
}
# min_recompute_suffix_tokens = len(ids) - min(positions) = 12
```

pooler 在骨干 prefill 后，取倒数第 12、倒数第 8 个 token 的 hidden state 喂给 pointer head 打分。

### 6.3 合并编码 `_encode_merged(state, questions)`

把多个问题塞进**一个 prompt**：首题保留完整 State 段，后续问题以新 user turn 携带独立 `Question:/Options:` 块，每块以 `after_text`（`<|im_end|>\n<|im_start|>assistant\n`）收尾充当决策锚点前缀。返回 `(ids, groups)`，`groups` 是每题的 `(decision_position, candidate_positions)`。

**分桶**（`_read_merged`）：按 `q.id` 的 `.` 前缀分 family（如 `web.search.*`），同族同桶、异族只把零散单例打包；超 `merge_group` 的桶切片；`asyncio.gather` 并发跑各桶。依据注释：2b 模型实测跨 family 混批会让脆弱问题概率漂移最多 0.47（可翻转 argmax），同族合并则在噪声内。

合并路径的 `min_recompute_suffix_tokens = len(ids) - min(全部题的全部位置)`，比单问题逐题路径更大、更保守——要保证**所有题的所有候选位置**都落在重算区间内。

### 6.4 引擎缓存补丁 decisionfix（B1–B3）

决策头读 prompt **固定端相对位置**的 hidden state。前缀缓存命中时，命中区间的 token 不重算、没有 hidden 产出，pooler 会拿到截断的 hidden buffer，位置越界或读到错位置。三处修改接力封顶命中长度：

| 编号 | 文件 | 改动 | 角色 |
|---|---|---|---|
| B1 | `pooling_params.py` | `PoolingParams` 新增 `min_recompute_suffix_tokens: int \| None = None` | 参数入口 |
| B2 | `v1/request.py` | Request 构造时复制该值到 `self.min_recompute_suffix_tokens`（pooling 请求才有） | 跨层透传 |
| B3 | `v1/core/kv_cache_manager.py` | 命中长度封顶：`max_cache_hit_length = min(原值, num_tokens - min_recompute_suffix_tokens)` | 真正生效 |

效果：无论缓存命中多少，最后 `min_recompute_suffix_tokens` 个 token 一定重新前向，决策位置永远落在重算区间内。**取值由策略层决定**：候选越靠近 prompt 开头，这个值越大、重算越接近全句——缓存收益随之下降，是正确性的必要代价。

### 6.5 模型层 `decision_pointer.py`

```text
DecisionForSequenceClassification（注册名，继承 Qwen3.5 骨干）
 └─ self.pooler: DecisionPooler(Pooler)
      ├─ self.pooling = AllPool()
      └─ self.head: DecisionHead
           ├─ self.moe: SparseDecisionMoE | None       # 4 专家，逐专家 Python 循环
           └─ self.pointer: DynamicPointerHead         # query/key 打分，einsum("bd,bkd->bk")
```

- `parse_decision_positions(extra_kwargs)`：支持合并格式（`questions` 列表）与单问题格式（字典），统一返回位置三元组；字段缺失静默返回 `None`（profiling dummy 等无位置请求也走这里）。
- `DecisionPooler.forward`：`AllPool` 取 token 级 hidden → 逐请求解析位置、负索引换算并校验越界 → `self.head.float()` 幂等恢复 fp32（对齐训练 `_keep_in_fp32_modules_strict`）→ `DecisionHead` 出 logits → `use_activation is not False` 时 softmax（MOMA 显式传 `False`，softmax 留在策略层配合 temperature）。
- 权重加载：`secondary_weights` 从同模型目录的 `decision_head.safetensors` 加载，骨干权重与头权重物理分离。
- 注册：`registry.py` 里 `"DecisionForSequenceClassification": ("decision_pointer", "DecisionForSequenceClassification")`——架构名与 `READ_STRATEGIES` 的 key 严格一致，是连接 HTTP 层与模型层的纽带。

---

## 7. 请求/响应示例

### 7.1 `/v1/systemone`（多模态 choice 题）

```bash
curl -sX POST http://localhost:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moma-decision-27b",
    "state": "用户A申请退款，订单已签收7天，商品无损坏",
    "instructions": "依据售后政策判断处理方式",
    "questions": {
      "refund.approve": {
        "type": "choice",
        "instructions": "是否同意退款？",
        "criteria": {"同意": "符合7天无理由", "拒绝": "超期或损坏", "人工": "边界情况"}
      },
      "risk.flag": {
        "type": "noul",
        "instructions": "是否存在欺诈风险？",
        "criteria": {"true": "行为异常", "false": "正常"}
      }
    },
    "cache_salt": "user-42-random-43chars-base64"
  }'
```

响应（`object: "structured_decision"`）：

```json
{
  "id": "decision-<uuid>",
  "object": "structured_decision",
  "model": "moma-decision-27b",
  "answers": {
    "refund.approve": {"type": "choice", "choice": "同意", "probabilities": {...}, "confidence": 0.91},
    "risk.flag": {"type": "noul", "noul": 0.12, "probabilities": {"yes": 0.12, "no": 0.88}, "confidence": 0.88}
  },
  "usage": {"input_tokens": 312, "output_tokens": 0},
  "diagnostics": {
    "refund.approve": {"label_mass": 0.97, "argmax_is_label": true},
    "risk.flag": {"label_mass": 0.95, "argmax_is_label": true}
  }
}
```

### 7.2 `/v1/decisions`（OpenAI 风格 predicate/choice/score）

```bash
curl -sX POST http://localhost:8000/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "moma-decision-27b",
    "input": "这部电影节奏拖沓，但演技出色",
    "questions": [
      {"type": "predicate", "instructions": "值得推荐吗？", "name": "recommend"},
      {"type": "choice", "instructions": "整体评分？",
       "choices": [{"value": "差评","description":""},{"value": "中评","description":""},{"value": "好评","description":""}]},
      {"type": "score", "instructions": "演技打分（0-2）",
       "levels": [{"label":"0"},{"label":"1"},{"label":"2"}]}
    ]
  }'
```

响应（`answers` 是 list，每项带 `type`/`name`/概率/`confidence`）。

---

## 8. 关键配置与环境变量速查

| 项 | 位置 | 取值 | 含义 |
|---|---|---|---|
| `--logprobs-mode` | 启动参数 | `raw_logprobs` / `processed_logprobs` | generate 类策略必需，否则 `/v1/systemone`、`/v1/decisions` 关闭回 501 |
| `--runner pooling` | 启动参数 | — | classify/token_classify 类策略需要，引擎走 pooling 不初始化 Sampler |
| `cache_salt` | 请求字段 | 随机字符串 | 多租户前缀缓存隔离（两套端点都支持） |
| `use_activation` | `PoolingParams` | `False` | MOMA 固定 `False`，raw logits 返回，softmax 移到策略层 |
| `joint` | 请求字段 | `true` | 联合读取，**仅 DiffusionGemma 支持**；其他模型传 `true` 报错 |
| `MOMA_DECISION_POINTER_MERGE` | 环境变量 | 空/0=逐题；`N`=每组 N 题；其他非空=全合并 | MOMA 补丁的合并读开关与分组大小（上游主线无此项） |
| `min_recompute_suffix_tokens` | `PoolingParams` | 策略层计算 | decisionfix 封顶前缀缓存命中长度，保证决策位置落在重算区间（MOMA B1-B3） |

---

## 9. 与生成类端点的关系

- **复用同一渲染器**：`online_renderer.preprocess_chat()` / `apply_chat_template` 渲染 prompt，与 Chat Completions（见[之三](./api-server-03-openai-接口.md)）共用基础设施。
- **复用同一引擎**：`engine_client.generate(...)`（生成式）或 `engine_client.encode(...)`（池化式）进入[之二](./api-server-02-请求流水线.md)的请求流水线，享受前缀缓存、DP rank、trace headers、LoRA、过载保护等公共能力。
- **不复用流式**：决策端点**不支持流式**（没有 SSE/`[DONE]`），因为读出是一次性的，不存在 token 增量。
- **不复用 SamplingParams 的采样**：生成式策略只用 `logprob_token_ids` 取概率，`temperature=0`、`max_tokens=1`；池化式策略完全用 `PoolingParams`。

---

## 小结

1. **两个并列入口、一个共享内核**：`/v1/systemone`（Jev 风格，`generate/structured_decisions/`）与 `/v1/decisions`（OpenAI 风格，`openai/decisions/`）都继承 `BaseServingDecisions`，最终调用同一个 `strategy.read()`。
2. **核心是"读出"而非"生成"**：渲染一段 state + 问题 + 带标签选项的 prompt，取标签 token 或候选位置的概率，归一化成答案；没有自回归解码。
3. **策略按模型架构选择**：`READ_STRATEGIES` 注册表 + `select_read_strategy`，分生成式（logprob）与池化式（决策头位置打分）两范式；架构不支持则端点优雅降级为 501。
4. **三种问题类型**：choice（多选一）、noul（是/否）、score（有序量表），每种把 criteria 转成带标签选项并定义答案组装；标签必须是单 token。
5. **启动期两条独立路径**：`register_api_routers` 挂路由、`init_app_state` 建 handler（无条件调用），handler 为 `None` 则回 501。
6. **MOMA 27B 补丁**：`DecisionPointerStrategy` 用 MoE-pointer 在候选 token 位置打分，`MOMA_DECISION_POINTER_MERGE` 支持合并读、family 分桶；decisionfix B1-B3 封顶前缀缓存命中长度，保证决策位置落在重算区间。
7. **与生成类端点共享渲染器与引擎，但不复用流式与采样**。

---

上一篇 [API Server 之五：配置与部署](./api-server-05-配置与部署.md) 汇总 CLI 参数、SSL/鉴权中间件、日志与指标、Uvicorn 部署选项。

本篇为 API Server 系列的补充，介绍 v0.32.1rc1+ 新增的决策接口。本仓库（0.21.0）不含相关代码，如需运行请使用 v0.32.1rc1 及以上版本。
