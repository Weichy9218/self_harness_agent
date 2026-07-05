# Agent 技术设计文档

> 本文是 `self_harness_agent` 的 agent 架构技术分解。目标读者：需要理解系统骨架、
> 添加新游戏/新 harness、或设计 SFT 数据流的研究者。范式/科学问题见 [`metax_design.md`](metax_design.md)，
> sokoban 细节见 [`sokoban.md`](sokoban.md)，怎么跑见 [`run.md`](run.md)，训练迁移调研见 [`reference.md`](reference.md)。
>
> **最后更新：2026-07-06（Phase A scaffold 修复后：think-strip + notes 通道 + Edit B + LoopConfig）。**

---

## 0. 四个核心组件

```
┌──────────────────────────────────────────────────────────┐
│  Game               游戏环境（纯事实，无 solver）         │
│  Harness            可换脚手架（观测格式 + 工具 + 镜子）  │
│  Agent Loop         多轮对话主控循环（LoopConfig 驱动）   │
│  Model              语言模型客户端（或测试桩）            │
└──────────────────────────────────────────────────────────┘
```

接口依赖方向：Agent Loop → Harness + Game + Model。三者互不感知对方。**任务差异落在 Game + Harness + LoopConfig，
loop 本身完全 game/harness 无关。**

---

## 1. Game 接口（`games/api.py`）

`Game` 是一个薄、纯事实的环境抽象。它只能告诉你"世界是什么状态"和"某个动作会导致什么后果"，
**永远不会告诉你该做什么**。

```python
class Game(ABC):
    name: str
    action_space: list[str]    # 静态完整词表

    def reset(seed) -> Observation       # 确定性初始化
    def legal_actions(obs) -> list[str]  # 当前合法子集
    def step(action) -> StepResult       # 推进活动状态
    def simulate(obs, action) -> Observation  # 纯前向（不改活动状态）
    def is_terminal(obs) -> bool
    def render_text(obs) -> str          # 可读文本，只含事实
    def current_observation() -> Observation
```

**Observation** 的 `state` 字段是 JSON 可序列化结构（dict/list），直接入轨迹。
`legal_actions` 是当前可执行子集，可能等于 `action_space`（Wordle / Sokoban 都返回全集，合法性由 env 内部判）。

**simulate 的合约**：纯函数，不改活动状态，只返回假设后果。对 Sokoban，`simulate(obs,"up")` 返回"如果推上"的下一格状态；
对 Wordle，simulate 依赖秘密词——因此**任何 harness 都不应把 Wordle 的 simulate 暴露为工具**（等价 oracle 泄漏）。

**StepResult.info**：Sokoban 的 `step()` 现在返回 `{"solved", "level"}`（`level` = `seed % len(LEVELS)`，共 6 关，
供下游按真难度分组，避免再靠 seed 反推）。

**禁止**：`test_envs.py` 的 AST 扫描拒绝 env 文件出现 `solve/solver/plan/planner/bfs/heuristic/search/oracle/teacher/
recommend/best/optimal` 等函数名。

---

## 2. Harness 接口（`harness/base.py`）

Harness 是"可换脚手架"：控制模型看到什么、能调什么工具、在什么条件下反射事实。

```python
class Harness(ABC):
    harness_id: str
    exposes_legal_actions: bool

    def build_messages(game, obs, history, assist) -> list[dict]
    def assist(game, obs, history, signals) -> AssistDecision
    def available_tools(game, obs) -> list[ToolSpec]
    def call_tool(name, args, game, obs) -> str
    def parse_action(raw, obs, action_space) -> ParsedAction   # parse-only，永不替代
    def extract_notes(raw) -> str | None                        # 提取模型 <notes>
    def repair_note(parsed_action, game, obs) -> str
    def injected_texts(game, obs, history, assist) -> list[str] # 泄漏审计面
```

### 2.1 四条军规

1. **只给事实，不给建议**。`build_messages` 可格式化棋盘、列合法动作、呈现历史；**不得**注入推荐/最优/排序动作、
   规划结果、oracle。`leak_audit` 扫 `injected_texts` 里的违禁词。
2. **parse-only，永不替代**。`parse_action` 只提取模型**自己写的**动作 token；提取不到返回 `action=None`，由 loop 终止。
   Loop 绝不替模型选"合法默认动作"。
3. **`injected_texts` 只含 harness 自己写的文字**。模型回注的 `<notes>`、历史 assistant 轮必须**排除**——否则泄漏审计
   会对模型自己的措辞误报。h1/h2/h3 均 override `injected_texts`，把回注的 `<notes>` 排除在外。
4. **`assist` 决定一次，记录一次**。Loop 每步调一次 `harness.assist()`，结果传给 `build_messages`/`injected_texts` 并入
   `StepRecord`。Harness 不持有状态。

### 2.2 动作解析（`_extract_action`，Edit B 后）

两条路径，都只取**模型自己写的** token（解析 `</think>` 之后的答案）：
1. 显式 `Action: <word>`（取最后一个匹配）；
2. 末行是裸动作 token。

**均失败 → `action=None, source="invalid"`**（Edit B：删掉了旧的"从散文捞方向词"prose-salvage 分支——它在模型没写动作时
替模型捏造动作，破坏非替代不变量，是两个游戏 ~54% 伪动作的来源）。`ParsedAction.source ∈ {model, parse_repair(legacy), invalid}`；
**`parse_repair` 现在不再产生**，仅出现在 Edit B 之前的历史数据里（`leak_audit`/`metrics` 仍接受它以便重审旧数据）。

> 输出协议目前是 `Action: <action>` + `<notes>...</notes>`。迁移到 RAGEN 训练时会统一到结构化 `<think>/<answer>`（见 §10）。

### 2.3 当前 Harness 档位

| ID   | 游戏    | 角色                                                        |
|------|---------|------------------------------------------------------------|
| h1   | Sokoban | 事实基线（π₀）：棋盘 + 坐标 + 合法动作 + 历史（通用规则在此）|
| h2   | Sokoban | **Oracle 作弊负例**（BFS solver 注入 `Recommended action`，leak 标红→不可训）——definitive，非 notes-rail |
| h3   | Sokoban | 元认知镜子（死锁/循环触发，稀疏、去重）。**现文本仍带方法漂移，Phase C 收敛为纯自身状态镜子** |
| h3r  | Sokoban | h3 的 yoked 消融（同触发时机 + 通用非诊断文本）             |
| wh1  | Wordle  | 事实基线（π₀）。**已去词表 dump**（避免枚举，见 §9）；wordle 整体待重设计，暂停跑 |

**共享输出协议**（`_OUTPUT_PROTOCOL` in `h1.py`）：效率提示（"别循环思考、在预算内 commit"）+ `Action:` 格式 + `<notes>` 约定。
**静态、arm-invariant**（h1/h2/h3 同款）→ 不差异化臂，不构成镜子，不能解释任何 h3-vs-h1 差异。

---

## 3. 每轮三阶段：Think → Tool → Act

```
用户消息（harness 构建：棋盘事实 + 可选镜子 hint + 模型上一轮回注的 <notes>）
         │
         ▼
  Phase 1: Think   model.generate() → raw（含 <think>…</think>）
  Phase 2: Tool    若 "Tool: name(args)"：执行 → 结果追加为 user 轮 → 再 generate（≤ max_tool_rounds）
  Phase 3: Act     parse_action(raw) → 动作 token
         │
         ├── 解析成功 → game.step → 新观测
         └── 解析失败 → reprompt（≤ max_reprompts，只修格式）→ 仍失败 → 终止 unresolved_action
```

Sokoban 的 h1/h2/h3/h3r 均不暴露工具 → 走 Think→Act 快速路径，`tool_calls` 恒空（正确行为）。

---

## 4. 多轮对话管理（`agent_loop.py`）

### 4.1 对话结构与 think-strip（Phase A 关键）

```
conversation = [system, user₁, assistant₁, user₂, assistant₂, ...]
```

- **系统消息**：首步由 `harness.build_messages()` 返回，loop 只追加一次。
- **每步 user 消息**：`_latest_user_message(built)` 取最后一条 role=="user"，追加到尾。
- **每步 assistant 消息**：`model.generate()` 的返回值——但**先剥 think 再存**（`_carry_content`）。

**think-strip（`_strip_think`）**：这个 reasoning 模型每轮输出 `推理…</think>答案`（chat template 吃掉了开 `<think>`，
只剩闭 tag）。`_strip_think` 按**最后一个 `</think>` 切**，只把答案（`Action:` + `<notes>`）存入 `conversation`；
**完整 raw（含 think）仍存进 `StepRecord.raw_output`**（训练数据不丢）。截断（无 `</think>`）→ 剥成空 → 存占位符。
理由：不剥的话 8192 token 每轮 ~18k 字符会挤爆 40k context、且模型照自己啰嗦的历史继续啰嗦（实测剥后 `</think>` 闭合
0.80→0.96）。这是 reasoning 模型多轮的标准做法。

### 4.2 notes 自述通道（Phase A：从死代码接通）

跨轮记忆**不靠 think**（已剥），靠模型自己写的紧凑 `<notes>`：
- 每轮 `harness.extract_notes(raw)` 提取 `<notes>…</notes>`；loop 维护 `carried_notes`（模型没写则保留上一次的）；
- 存进 `history[-1]["notes"]` 与 `StepRecord.notes`；
- 下一轮 harness `build_messages` 经 `_carried_notes_line` 把它回注到 user 轮**开头**，作为"你上一轮的记忆"；
- 因为是**模型自有 token**，harness 的 `injected_texts` override 把它**排除**出泄漏审计面（军规 3）。

> 旧代码里这条通道是死的（`history` 恒 `notes=None`、`extract_notes` 从没被调用）。Phase A 接通。

### 4.3 LoopConfig（把预算/策略从 loop 里抽出）

```python
@dataclass
class LoopConfig:
    ctx_char_budget: int = 40_000
    keep_recent_turns: int = 8      # 保留最近 N 轮（剥 think 后每轮才几百字符）
    max_tool_rounds: int = 4
    max_reprompts: int = 2
    strip_think: bool = True
    carry_notes: bool = True
```

`run_episode(game, harness, model, seed, max_steps, cfg)`；`run_real` 把 cfg 写进 `run_meta.json`。
`_truncate` = system + 最近 `keep_recent_turns` 轮 + char 预算兜底（当前棋盘每轮重呈现，丢旧轮不隐藏活动状态）。
**`--max-tokens` 默认 8192**（这个模型 think 常要 ~800–4000 token；1024/4096 会在 L4/L5 截断，见 `sokoban.md`）。

### 4.4 状态哈希与 StepSignals

`_state_hash(obs)` = `obs.state` 的 SHA1 前 12 位，用于循环检测（`repeat_state`）与 `state_changed`。
`_signals_from_history` 从历史算 `StepSignals`（连续无进度步数、重访、上轮输出长度）传给 `harness.assist()`。全是事实，非建议。

---

## 5. Tool 接口（`harness/base.py`）

```python
@dataclass
class ToolSpec:
    name: str; description: str; arg_hint: str = ""
```

重写 `available_tools()` + `call_tool()` 暴露工具。**默认无工具**（所有现有 Sokoban/Wordle harness）。
**反 oracle 约束**：工具返回文本须过泄漏审计，不得返回推荐/排序/依赖秘密的内容（如 Wordle 的 simulate）。

---

## 6. 非替代不变量

> **Loop 绝对不会替模型选一个合法动作。** 模型 `max_reprompts` 次仍没输出合法动作 → episode 立即终止。

实现保证：`parse_action` 取不到 token 返回 `action=None`；loop 在 `legal_ok=False` 时 `executed_action=None`、
`action_source="invalid"`、`failure_reason="unresolved_action"`、break。`leak_audit` 二次核查：
`all_model_authored` 要求每个 `executed_action != None` 的步 `action_source ∈ {model, parse_repair}`，否则 `eligible_for_rl=False`。
**为什么重要**：被替代的动作不是"模型决策"，用它训 SFT 教错东西。**Edit B 进一步堵死了 prose-salvage 这个隐性替代面。**

---

## 7. 轨迹记录与 SFT 筛选

### 7.1 StepRecord 关键字段（`trace_schema.py`）

| 字段 | 含义 |
|---|---|
| `messages` | 本步决策时的完整对话（assistant 轮已剥 think；含回注的 notes）|
| `injected_texts` | harness 自己写的文字（泄漏审计面，**不含**回注 notes）|
| `raw_output` | 模型最终输出（**含完整 think**，训练用）|
| `parsed_action` / `action_source` / `executed_action` | 动作与来源（model / parse_repair(legacy) / invalid）|
| `notes` | 本步模型写的 `<notes>`（None=没写）|
| `tool_calls` | `[{tool,args,result}]` |
| `harness_triggered` / `trigger_types` / `hint_text` / `hint_chars` | 镜子触发 provenance |
| `state_hash` / `state_changed` | 循环检测 / 真状态改变 |

Trajectory 级：`eligible_for_rl` / `eligible_for_sft` / `leak_hits` / `action_source`(episode 级) / `failure_reason`。

### 7.2 审计与筛选管线

```
run_episode() → Trajectory
  └─ leak_audit.audit_trajectory()  标 eligible_for_*（扫 injected_texts + 校验 model-authored）
      └─ runner/select_trainable.py  三筛（QUALITY 成功不绕圈 / INTERNALIZABLE 小 footprint / HEALTH 少 no-op）
          └─ scripts/metacog_report.py  AER/STR/CR/SCR 觉察指标（词法代理，未来升 LLM-judge）
```

**三筛**（`select_trainable`）：sieve1 成功且 revisit-rate 低；sieve2 intervention_rate + hint_char_ratio 小（内化距离小）；
sieve3 no-op 率低。共享 `<notes>` 是 arm-invariant 基座 I/O、model-authored 内化目标，**不计入 footprint**（无 constant-rail 臂；
旧 memory-h2 constant-rail 逻辑已删）。SFT 正样本 = h3 触发后模型**自生成**的纠错片段（`harness_triggered=True` +
`state_changed=True` + 引用历史状态），非 echo（CR 低）。

---

## 8. 添加新游戏 Checklist

1. `games/<game>.py` 继承 `Game`，实现全部 abstract 方法；`simulate` 纯函数；函数名不含 AST 禁用词。
2. 注册 `games/registry.py`：`_REGISTRY[name]=Cls`、`_DEFAULT_HARNESS[name]="<h1>"`。
3. `harness/h1_<game>.py`（事实基线）：system 说明规则 + 复用 `_OUTPUT_PROTOCOL`；user 含 `Currently legal actions:`；
   override `injected_texts` 排除回注 notes。
4. 注册 `harness/registry.py`。
5. `test_harness_nonsub.py` 的 `CLEAN_PAIRS` 加新对。
6. `pytest -x -q` 全绿。

---

## 9. Wordle（第二载体，暂停）

与 Sokoban 互补：动作**可逆**、失败主因是**不整合反馈**（元认知 A/B 失败而非空间能力）、真进度 = `consistency%`。
`wh1` 已去词表 dump（旧版每轮 dump ~380 词 → 模型枚举、陷重复循环 "SLUPE"×30 → 82% 伪动作）。**但去词表后模型不知合法词→
造词→仍重复循环**：需 scaffold 重设计（`repetition_penalty` 破循环 + 如何传达闭合词表不诱导枚举），修好再谈 wh1 基线与 wh3。
当前**聚焦 sokoban**。

---

## 10. 训练迁移计划（deferred，现在不做，只记录）

调研见 `reference.md`。当前处于**轨迹采集/科学验证**阶段（Phase B/C/D），loop 用本仓库自己的。**到训练阶段**再迁移到
RAGEN（薄 rollout）+ verl（PPO/GRPO），一次性对齐：

**迁移时采纳（别人做得更好）**：
- 结构化 `<think>/<answer>` 输出协议（`action_sep`），弃 `_extract_action` 的 bare-token/prose 解析（脆弱，与 wordle 伪动作旧账同源）。
- 训练用 token+`response_mask` 由 **verl 逐 span 累加**（模型段=1，tool/观测/hint/失败 reprompt 段=0），优于 RAGEN parity mask
  （数 `<|im_start|>` 奇偶，会把废弃/工具轮误标可训）。mask 在 harness→RAGEN 的 memory 适配层按 span 产。
- 训练前跑 `tokenization_sanity_check`（整段 vs 逐轮 diff）；SFT 用 TRL `assistant_only_loss` 并保留其静默失败守卫。
- env 改造成 RAGEN `BaseDiscreteActionEnv`（`info` 补 `action_is_effective/valid/success` + `action_lookup`）；provenance 塞
  RAGEN history → **单份** select_trainable 读 RAGEN jsonl；argparse → hydra YAML；async 单轮 + KV cache（别自研 threadpool）。

**迁移时必须保留（我们的差异化，别在移植中弄丢）**：
- 非替代不变量、逐动作 provenance（`action_source`）、`leak_audit` + `injected_texts` 只扫 harness 文本、
  INTERNALIZABLE 三筛、**notes=模型自有跨轮记忆**、think-strip、`run_meta.json`（git commit/dirty/diff + config）。

**关键坑（reference §5）**：val `group_size=1`；`rollout_filter` 会静默清空 batch 触发早停；env `reset(seed)` 必须决定性；
上下文按轮截断保护 system、`response_length` 与 `max_model_len` 一起调大（token 饥饿源）。
