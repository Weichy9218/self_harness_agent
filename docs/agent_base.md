# Agent 技术设计文档

> 本文是 `self_harness_agent` 的 agent 架构技术分解。目标读者：需要理解系统骨架、
> 添加新游戏/新 harness、或设计 SFT 数据流的研究者。

---

## 0. 四个核心组件

```
┌──────────────────────────────────────────────────────────┐
│  Game               游戏环境                              │
│  Harness            可换脚手架（观测格式 + 工具 + 镜子）  │
│  Agent Loop         多轮对话主控循环                      │
│  Model              语言模型客户端（或测试桩）            │
└──────────────────────────────────────────────────────────┘
```

接口依赖方向：Agent Loop → Harness + Game + Model。三者互不感知对方。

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

**Observation** 的 `state` 字段是 JSON 可序列化的结构（dict/list），直接入轨迹。
`legal_actions` 是当前可执行子集，可能等于 `action_space`（Wordle），也可能更小（Sokoban）。

**simulate 的合约**：纯函数，不改活动状态，只返回假设后果。对于 Sokoban，
`simulate(obs, "up")` 返回"如果推上"的下一格状态，模型可用它做前瞻；
对于 Wordle，`simulate` 返回猜测的反馈——依赖秘密词——因此**任何 harness 都不应
把 Wordle 的 simulate 暴露为工具**（那等价于 oracle 泄漏）。

**禁止**: `test_envs.py` 的 AST 扫描会拒绝 env 文件中出现 `solve/solver/plan/
planner/bfs/heuristic/search/oracle/teacher/recommend/best/optimal` 等函数名。

---

## 2. Harness 接口（`harness/base.py`）

Harness 是"可换脚手架"：控制模型看到什么、能调什么工具、在什么条件下反射事实。

```python
class Harness(ABC):
    harness_id: str
    exposes_legal_actions: bool

    # 核心职责
    def build_messages(game, obs, history, assist) -> list[dict]
    def assist(game, obs, history, signals) -> AssistDecision
    def available_tools(game, obs) -> list[ToolSpec]
    def call_tool(name, args, game, obs) -> str

    # 解析工具（parse-only，永不替代模型）
    def parse_action(raw, obs, action_space) -> ParsedAction
    def extract_notes(raw) -> str | None
    def repair_note(parsed_action, game, obs) -> str

    # 审计面
    def injected_texts(game, obs, history, assist) -> list[str]
```

### 2.1 Harness 的四条军规

1. **只给事实，不给建议**。`build_messages` 可以格式化棋盘、列出合法动作、呈现历史；
   **不得** 注入推荐/最优/排序动作、规划结果、oracle 输出。`leak_audit` 会扫描
   `injected_texts` 里的违禁词。

2. **parse-only，永不替代**。`parse_action` 从模型输出中提取模型**自己写的**动作 token；
   如果提取不到，返回 `action=None`，由 loop 终止 episode。Loop 绝不替模型选一个"合法默认动作"。

3. **`injected_texts` 只包含 harness 自己写的文字**。如果 harness 把模型的 `<notes>` 或
   历史 assistant 回复重新注入 prompt，这些内容必须**排除**在 `injected_texts` 之外——
   否则泄漏审计会对模型自己的措辞产生误报。

4. **`assist` 决定一次，记录一次**。Loop 每步调用一次 `harness.assist()`，把结果传给
   `build_messages` 和 `injected_texts`，并记入 `StepRecord`。Harness 不持有状态。

### 2.2 当前 Harness 档位

| ID   | 游戏    | 角色                                        |
|------|---------|---------------------------------------------|
| h1   | Sokoban | 事实基线（π₀）：棋盘 + 坐标 + 合法动作      |
| h2   | Sokoban | Oracle 作弊负例（注入 solver 答案，leak 标红）|
| h3   | Sokoban | 元认知镜子（死锁 / 循环触发，稀疏、去重）   |
| h3r  | Sokoban | h3 的随机消融（去相关触发 + 通用文本）       |
| wh1  | Wordle  | 事实基线（π₀）：猜测历史 + 反馈 + 约束摘要  |

---

## 3. 每轮三阶段：Think → Tool → Act

```
用户消息（harness 构建，含可选 hint）
         │
         ▼
┌────────────────────────────────┐
│  Phase 1: Think                │  model.generate() → raw (含 <think>…</think>)
│  Phase 2: Tool（可选，≤4轮）   │  if "Tool: name(args)" in raw：
│    ├─ harness.call_tool(...)   │    执行，结果追加为 user turn
│    └─ model.generate() 再次   │    model regenerates
│  Phase 3: Act                  │  parse_action(raw) → action token
└────────────────────────────────┘
         │
         ├── 解析成功 → game.step(action) → 新观测
         └── 解析失败 → reprompt（最多 max_reprompts 次，只修格式）
                        → 仍失败 → episode 终止，failure_reason="unresolved_action"
```

**工具格式**：模型在 `</think>` 之后的答案里写一行：
```
Tool: simulate(up)
```
Loop 用正则 `Tool\s*:\s*(\w+)\s*\(([^)]*)\)` 提取，调用 `harness.call_tool(name, args, ...)`，
把返回文本以 `[Tool: simulate]\n<result>` 追加为 user turn，然后模型重新 generate。

**工具 vs. reprompt**：工具轮发生在 Phase 2，reprompt 发生在 Phase 3。两者不混用——
reprompt 只修格式错误，不再触发工具。

---

## 4. 多轮对话管理（`agent_loop.py`）

### 4.1 对话结构

```
conversation = [system, user₁, assistant₁, user₂, assistant₂, ...]
```

- **系统消息**：首步由 `harness.build_messages()` 返回，loop 只追加一次。
- **每步 user 消息**：`_latest_user_message(built)` 取 `build_messages` 返回列表中最后一条
  role=="user" 的消息，追加到对话尾。
- **每步 assistant 消息**：`model.generate(conversation)` 的返回值直接追加。
- **工具结果**：以 role=="user" 的消息追加（`[Tool: name]\n<result>`）。

Harness 的系统提示每步都会"重建"（call `build_messages`），但 loop 只在首步时用完整列表
初始化对话，后续步骤只追加最新 user 消息，保持系统消息唯一。

### 4.2 上下文预算与截断

```python
_CTX_CHAR_BUDGET = 40_000   # ≈ 10k tokens，在 16k 窗口下留出输出空间
```

`_truncate(conversation)` 策略：保留 system + 最近能放进预算的若干轮，丢弃最旧的轮次。
理由：当前棋盘已经在最新 user 消息里重新呈现，丢旧轮不会隐藏活动状态。

### 4.3 状态哈希与 StepSignals

`_state_hash(obs)` 对 `obs.state` 做 SHA1 前 12 位，用于：
- 检测循环（`repeat_state`）
- 追踪 `state_changed`（上一步是否真的改变了状态）

`_signals_from_history(history, cur_hash)` 从历史记录计算 `StepSignals`，传给
`harness.assist()`。这是事实，不是建议。

---

## 5. Tool 接口（`harness/base.py`）

```python
@dataclass
class ToolSpec:
    name: str          # 小写标识符，与模型输出匹配
    description: str   # 出现在系统提示里，告知模型可以调什么
    arg_hint: str = "" # 参数说明，如 "one action from the action space"
```

一个 harness 若想暴露工具，重写：
```python
def available_tools(self, game, obs) -> list[ToolSpec]:
    return [ToolSpec("simulate", "Look ahead: what happens if I take this action?",
                     arg_hint="one action from the action space")]

def call_tool(self, name, args, game, obs) -> str:
    if name == "simulate":
        result_obs = game.simulate(obs, args.strip())
        return game.render_text(result_obs)
    raise ValueError(f"unknown tool: {name}")
```

**默认**：`available_tools()` 返回 `[]`，`call_tool()` 抛 `ValueError`。
不暴露工具的 harness（所有现有 Sokoban/Wordle harness）行为与重构前完全一致。

**反 oracle 约束**：工具返回的文本必须通过 `injected_texts` 的泄漏审计（或工具结果单独审计）。
工具不得返回推荐动作、排序、或依赖秘密信息的内容（如 Wordle 的 simulate 结果）。

---

## 6. 非替代不变量

这是整个系统最核心的研究约束：

> **Loop 绝对不会替模型选一个合法动作。**
> 如果模型在 `max_reprompts` 次重试后仍然没有输出合法动作，episode 立即终止。

实现保证：
- `parse_action` 从 raw 提取 token，不存在时返回 `action=None`。
- Loop 在 `legal_ok=False` 时：`executed_action=None`，`action_source="invalid"`，
  `traj.invalid_action_count += 1`，`failure_reason="unresolved_action"`，break。
- `leak_audit.py` 二次核查：`all_model_authored` 要求每个 `executed_action != None`
  的步骤的 `action_source in {"model", "parse_repair"}`；若不符，
  `eligible_for_rl = False`。

**为什么重要**：如果 loop 替代，被替代的动作就不是"模型决策"——用它训练 SFT 会教错的东西。

---

## 7. 轨迹记录与 SFT 筛选（`trace_schema.py`）

### 7.1 StepRecord 关键字段

| 字段              | 含义                                                          |
|-------------------|---------------------------------------------------------------|
| `messages`        | 本步决策时的完整对话（含工具轮）                              |
| `injected_texts`  | harness 自己写的文字（泄漏审计面）                           |
| `raw_output`      | 模型最终输出（Phase 3 后）                                    |
| `parsed_action`   | 从 raw 提取的 token（None=未能提取）                         |
| `action_source`   | "model" / "parse_repair" / "invalid"                         |
| `executed_action` | 实际执行的动作（None=步骤终止）                              |
| `tool_calls`      | `[{tool, args, result}, ...]` 本步工具调用记录                |
| `harness_triggered` | H3 是否在本步触发了镜子                                    |
| `trigger_types`   | `["deadlock"]` / `["looping"]` / `[]`                        |
| `state_hash`      | 本步状态哈希（循环检测）                                     |
| `state_changed`   | 本步执行动作后状态是否改变                                   |

### 7.2 Trajectory 级别字段

| 字段                 | 来源          | 含义                                 |
|----------------------|---------------|--------------------------------------|
| `eligible_for_rl`    | leak_audit    | 无泄漏 + 全部 model-authored          |
| `eligible_for_sft`   | leak_audit    | 同 rl（SFT 候选，下游再过质量筛选）  |
| `leak_hits`          | leak_audit    | 违禁词命中列表（空=干净）             |
| `action_source`      | leak_audit    | "model" / "contaminated"（episode级）|
| `failure_reason`     | loop          | None / "max_steps" / "unresolved_action" |

### 7.3 SFT 数据流（当前设计）

```
run_episode() → Trajectory
    └─ audit_trajectory() 标注 eligible_for_sft
        └─ select_trainable.py 过滤 eligible_for_sft=True 的轨迹
            └─ 下游：按 reward/consistency% 等指标二次筛选
                └─ 生成 SFT (input, output) pairs
```

SFT positive 来自 h3 触发后模型**自生成**（不是 echo）的纠错片段：
`harness_triggered=True` + `state_changed=True` + `trigger_types=["deadlock"/"looping"]`
+ 模型 raw_output 中引用了历史状态（AER/CR 指标验证）。

---

## 8. 添加新游戏的 Checklist

1. **实现 `games/<game>.py`**，继承 `Game`，实现全部 abstract 方法。
   - `simulate()` 纯函数：不改 `self` 状态，跳过随机事件。
   - 函数名不含 AST 禁用词（见 `test_envs.py::test_no_solver_code_in_envs`）。

2. **注册到 `games/registry.py`**：
   ```python
   _REGISTRY["mygame"] = MyGame
   _DEFAULT_HARNESS["mygame"] = "mh1"
   ```

3. **实现 `harness/h1_<game>.py`**（事实基线）。
   - 系统提示说明游戏规则和输出格式。
   - user 消息包含 `Currently legal actions: ...`（stub model 需要这一行）。
   - `injected_texts` 默认实现：`build_messages` 的所有 message content。

4. **注册 harness** 到 `harness/registry.py`。

5. **更新 `test_harness_nonsub.py`** 的 `CLEAN_PAIRS` 加入新 game-harness 对。

6. **验证**：`pytest -x -q` 全绿（至少 test_envs + test_agent_loop + test_harness_nonsub）。

---

## 9. Wordle 为什么是第二个游戏

### 与 Sokoban 的互补性

| 维度               | Sokoban                                | Wordle                               |
|--------------------|----------------------------------------|--------------------------------------|
| 动作可逆性         | **不可逆**（推错=永久死局）             | **可逆**（每猜相互独立）             |
| 失败主因           | 空间规划/前瞻能力（能力瓶颈）          | **不整合反馈**（元认知 A/B 失败）    |
| 镜子落点           | 死锁事实 / 循环事实                    | 用了已知为灰色的字母 / 违反绿色约束  |
| 真进度指标         | 箱在动（稀有，难度带才有信号）         | `consistency%`（每步可测）           |
| 动作空间           | 小（4 方向）                           | 中（~300 词，闭合词表）               |

### Wordle 的元认知 primitive

- **Primitive A（建约束模型）**：每条反馈约束秘密词。模型应持续维护"哪些字母已确认/排除/位置已知"。
- **Primitive B（监控校正）**：本次猜测必须满足全部已知约束。猜了含已知灰色字母的词 = B 失败。
- **Primitive C（预算）**：6 次猜测，越晚越应该精准。

### H3_Wordle 镜子（待实现，设计草案）

触发条件（稀疏，只在关键失误时）：
- `inconsistent`：模型猜了含已知灰色字母、或违反已知绿色位置的词 → 反射
  "你这一猜中的 X 字母在第 k 次猜测（…→ X[X]）中已被排除，你没有在用已知信息"。
- `repeat`：重复了已猜过的词 → 反射"这一猜和第 k 次完全相同，不带来新信息"。

`consistency%`（每步：本次猜测是否与全部已知反馈一致）是 Wordle 的关键真进度指标，
对应 Sokoban 的 `state_changed`。镜子应该把它从低拉高（h3 > h1），且 h3 > h3r（内容有效）。

---

*最后更新：2026-07-03，iter5 之后的架构状态。*
