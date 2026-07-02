# self_harness_agent — 本轮实现细节（implement.md）

> 配套 `docs/goal.md`（目标/诊断/设计裁定）。本文件记录**这一轮把设计落成代码**的全部细节：
> H2 的具体实现、轨迹分析、模型与环境、以及为设计 harness 形态而做的三个框架调研
> （本地 HarnessX、OpenHands、SWE-agent）与当前系统的对照。
> 写于 2026-06-26。canonical 路径 `tyyun_4:/home/dataset-local/wcy/self_harness_agent`。

---

## 0. 本轮做了什么（一句话）

把 H2 从"无状态字符串模板 + Read/Decide/Check 文字"**覆盖重写**为
**有界多轮对话窗口 + 模型自写、harness 只 parse/回灌的持久 `<notes>` scratchpad**，
并完成对 thinking 模型（Qwen3.6-35B-A3B）的解析适配。代码 `pytest` 60 passed，
9B-base smoke + 35B 探针均验证机制正确。

---

## 1. 核心判据（贯穿所有实现决策）

> **harness 可以提供"介质"（记忆槽、画布、工具沙箱、渲染通道、环境反馈），但流过介质的
> "内容"必须由模型自己产生，且最终决策计算必须落在模型的 output token 里。**
>
> **strip test**：去掉 harness、只留模型自己历史 token，模型能否重建该功能？
> 能 → 介质，on-policy，可内化；不能 → substitution，off-policy，不可内化。

H2 的 notes 回灌通过 strip test：notes 是模型 token，多轮序列"读旧 notes→更新 notes→出
action"可内化；harness 只做机械搬运（切出上一轮输出、粘回下一轮），零决策。

---

## 2. H2 实现细节

### 2.1 形态：多轮窗口 + 持久 notes

`harness/h2.py`（完全重写，旧 Read/Decide/Check 版已删）。每个 step 构建的 messages：

```
[system]  规则 + vocab + <notes> 槽位空模板 + 输出格式说明（harness-authored）
[user]    Board(t-K) ─┐
[assistant] 模型在 t-K 的输出（已 strip <think>，只留 notes+action）  ← 窗口回放
...                   │ 最近 K=3 轮真实对话
[user]    Board(t-1) ─┘
[assistant] 模型在 t-1 的输出（strip think）
[user]    当前 Board(t) + State + 合法动作 + "你上一轮的 notes（更新它）：<prev_notes>"
```

两条记忆通道，职责分离：
- **多轮窗口**（借 SWE-agent `LastNObservations`）：让模型看到自己**近 K 轮的真实对局**，
  而非一行摘要。`_WINDOW_TURNS=3`。
- **持久 notes**（借 OpenHands condenser，但模型自写、无第二次 LLM 调用）：把滚出窗口的
  gist 带下去，`prev_notes` 每轮回灌进当前 user turn。

### 2.2 notes 槽位模板（给小模型"搭架子"）

system prompt 给出空模板，模型只填空（内容全部模型自写，harness 不给坐标/距离）：

```
<notes>
POSITIONS: ...   # 模型自己从棋盘解析（player/box/target 位置）
GOAL: ...        # 模型自己估计：还差几个 box / 与目标的差距
PLAN: ...        # 接下来 1-2 步打算
LAST: ...        # 上一步对棋盘做了什么（自我核对，打断每步重解析死循环）
</notes>
Action: <action>
```

per-game 的 `_SLOT_HINTS`（sokoban/tetris/2048）只**命名要推导什么**，绝不给结果。

### 2.3 parse-only 抽取（base.py，零决策）

- `extract_notes(raw)`：抽 `<notes>...</notes>`；容错漏写闭合标签（小模型常忘）→ 取
  `<notes>` 到 Action 行。模型完全没写 → 返回 None，loop **carry 上一轮 notes**，绝不替它写。
- `parse_action(raw)`：四级（`Action:` 格式 / 末行裸 token / 正文末次出现=parse_repair /
  无=invalid）。

### 2.4 thinking 模型适配（关键，2026-06-26 补）

Qwen3.6 chat template 在 prompt 末尾注入 `<think>\n`，所以**返回的 `content` 没有开头
`<think>`，形如 `推理...</think>\n\n答案`**。三处必须按此适配：

1. `parse_action`：先 `raw.split("</think>")[-1]` 取**答案部分**再解析——否则会把推理里的
   "maybe action: up" 误当决策；且取**最后一个** `Action:`（不是第一个）。
2. `extract_notes`：同样只在 `</think>` 之后找 notes——避免推理里**引用**的 notes 块被抽走。
3. `_strip_think`（h2.py 窗口回放）：丢弃成对 `<think>...</think>` **以及**无开头标签的
   `...</think>` 悬挂推理。理由：Qwen thinking 模型训练时多轮**不回灌历史 think**；持久记忆
   由 notes 承载，think 是每轮即用即弃的草稿。**轨迹 StepRecord 仍存完整 raw_output**
   （含 think），训练时再决定用什么——窗口只影响喂回 prompt 的内容。

### 2.5 审计面隔离（关键正确性点）

`injected_texts()` 被 H2 **重写为只返回 harness-authored 文本**（system + 当前
board/state/format），**排除**回灌的模型 notes 和 assistant 历史轮。否则模型若在自己 notes
里写 "best move" 会被 `leak_audit` 误判为 harness 泄漏。`agent_loop` 把 `injected_texts`
存进 `StepRecord`，`leak_audit` 改扫它（旧轨迹无此字段时回退扫 `messages`，向后兼容）。

### 2.6 改动文件清单

| 文件 | 改动 |
|---|---|
| `harness/h2.py` | 覆盖重写：多轮窗口 + notes 模板 + `_strip_think` + `injected_texts` 重写 |
| `harness/base.py` | 加 `extract_notes`（parse-only）；`_extract_action` 适配 thinking（split `</think>`、取最后 Action） |
| `agent_loop.py` | 线程 `prev_notes`（None 则 carry）；history 增 `board_text/raw_output/notes`；StepRecord 存 `injected_texts` |
| `trace_schema.py` | StepRecord 加 `notes` / `injected_texts` 字段 |
| `leak_audit.py` | 扫 `injected_texts` 而非全 messages（`_audit_surface` + 回退） |
| `harness/h0.py` `h1.py` | 不变；忽略新 history 键，默认 `injected_texts`（不回灌模型 token，扫全 message 仍对） |

H0→H1→H2 现在是**机制递进**（裸 / +事实 / +多轮记忆），不再是同段文字的措辞差异。

---

## 3. 轨迹分析

### 3.1 旧 H2 的失败（real_run_h2, 9B-base）= 重写动机

- 三档（h0/h1/h2）在 Sokoban/Tetris 接近随机游走下界；h1→h2 唯一差异是 system prompt
  多塞了 Read/Decide/Check 文字，模型当成"要复述的格式"而非执行。
- 真实轨迹（sokoban_h2 seed=3003）：step0 与 step1 **逐字重复地重新数棋盘坐标且都数错**，
  无 slot 存放已推导状态 → 每步从头算、每步算错，连续推理链撑不过 2 步。
- 病因：**harness 跨步无持久结构**，所以轨迹体现不出 harness 作用。这是重写的直接动机。

### 3.2 9B-base smoke（新 H2，2026-06-26）= 机制正确但模型太弱

`workspace/reports/smoke_h2_9b/`，sokoban × h0/h1/h2 × 3 seed：
- **机制正确**：H2 窗口 `assist_turns` 0→1→2→3 封顶 K=3；notes 非空 22/25 步（连 base
  都跟住脚手架）；`injected_texts` 恒为 2；leak=0；rl=True。
- **印证判断**：三档分数全 -2.5（25 步同一下界），**harness 显示不出差异**——9B-base
  连记忆都用不起来，正是必须换 thinking 模型的实证（goal.md §1：激发不出来就无法内化）。

### 3.3 35B-A3B 探针（2026-06-26）= 解析链对 thinking 模型正确

单 episode sokoban h2：
- `src=model` 全程（**无 parse_repair 退化**，对比 9B-base 的 >92% parse_repair），leak=0、rl=True。
- notes 无 think 泄漏，`</think>` 之后正确抽取 notes/action。
- **发现**：`max_tokens=2048` 时推理会吃光预算导致写不出 notes（step0 notes 为空）。
  → 真实运行用 **`max_tokens=3072`**。

### 3.4 35B-A3B 真实对比（2026-06-26）= **第一次 harness 作用可见**

`workspace/reports/real_h2_qwen36_sokoban/`（h0/h1/h2 × sokoban × 10 seed，max_tokens=3072）。

| 指标 | h0 | h1 | h2 |
|---|---|---|---|
| mean_score | -0.77 | -0.65 | **-0.02** |
| median_score | -0.30 | +0.25 | **+0.50** |
| solve_rate | 0.60 | 0.60 | **0.80** |
| mean_steps | 13.7 | 12.5 | **8.2** |
| invalid / leak / rl | 0 / 0 / 1.0 | 0 / 0 / 1.0 | 0 / 0 / 1.0 |

**单调 H2 > H1 > H0，且干净（leak=0、全 RL-eligible）。** 最有说服力的是 `mean_steps`
13.7→8.2：H2 不再每步重解析后游荡，而是更直接推进。

**轨迹机制核对（seed=3004，5 步解出）= 不是碰巧的分数**：
- **跨步坐标连续**：step0 `Player(1,1)`→出 right→step1 `Player(1,2)`（精确 +1 列），从上一步
  推进而非重解析（对比旧 9B-base 每步重数且数错）。
- **`LAST` 槽真在自我核对**：step2 "Moved down, pushing box from (2,2) to (3,2)"——准确记
  上一步因果，正是打断"重解析死循环"的机制。
- **连贯 5 步推理链**：right(到箱上方)→down(推箱)→left→down→right(推入目标 +0.9)，9B 撑不过 2 步。
- **用 notes 迭代纠错**：target 初读 (3,2)，step2 自我修正为 (3,3)——说明在用持久记忆纠错而非
  每步独立乱猜。

**结论**：H2 第一次让 harness 作用在轨迹里可见且机制正确，满足 goal.md §6 核心判据。

**headroom 隐患（下一步需处理）**：部分 seed 是 2 步可解的简单局，h0 也能解（h0/h1/h2 都 0.8）
→ 简单局压缩了三档差异。后续应**筛掉 trivial 局 / 用更大棋盘 / 更多 box**，让区分度更高，
并扩大 episode 数采集训练数据。

---

## 4. Harness 形态调研：三个框架 vs 当前系统（本轮用 subagent 并行调研）

本轮用 3 个 subagent 分别深读 HarnessX、OpenHands、SWE-agent，提炼可借鉴的多轮记忆/
状态线程模式，对照当前 self_harness_agent 的设计。

### 4.1 本地 HarnessX（`tyyun_4:/home/dataset-local/wcy/HarnessX/harnessx`）

**它的模式**：
- **双轨消息 + state slots**：`State` 同时持 `raw_messages`（append-only 真实记录）与
  `messages`（送模型的有效上下文，processor 可改），外加 `slots: dict[str, StateSlot]`
  做任意键值记忆，随 `snapshot()` 持久化。
- **processor 钩子链**：`on_task_start / on_step_start / on_before_model / on_after_model /
  on_step_end`，并有**契约**（before_model 只能改最后一条 user 或 +1 user，不能两者）。
- **leakage_guard / 假 tool-call 续命**：用合成 tool-call 注入自检步骤而不打断 run loop。
- **trajectory step** 记 `state_snapshot / state_delta / action / observation / reward`。

**当前系统借鉴/对照**：
- 借鉴了 **state-slot + parse-only processor** 思想 → 我们的 `notes` 就是单个 slot，
  `extract_notes` 就是 parse-only 的 after-model processor，但**极度精简**：不引入
  processor 框架、双轨消息、snapshot，因为单 step-level 游戏 loop 不需要这套机器。
- **不采纳**：假 tool-call 续命、契约系统、DP 快照——为长会话编码代理设计，对我们是 overkill。

### 4.2 OpenHands（event stream + View + condenser）

**它的模式**：
- **append-only event log** 是 source of truth；`View.from_events()` 每步**从 log 派生**
  模型可见 messages（不手工维护单 buffer）。
- **condenser** 控制 View 不爆：`LLMSummarizingCondenser` 触发后用**单独一次 LLM 调用**
  把前半段事件摘要成结构化 scratchpad（`USER_CONTEXT/TASK_TRACKING/COMPLETED/PENDING/
  CURRENT_STATE`），用 tombstone（`Condensation` 事件携带 `forgotten_event_ids`+summary）
  实现 append-only 里的"遗忘"。

**当前系统借鉴/对照**：
- 借鉴 **summary-as-carried-state**：我们的 `<notes>` 就是被携带的结构化进度摘要，槽位
  设计（POSITIONS/GOAL/PLAN/LAST）直接对应 OpenHands 的 CURRENT_STATE/TASK_TRACKING。
- **关键差异**：OpenHands 用**第二个 LLM** 做摘要（off-policy 的外部压缩）；我们让
  **模型每轮自写 notes**——摘要即模型自己的 token，on-policy 可内化，且省一次调用。
  对小模型，"模型自写 notes"本身就是 condenser。
- **不采纳**：View 重放机制、tombstone、soft/hard 触发枚举——为周级编码会话+完美可重放
  设计；我们 step-level 游戏几乎不会撞上下文上限。

### 4.3 SWE-agent（append-only history + history processors）

**它的模式**：
- `self.history` append-only；`messages` property 每步用 history_processors 链重建模型输入。
- **`LastNObservations(n=5)`**：保留最近 n 个 observation 逐字，更老的折叠为
  "Old environment output (N lines omitted)"；**永不删第一条**（instance/目标）。
- `ClosedWindowHistoryProcessor`：重复看同一文件窗口时只留最新、旧的折叠（**去重 stale 状态**）。
- demonstrations：few-shot 完整示范轨迹教 action 格式。

**当前系统借鉴/对照**：
- 借鉴 **LastN 窗口**：H2 的 `_WINDOW_TURNS=3` 直接对应——保留最近 K 轮真实对局逐字。
- 借鉴 **dedupe stale 状态**：游戏里只有**当前**棋盘重要，所以窗口只回放最近 K 轮的
  board+输出，不堆历史全棋盘（最大 token 节省）。
- **不采纳**：pluggable history-processor 框架、cache-control、demonstrations——我们只需
  一个固定 transform（keep-system + lastN + inject-notes），不做可插拔管道。

### 4.4 设计模式对照总表

| 维度 | HarnessX | OpenHands | SWE-agent | **当前 self_harness_agent** |
|---|---|---|---|---|
| 历史存储 | 双轨 raw/effective + slots | append-only event log | append-only history | history list（含 board/raw/notes） |
| 上下文构建 | processor 链改 messages | View 从 log 派生 | processor 链重建 | 每步 build_messages（窗口+notes回灌） |
| 防遗忘 | state slots 持久 | LLM-summary condenser | LastN + 首条永留 | **模型自写 notes 回灌** + LastN 窗口 |
| 摘要作者 | — | 第二个 LLM（off-policy） | 不摘要（折叠） | **模型自己（on-policy 可内化）** |
| 复杂度 | 高（编码代理） | 高（周级会话） | 中（pluggable） | **刻意极简（step-level 游戏）** |
| 设计目标 | 元 harness 可编辑 | 长会话可重放 | SWE 任务窗口管理 | **on-policy 可内化的最小介质** |

**一句话定位**：当前系统 = SWE-agent 的 LastN 窗口 + OpenHands 的 summary-as-state，但把
"摘要"换成**模型每轮自写的 notes**（满足 strip test），并砍掉三者所有为长/复杂会话设计的
机器，保留 step-level 游戏 + on-policy 内化所需的最小集。

---

## 5. 模型与环境

- **模型**：Qwen3.6-35B-A3B（MoE 35B 总 / 3B 激活，256 专家；thinking 默认开；Apache 2.0；
  arch `Qwen3_5MoeForConditionalGeneration`，vLLM 0.17.1 支持）。
  选它而非 27B-dense：3B 激活留住简单游戏头部空间、采集便宜 5-8×、8×A100 可全量 SFT。
- **权重**：`/home/dataset-local/models/Qwen3.6-35B-A3B`（26 shards, 71.9GB, 完整）。
- **serve**：`vllm serve ... --tensor-parallel-size 4 --served-model-name qwen36-35b-a3b
  --port 18891 --max-model-len 16384 --gpu-memory-utilization 0.90 --trust-remote-code`
  （**不开 reasoning-parser**，让 `<think>` 留在 `content` 供轨迹保留 + 我们自己解析）。
  4×A100-80GB，KV cache ~53GB，并发 ~300x。`A100 SymmMemCommunicator capability 8.0 not
  supported` 是**无害 WARNING**（symmetric-memory 优化回退），非错误。
- **python 分工**：跑 agent 用 `/opt/conda/bin/python`（装了包+pytest）；vLLM serve 用
  `vllm` env（`/home/dataset-local/miniconda/envs/vllm/bin`）。
- **网络**：远端**连不上 huggingface.co**，下载走 `HF_ENDPOINT=https://hf-mirror.com`
  （未用 HF_TOKEN）。慢的原因是 mirror 带宽 ~20MB/s；后续提速：
  `pip install hf_transfer` + `HF_HUB_ENABLE_HF_TRANSFER=1`（最大提速），可叠加 HF_TOKEN。
- **运行命令**（sokoban 对比）：
  ```bash
  SHA_MODEL_NAME=qwen36-35b-a3b SHA_MODEL_BASE_URL=http://localhost:18891/v1 SHA_MODEL_API_KEY=EMPTY \
  PYTHONPATH=/home/dataset-local/wcy/self_harness_agent \
  /opt/conda/bin/python -m self_harness_agent.runner.run_real \
    --games sokoban --episodes 10 --workers 8 --max-tokens 3072 --temperature 0.7 \
    --out-dir workspace/reports/real_h2_qwen36_sokoban
  ```

---

## 6. 下一步（交接给新 session）

1. 等 `real_h2_qwen36_sokoban` 跑完 → 看 `comparison.json` + 人工核对 h2 轨迹连续性（§3.4）。
2. 若 H2 起效：扩到 tetris/2048，加大 episodes，采集到满足训练条件（leak=0、rl-eligible、
   H2>H1>H0、可见记忆连续性）。
3. 若 H2 仍≈随机：回 goal.md §7，考虑 max_tokens/窗口 K/notes 模板迭代，或模型容量。
4. Phase B（训练）机器/方式暂不定，先采集；数据格式训练无关（schema 已满足）。

---

## 7. H3 — 触发式（"扶一把"）harness（2026-06-29 落地）

### 7.1 认知升级：从 non-substitution 到"分布间距最小化 + 干预预算最小化"

把项目的科学核心从口号"non-substitution"收紧为可操作的目标：模型进化 = 后训练
（SFT/RL）= 本质 on-policy vs off-policy。harness+model 生成的是**复合策略
π_h = H(π_0)**，它对裸策略 π_0 严格说是 **off-policy** 的。真正要最小化的是
**D(π_h ‖ π_0)**（分布间距）+ 干预预算。这才是"扶着学骑车（小扰动、既帮忙又贴近）≠
把车改成四轮车（换成另一个策略，间距巨大→off-policy 蒸馏没救）"的严格形式。
strip-test / "介质非内容" 因此不是道德戒律，是让后训练那一步**可学**的间距约束。

**由此推出 H2 的结构性问题：H2 是常驻护栏**（每步无条件灌 notes 模板），持续把 π_h
推离 π_0。这正是 2048 回退的机制根因（§4.5）：常驻 notes 把 thinking 模型推进穷举式
枚举→爆 3072 token→step1 即 `unresolved_action` 死。结论：**assist 必须是触发式
（contingent），不是常驻 rail**——"只在需要时提醒"。

### 7.2 H3 设计（`harness/h3.py`）

H3 = **默认 H1 事实层**（规则/状态/legal/recent outcomes，不强制 notes、不强制推理模板）
**+ 触发式 fact-only 提示 + 触发式记忆介质**。平时模型按 π_0 行为跑（untriggered step
== H1 facts），只有失败信号命中才"扶一把"。

- **触发器（全部是"已发生事实"，零启发式，过 strip-test）**：
  - `no_op`：上一步执行后棋盘未变（loop 用 state_hash 比对）；
  - `no_progress`：连续 N=2 步未改变棋盘（循环/卡死）；
  - `runaway`：上一步 raw_output > 4000 字符（token 爆炸，2048 早死的直接信号）。
  - 非法/不可解析动作仍走 loop 既有 re-prompt 路径；H3 只把 re-prompt 收紧为**列当前
    legal 子集**（事实，非推荐），直接拆掉 H2 的非法死循环。
- **触发内容只读、只给事实**："你上一步 X 没有改变棋盘 / 最近 N 步无进展。当前合法动作
  {legal}。请重新查看棋盘后自己决定。" 绝不给推荐/排名/计划/坐标/死锁结论。
- **记忆是触发式的**：只在触发（或模型已自行开始写 notes）时才*提供* notes 介质；槽位
  只剩 **POSITIONS + LAST**（模型自己从棋盘推导、自我核对的事实），**删掉 PLAN 槽**
  ——PLAN 正是 2048 stale-plan 固着的毒源。这构成可证伪假设：触发式 + 去 PLAN 的 notes
  能保住 Sokoban 记忆收益、同时避免 2048 回退。

**架构改动（单一代码路径、向后兼容；H0/H1/H2 prompt 逐字节不变）**：
- `base.py`：加 `StepSignals`（loop 算的事实输入）、`AssistDecision`（harness 的本轮决定）、
  默认空操作钩子 `assist()`（**只有 H3 override**）、`repair_note()`（默认静态 vocab，H3
  override 列 legal）。`build_messages/injected_texts` 加 `assist=None` 形参。
- `agent_loop.py`：每步算 `_state_hash` + 从 history 构 `StepSignals` → 调 `harness.assist`
  → 决定向下传给 build/inject；记录 `harness_triggered/trigger_types/hint_*/state_hash/
  state_changed` 到 StepRecord。**terminate 不变式保持**：unresolved 仍终止 episode，
  harness 永不替选/no-op。
- `metrics.py`：加 `intervention_rate / hint_char_ratio / raw_output_explosion_rate /
  no_progress_step_rate / mean_raw_output_chars`，把"只在需要时帮"变成数字（也是 π_h↔π_0
  间距的代理）；`action_substitution_rate` 作**恒 0 的护栏指标**（本架构结构性为 0，非可调旋钮）。
- `runner/run_real.py`：`CONDITIONS` 加 h3；加 `--conditions` 子集参数。

**on-policy 论证**：untriggered step == H1（π_0 行为）；triggered step 加的是事实提示，
模型仍在自己 token 里推导纠正并出 action。训练时 strip 掉提示文本，监督信号（模型自纠后的
token）仍成立；因 intervention_rate 低 → 间距小 → 后训练可学。

### 7.3 验证状态与下一步

- `pytest` **84 passed**（新增 `tests/test_h3_contingent.py`：静默/no-op/runaway/触发后
  leak-clean/整局 clean+eligible/非替代；nonsub 测试扩到 h3）。stub 闭环：H0/H1/H2 触发数=0
  （向后兼容确认）、H3 在 sokoban 随机 stub 下 intervention_rate≈0.35、substitution=0、leak=0。
- **实验脚本** `scripts/run_h3_experiment.sh`（GPU 一空即跑）：sokoban+2048 × H0/H2/H3 ×
  10 seed × max_tokens=3072；tetris 单独 record-only。**当前阻塞**：4×A100 被他人作业
  （`dataset-assist-0/homework1`）占满且**进程存活**（非空占显存，util 2-5%），不能 kill；
  待协调 GPU 或对方结束。
- **判据**：sokoban H3 solve ≥ H2 且 > H0、intervention_rate 明显 <1.0；2048 H3 mean_score
  ≥ H0（不回退）、raw_output_explosion_rate≈0；两者 leak=0、rl-eligible=1.0、substitution=0。
- **跑完后**：人工核对 ≥5 条 H3 轨迹（触发点是否合理、提示后模型是否自己纠正）；据
  intervention_rate 调阈值（`_RUNAWAY_CHARS=4000` / `_NO_PROGRESS_STEPS=2`）。再按 goal.md
  §6 进 P3（扩 Sokoban LEVELS）/ Phase B（on-policy distillation/RL-from-warmstart）。

