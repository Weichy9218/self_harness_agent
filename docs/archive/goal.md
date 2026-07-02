# self_harness_agent — 目标、诊断与重新设计

> 路径：`tyyun_4:/home/dataset-local/wcy/self_harness_agent`
> 重写于 2026-06-25。取代基于 `real_run_h2` 的旧版目标文档。
> 本次重写动机：旧 h1/h2 的轨迹**完全体现不出 harness 的作用**，agent 系统也没有发挥出
> Qwen3.5-9B 的能力。根因不是调参，是 **harness 的形态选错了**（见 §3）。

---

## 0. 一句话定位

我们要回答一个**科学问题**，不是要做一个会玩游戏的 agent：

> **base model 对题意的理解、以及"根据不断变化的环境状态持续决策"的能力，能否通过
> on-policy 的 harness 被激发（elicit）出来，并进一步被训练内化（internalize）进权重？**

游戏（2048 / Sokoban / Tetris）只是**可验证、状态持续变化、需要跨步记忆**的最小试验台。
我们关心的从来不是游戏分数本身，而是"harness 这层脚手架能否让一个弱 base model 表现出
它单独做不到的连续推理，且这种表现是 on-policy、可被训练吸收的"。

---

## 1. 两个必须分清的概念（旧文档把它们混为一谈）

旧实验测的和 vision 想要的，根本不是一回事。这是本项目最重要的概念区分：

| | 定义 | 当前实验测的 | vision 最终要的 |
|---|---|---|---|
| **Elicitation（激发）** | 带 harness 时，模型**当下**的决策质量是否更高 | ✅ 这是 h0/h1/h2 对比在测的 | 中间手段 |
| **Internalization（内化）** | 在 harness 轨迹上训练后，**去掉 harness**，模型是否变强 | ❌ 完全没测（无训练管道） | ✅ 这才是终点 |

**关键逻辑链**：
1. 你无法内化一个你根本激发不出来的能力 → **先把 elicitation 做实，再谈训练**。
2. Elicitation 要可内化，必须 **on-policy**：决策计算必须留在模型自己的 output token 里，
   这样训练时把 harness 注入内容 strip 掉之后，监督信号（模型自己的 token）仍然成立。
3. 旧 h1/h2 在 Sokoban/Tetris 上**连 elicitation 都没做出来**（reward ≈ 随机游走下界），
   所以拿这些轨迹去 SFT 只会强化随机行为。这是旧路线的死结。

---

## 2. 贯穿全局的判据：什么样的 harness 是 on-policy 的？

把"non-substitution"从一句口号升级成一条**可操作的判据**，用来裁定所有设计选项
（持久记忆 / VLM / 模型自建工具 / 目标估计）：

> **harness 可以提供"介质"（记忆槽、画布、工具沙箱、渲染通道、环境反馈），但流过介质的
> "内容"必须由模型自己产生，且最终决策计算必须落在模型的 output token 里。**
>
> **检验法（strip test）**：把 harness 去掉，只留模型自己历史 token，模型能否重建这个功能？
> - **能** → 介质，on-policy，可内化 ✅
> - **不能**（功能由 harness 或第三方模型代算） → substitution，off-policy，不可内化 ❌

据此，旧 §2 的 non-substitution 不变式（不注入推荐/最优/排名；非法动作终止 episode）
**继续成立且更严格**：它现在不只是"不给答案"，而是"不替模型做任何会进入决策的计算"。

---

## 3. 诊断：旧 h1/h2 为什么体现不出 harness 作用

**根因一句话：旧 harness 是无状态的字符串模板，不是一个"系统"。**

### 3.1 harness 跨步没有任何持久结构

`agent_loop` 每步调用 `build_messages` 从零重建 prompt，跨步只携带
`history = 最近 3 条 (action → reward)`。h1→h2 的**唯一**差异是往 system prompt 里塞了一段
Read/Decide/Check 文字。于是：

- harness 在轨迹里留下的"痕迹"只是 system prompt 多了几行说明；
- 模型把 Read/Decide/Check 当成**"要复述的格式要求"**，而不是要执行的步骤；
- 轨迹的差异主要来自 invalid 率变化（措辞让散文里出现更多动词），**不是推理质量**。

**这就是"轨迹体现不出 harness 作用"的机制：harness 没有给模型任何能跨步积累的东西。**

### 3.2 真实轨迹证据：每步从头重解析棋盘（已核对 sokoban_h2 seed=3003）

> step 0 和 step 1 的 raw_output 几乎逐字重复：都在重新数
> `#####/#@  #/# $.#/#   #/#####` 的行列坐标，都纠结 `$` vs `*`，且**都数错**。
> 模型没有任何 slot 存放上一步已经推导出的 `player=(1,1), box=(2,2), target=(2,3)`，
> 于是每步重算、每步算错，连续推理链撑不过 2 步。

这不是 prompt 措辞能修的，是**缺少持久工作记忆**的结构性缺陷。

### 3.3 `<think>` 缺失只是表象

旧文档花大篇幅讨论 "Qwen3.5-9B-base 不会自发打开 `<think>`"。这是真的，但它是
**症状不是病因**。病因是 harness 没给模型一个"把已推导事实写下来、下一步还能读到"的
机制。强行要求 `<think>` 只会得到更长的散文，不会得到跨步记忆。

### 3.4 为什么 2048 看起来"成功"

2048 只有 4 个方向、空间推理浅（"往 tile 多的方向合并"），即使坐标数错也能蒙对方向，
`parse_repair` 也能稳定从 "move left to merge" 里抽出 `left`。**它的"成功"恰恰证明了
当前 harness 对真正需要跨步状态跟踪的 Sokoban/Tetris 无能为力**——一旦任务需要记忆，旧
harness 立刻失效。

---

## 4. 重新设计：harness 形态从"模板"升级为"带工作记忆的循环"

核心改动：**harness 维护一个由模型自己书写、harness 只做 parse + 回灌的持久 scratchpad，
并保留最近 K 轮真实多轮对话**。决策计算仍 100% 在模型 token 里（满足 §2 判据），但模型
不再每步从零开始。设计借鉴了三个 harness 框架（已调研）：

- **SWE-agent 的 `LastNObservations`**：保留最近 K 轮真实 `user(board)/assistant(模型输出)`，
  旧轮折叠；首条目标/规则永不丢。→ 我们的多轮窗口。
- **OpenHands 的 condenser（summary-as-carried-state）**：用一段结构化进度摘要把滚出
  窗口的信息带下去，避免遗忘。→ 我们让**模型自己写** `<notes>`，省掉 OpenHands 的第二次
  LLM summarizer 调用（对小模型，模型每轮自写 notes 就是它的 condenser）。
- **HarnessX 的 state-slot + parse-only processor**：状态槽跨步持久、processor 只做
  pre/post 的机械搬运不含决策。→ 我们的 `extract_notes`（parse-only）+ 回灌。

**实现状态：已落地（2026-06-25），`pytest` 60 passed，stub 闭环验证通过。**

### 4.1 新的 step 闭环（`agent_loop.py` 已改）

```
state: prev_notes  (跨步持久；初始 None；内容全部由模型产生)
每步：
  messages = harness.build_messages(game, obs, history)   # 含最近K轮真实对话 + 回灌 prev_notes
  injected = harness.injected_texts(...)                  # 仅 harness-authored 文本（审计面）
  raw      = model.generate(messages)
  step_notes = harness.extract_notes(raw) or prev_notes   # parse-only；模型没写则原样carry
  action   = harness.parse_action(raw)                    # parse-only：抽出模型写的 action
  if action 合法: game.step(action); prev_notes = step_notes
  else: bounded re-prompt（只给 static vocab，绝不给推荐）/ 终止
  history.append({step, action, reward, board_text, raw_output, notes})  # 供下一步回放
```

**on-policy 论证（strip test）**：notes 与 reasoning 是模型自己的 token；训练样本是多轮
序列"读旧 notes → 更新 notes → 出 action"。harness 唯一动作是把模型上一轮输出切出来粘回去
（纯机械搬运，零决策）。strip 掉 harness 静态指令后，模型被训练在**自己写的记忆**上 → 可内化。

### 4.2 H2 的具体形态（`h2.py` 已覆盖重写）

- **多轮窗口**：保留最近 `_WINDOW_TURNS=3` 轮真实 `user(board)/assistant(模型输出)`，模型
  直接看到自己的近期对局，而非一行摘要。
- **持久 notes（给 9B 搭好架子）**：system prompt 给出固定槽位的空模板，模型只需填空：
  ```
  <notes>
  POSITIONS: ...   # 模型自己从棋盘解析，harness 不给坐标
  GOAL: ...        # 模型自己估计：还差几个 box / 与目标的差距（回应"对目标有清晰估计"）
  PLAN: ...        # 接下来 1-2 步打算
  LAST: ...        # 上一步对棋盘做了什么（模型自己核对，打断每步重解析死循环）
  </notes>
  Action: <action>
  ```
- **解析容错**：`extract_notes` 接受闭合 `<notes>…</notes>`、也接受漏写闭合标签直到
  Action 行（小模型常忘闭合）。模型完全没写 notes → carry 上一轮，**绝不替它写内容**。
- **审计面隔离（关键正确性点）**：`injected_texts()` 被 H2 重写为**只返回 harness 自己写的
  文本**（system + 当前 board/state/format），**排除**回灌的模型 notes 和 assistant 历史轮。
  否则模型若在自己 notes 里写 "best move" 会被 leak_audit 误判为 harness 泄漏。
  `agent_loop` 把 `injected_texts` 存进 StepRecord，`leak_audit` 改为扫它（旧轨迹无此字段
  时回退扫 `messages`，向后兼容）。

### 4.3 额外环境反馈（state delta）：**本轮不做**

按决策：要么 harness 公平写好 delta 且所有系统调用统一使用，要么先不做。本轮**先不做**——
模型从多轮窗口能看到棋盘变化，自己在 `LAST` 槽里写效果，纯 on-policy、零额外注入。
留作后续：若要做，delta 必须是"已发生事实"（不预测不推荐），且**所有** harness 调用统一接入。

### 4.4 H0 / H1 不变，向后兼容

H0（裸基线）、H1（事实暴露，former H0+）保持原样。它们忽略 history 里新增的
`board_text/raw_output/notes` 键，`injected_texts` 用默认实现（全部 message）——因为它们
从不回灌模型 token，扫全部 message 仍然正确。三档差异现在是**机制**（事实 / 多轮记忆）的
递进，不再是同一段文字的措辞。

---

## 5. 对三个开放问题的裁定（用 §2 判据）

### 5.1 持久记忆 / 看到自己玩游戏的历史进展 ✅ 核心采纳

即 §4 的 scratchpad。这是本次重设计的主轴。**通过 strip test**：notes 是模型 token，
多轮序列可内化。直接解决"重复重新调用、每步重解析、对目标无持续估计"三个痛点。

### 5.2 让 VLM/图像模型帮助理解游戏 ⚠️ 本轮不做（决策已定）

- **用独立 VLM 把棋盘解析成文字喂给策略模型** → ❌ **substitution**。感知被外包给另一个
  模型，永远无法 strip、无法内化（strip 掉 VLM 后策略模型自己看不懂棋盘）。
- **唯一可接受形态**：策略模型**本身是多模态的**，自己看图、自己在 token 里推理。当前管道
  是纯文本（已确认代码中无 image/vision/base64 调用），且这三个游戏并不需要多模态能力。
- **裁定（本轮不做）**：暂不引入多模态。未来若要做，路径是把 **image-read 写成 agent 的
  默认 tool**（见 §5.3 的工具接口），由同一个多模态策略模型自己调用、自己在 token 里推理，
  而不是外挂一个独立 VLM 做感知。

### 5.3 让模型自己创建 tools ⚠️ 本轮不做，但保留接口与设计思路

- 这与 memory 里**已被否决的 "Qwen 写 policy.py" coding-loop** 相邻，也与"能力沉入权重"
  的 vision 直接矛盾：若模型写工具、harness 执行工具、再用工具结果决策，决策计算就**搬出了
  token 流**，strip 掉工具后能力消失 → ❌ 不可内化。
- **唯一窄形态（未来若要试）**：工具只计算**事实**（如"解析棋盘返回坐标"、image-read），
  **绝不排名/选择/推荐动作**；且必须在部分轨迹里要求模型**不用工具也能产出同样事实**，证明
  可 strip。
- **裁定（本轮不做）**：不是本轮重点。**先把 §4 的 scratchpad 跑通**。仅保留设计接口
  （base 已有 parse-only 的扩展位），方便未来把 image-read 等"只算事实"的工具接进默认
  toolset，作为带证伪条件的 H3。本轮不实现任何工具执行路径。

### 5.4 对目标有清晰估计与分析 ✅ 采纳，但必须模型自写

- harness 注入算好的"距目标距离 / 启发式分数 / 哪个动作更接近目标" → ❌ 变相 oracle/ranking。
- 让模型把 `goal_estimate`（还差几步、当前与目标的差距、卡在哪）写进自己的 notes（§4.2）
  → ✅ 模型自己的估计，on-policy，可内化。

---

## 6. 实验计划（先 elicitation 做实，再谈训练）

### Phase A — 让 harness 的作用在轨迹里"可见"（当前重心）
1. ✅ **已实现**（2026-06-25）：§4 的 notes 回灌 + 多轮窗口闭环。改动 `agent_loop.py`、
   覆盖重写 `harness/h2.py`、`base.py` 加 parse-only 的 `extract_notes`、`trace_schema.py`
   加 `notes`/`injected_texts` 字段、`leak_audit.py` 改扫 `injected_texts`。`pytest` 60
   passed；stub 闭环验证：多轮窗口封顶 K=3、notes 逐步更新并回灌、审计面隔离、leak=0。
2. ✅ **9B-base smoke 验证机制（2026-06-26）**：H0/H1/H2 × sokoban × 3 seed 跑通真实 served
   模型。**结果印证判断**：9B 三档全 -2.5（25 步同一下界），**harness 显示不出差异**——
   正是换 thinking 模型的实证。机制本身正确：H2 窗口 assist_turns 0→3 封顶、notes 非空
   22/25 步（连 base 都跟住脚手架）、leak=0、rl=True。
3. ✅ **模型选定 Qwen3.6-35B-A3B**（2026-06-26）：MoE 35B/3B 激活，thinking 默认开，Apache
   2.0。选它而非 27B-dense：3B 激活留住简单游戏的**头部空间**（不易顶天花板）、采集便宜
   5-8×、8×A100 可全量 SFT 绕开 MoE-LoRA。架构 `Qwen3_5MoeForConditionalGeneration`，
   vLLM 0.17.1 **支持**。环境注意：远端连不上 huggingface.co，**走 `HF_ENDPOINT=https://
   hf-mirror.com`**；agent 用 `/opt/conda/bin/python`（有包），vLLM serve 用 `vllm` env。
4. ✅ **thinking 模型适配**：H2 窗口回放时**剥离历史 `<think>`**（`_strip_think`），只回放
   notes+action——契合 Qwen thinking 多轮惯例（旧 think 不回灌），持久记忆由 notes 承载，
   当前轮仍正常 think。轨迹仍存完整 raw_output。已测：think 不泄漏、notes 保留。
5. **下一步（进行中）**：35B-A3B 下载完 → serve 在 GPU 2,3（TP=2）→ 跑 H0/H1/H2 × sokoban
   真实对比（max-tokens ~2048 容纳 think）。
6. **成功判据（done when）**：
   - H2 的 Sokoban mean_reward 显著高于 H1/H0，且**轨迹里能看到模型读旧 notes、纠正坐标、
     而非每步重解析**（人工核对 ≥5 条轨迹的 notes 连续性）；
   - leak_rate=0、eligible_for_rl_rate=1.0 仍保持；
   - 若 H2 仍≈随机 → 说明所选模型连记忆都用不起来，需在模型容量上重新决策（见 §7）。

### Phase B — 训练内化（Phase A 出现真实 elicitation 后才启动）

训练机器/方式**暂不定，本阶段先采集干净轨迹**（数据按训练无关格式存，schema 已满足）。
未来选项：同学 8×A100 全量 SFT（绕开 MoE-LoRA），或本地 4×A100 LoRA。
1. 用 H2 的干净轨迹做 SFT：student 输入 strip 掉 harness 格式说明，保留模型自己的
   notes + reasoning + action 作为监督目标。
2. 评估**去 harness** 的模型在 H0 条件下是否变强 → 这才是 internalization 的证据。
3. 之后再上 RL。

### 对照与上界
- **方案 B（仅出 action，无推理）**：作为"推理负担是否反而有害"的对照。
- **方案 D（harness 注入真实坐标）**：**仅作上界/可解性参考**，明确标注为 off-policy，
  用来确认游戏本身可解、以及"有完美感知时分数上限是多少"，绝不进入训练数据。

---

## 7. 悬而未决 / 需要决策的问题（open questions）

1. **模型选型（已调研，给出推荐）**：现用的 `qwen35-9b-base` 是**纯预训练 checkpoint**
   （无指令/推理对齐）——§3 的"不发 CoT、不跟随协议、不跟踪状态"很大程度是 base 的必然，
   换成同尺寸 **instruct/thinking 对齐版**就能消掉一大半。选型标准：reasoning+agentic 强、
   开源可 LoRA、4 卡能同时跑 inference + LoRA、性价比。推荐：
   - **首选 Qwen3-14B-Instruct-2507 / Thinking-2507**（Apache 2.0）：同尺寸段多轮指令跟随
     与 agentic 最强、有明确 tool-call 格式；BF16 LoRA 在 4 卡上免量化直接训，inference
     ~16–34GB。**建议直接用它替换 9B-base 作为新 baseline。**
   - **加强档 GLM-4-32B-0414 / GLM-Z1-32B-0414**（MIT，reasoning 版）：专为 agentic 能力
     做过 RL 后训，BFCL-v3 Overall 69.6。4×48G BF16 LoRA 舒适，4×24G 走 QLoRA。
   - **逃生舱 Llama-3.3-70B-Instruct**（QLoRA+FSDP）：仅当 14–32B 仍不够；非 reasoning-aligned。
   - **明确避开做 driver**：DeepSeek-R1-Distill、Phi-4-reasoning —— 数学推理特化但无原生
     tool/JSON、指令跟随崩，会和出招协议对着干。
   - 决策逻辑不变：若 Phase A 的 H2 在所选模型上仍≈随机，先换更强模型确认"能力存在且可激发"，
     再回到小模型谈内化——否则会一直在"激发不出来的能力"上做训练。
2. **notes 的污染风险**：模型可能在 notes 里写下错误事实并在后续步骤自我强化。本轮未引入
   §4.3 的 delta 锚点；可先靠多轮窗口（模型能看到真实棋盘变化自我纠错），并在 leak_audit
   之外加一个"notes 自洽性"的轻量审查（可选）。
3. **Tetris 的硬边界**：序列规划对小模型可能是天花板。短期合理预期是"从全零到偶尔
   消一行"，证明记忆链有效即可，真正提升留给 Phase B 之后。
4. **多模态**：本轮不做（§5.2）。未来路径是把 image-read 做成默认 tool 给多模态策略模型，
   取决于纯文本 H2 的上限。

---

## 8. Non-Substitution 不变式（保持，措辞收紧到 §2 判据）

- harness 绝不注入：推荐动作 / 最优解 / 动作排名 / 启发式分数 / 第三方模型代算的感知或决策。
- harness 可以提供：规则与状态等**事实**、**已发生**的环境反馈（delta）、以及承载模型自写
  内容的**介质**（notes 槽、格式）。
- 模型无法输出合法动作时，bounded re-prompt（只给 static vocab）后**终止 episode**，
  绝不随机/默认替代。
- `leak_audit` 扫描 **harness-authored 文本**（每步 `injected_texts`：system + 当前
  board/state/format），**不扫**模型回灌的 notes 与 assistant 历史轮（那是模型自己的 token）；
  旧轨迹无 `injected_texts` 时回退扫全部 `messages`。`extract_notes`/`parse_action` 均为
  parse-only，不发明 token、不回退到合法动作。
- 每步记录动作作者（model / parse_repair / invalid）并据此设 `eligible_for_rl/sft`。
