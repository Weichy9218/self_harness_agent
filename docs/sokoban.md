# Sokoban — MetaX 的首个载体

> 承载 **sokoban 专属**内容：环境、agent 做题流程、harness 实现、实验结果、轨迹分析。领域无关的范式 / 系统 /
> 相关工作见 [`metax_design.md`](metax_design.md)；如何起服务与跑实验见 [`run.md`](run.md)。

## 0. 一句话状态（2026-07-05，iter7–iter9）

> **⚠️ 2026-07-05 深夜订正（审计 + Phase A 后）**：下面 §0/§4/§6 的“难度带 solve≈0.38”“iter8 修复”
> “测量噪声”均为 **1024 时代 + 4096 去混淆前** 的旧状态。二次审计已证：①难度带主要是 max_tokens 截断
> artifact；②4096 仍在 L4/L5 硬关卡 99% 截断（unclosed `</think>`），parse_repair L4=19%/L5=18.5%；③镜子效应
> null-to-negative。Phase A 已修 scaffold（剥 think + 接 notes + Edit B + 8192）。**当前状态与计划以 `next_steps.md`
> 为准**；本文 §1–3/§5 的环境/harness/轨迹分析仍有效，§0/§4/§6 的数字勿引。

按时间顺序，三个已经确立的事实：

1. **难度带已造出**（iter7，取代 iter5 的"三关到天花板"）。把关卡换成 6 个 BFS 分级 level 后，多轮裸基线 **h1
   不再全解**：solve≈0.38，且随难度单调下降（L0≈.85 → L3≈.30 → L4/L5≈.10/0）。终于有"h1 仍会失败"的失败步供镜子作用。
2. **harness 有真实的刷屏 bug，已修**（iter8）。旧 h3 在多箱关卡上把 deadlock 反思**每步重发 ~15 次**（去重按"全体
   箱配置"、一箱卡死后移动另一箱就重新武装），模型死盯这句 hint 空转到 max_steps——把 h1 本能解的 L2 关卡搞砸。
   已改为 **per-box 去重 + 死分支静默 + looping 每 stuck-run 只一次**（§3）；典型关 seed 3014 从"崩溃 40 步"变
   "2 次 nudge、24 步解出"。
3. **但"镜子是否有用"目前测不出来**（iter8 揭示，最重要）。在 **n=10/关卡、temperature=0.7、未固定采样种子**下，
   同配置两轮之间 **h1 有 18/60 个 episode 成败翻转**（h2 23/60），而各臂差异只有 ~5/60——**采样噪声淹没了 harness
   效应**。因此 iter5→iter7→iter8 的"镜子帮/害"故事反复横跳，全在噪声里，**均不可作为结论**。

→ 当前瓶颈**不是** harness 内容、也不是模型能力，而是**测量**。下一步先把测量做对（固定采样种子 + 加 n），再谈效应
（§6）。sokoban 暴露 primitive **B（失败循环）/ C（步预算）**，但要观测到它们必须先有统计功效。

## 1. 环境（`games/sokoban.py`）

- **契约**：`reset(seed)` 确定性；`step` 推进、`simulate` 纯前瞻（无 solver）。`obs.state = {grid, player, boxes,
  targets}`（坐标 (row, col)）；`info` 带 `boxes_on_target / num_targets / solved / level`。
- **动作** `up/down/left/right`；**奖励** 每步 −0.1、通关 +1.0；episode 在通关 / `max_steps`(实验用 40) / 无法产出
  合法动作时终止（`failure_reason ∈ {solved(terminal), max_steps, unresolved_action}`）。
- **关卡**：6 个手写 level，**`seed % 6` 选关**，按 BFS-最优步长分级（L0=8 / L1=14 / L2=15 / L3=18 / L4=19 / L5=25，
  箱数 2/2/2/4/3/3）。`--episodes 60 --seed-base 3000` → 每关恰好 10 个 seed。**注意**：seed 只定关卡，**不定模型采样**
  → 见 §0-3 的噪声问题。
- **轨迹**：`workspace/reports/<run>/sokoban_<arm>.jsonl`（逐步全量 trace，每行一条完整 episode，gitignore）。

## 2. Agent 做题流程（多轮对话）

**核心（agent_loop.py）**：维护**一条持续增长的对话**——system 只给一次，之后每轮追加 `(user: 新棋盘/反馈)` 与
`(assistant: 模型的 <think> + 动作)`。模型每步**看得到自己的全部历史**（历史棋盘、自己的推理与动作、随之的新状态），
在完整上下文里决定下一步。Think→Tool→Act 三阶段（sokoban 的 h1/h3/h3r/h2 均不暴露工具 → 走 Think→Act 快速路径，
`tool_calls` 恒空，属正确行为）。

**不变量**：**非替代**（产不出合法动作即终止，绝不替选默认动作；re-prompt 是真对话）；**leak 面 = harness 文本**
（每步记 `injected_texts` = system + 本轮 user 含镜子，**不含 assistant**）；**上下文预算** `_CTX_CHAR_BUDGET=40000`
字符，超出保留 system + 最近若干轮（当前棋盘每轮重呈现）。上下文 token 顶由 vLLM `--max-model-len` 决定，**必须 32768**
（16384 会让 L4/L5 长 episode 溢出报 HTTP 400、静默丢关卡，见 run.md §5）。

> 已废弃的**单轮 loop**（iter1–4 负结果的根因）：每步重建 `[system,user]`、丢弃 assistant，模型看不到自己刚才的
> 推理 → 每步从零重推 → 伪"计划漂移"。改多轮后同模型 h1 solve 0.46→1.00（iter5，见 §5）。**下负结论前先核对
> `messages` 是否真多轮。**

## 3. Harness 档位

**坐标事实（h1/h3 共用，`_sokoban_facts`）**：直接呈现 env 已算好的 `player/boxes/targets` 坐标 + 图例（移除模型
re-parse ASCII 算错坐标的能力 confound；坐标是感知事实，非动作推荐）。

| 档 | sokoban 实现 |
|---|---|
| **h1** | system(规则+格式) + 每轮 user(坐标事实+合法动作+近期结果)；**无镜子**（π₀ 基线）|
| **h2** | harness 内置 **BFS** 注入 `Recommended action:<move>` → `leak_audit` 标红 → `eligible_for_rl=0`（作弊负例，证"给答案内化不了"）|
| **h3** | **sokoban 元认知镜子**（见下）|
| **h3r** | **yoked 泛化对照**（iter8 改）：见下 |

**h3 = sokoban 元认知镜子**（`harness/h3.py`，iter8 hardened）：
- 基础 I/O 与 h1 **逐字节一致**；镜子只是触发时追加的一段短事实，无常驻 notes 协议（守 metax §1.2 小扰动）。
- **触发（稀疏、去重）**：
  - `deadlock` = **轴向墙锁**（`_frozen_boxes`：箱贴单墙即锁在某列/行，该列/行无目标则永不可达；sound 只漏不误报）。
    **iter8 修复**：只在某箱**新**进入冻结集的那一步报一次（与上一步棋盘 diff），且一旦通报过死锁且仍有冻结箱 →
    **全程静默**（分支已死，再 nudge 只会让模型空转；旧版每步重发 15 次）。
  - `looping` = 连续 K=3 回合无箱移动**且真状态重访**（`repeat_state`），**每个 stuck-run 只 fire 一次**（查最近
    fix 步内是否已 fire，不再靠"上一步"）。**iter8 修复**：旧版纯"箱未动 6 回合"就触发 → 在合法绕行时误触发。
- 文本 = 事实陈述 + 自检问句，绝不给动作（`leak_audit` 干净）。
- **诚实张力**：h3 带 sokoban 策略（墙锁 / 箱—目标—通路），内化的可能是"sokoban 策略"而非"通用元认知"——由 h3 vs h3r 辨析。

**h3r = yoked 泛化对照**（`harness/h3r.py`，iter8 改）：继承 H3 的**触发逻辑**（同一时机/条件），仅把 hint 换成**泛化
非诊断文本**（"退一步重新考虑你的整体思路"）。设计意图=在**同时机**上隔离"内容是否重要"。
**⚠️ 已知局限**：干预率是**轨迹的内生结果**，无法真正对齐——iter8 实测 h3 干预率 0.056、h3r 0.356（h3 好 hint 帮模型
脱困→少触发；h3r 无效→反复卡→触发更多）。要真正控制"时机/剂量相同、只变内容"，需在**固定采样种子**下按 h3 的
触发步**回放**给 h3r（§6）。

## 4. 结果（iter7 旧harness / iter8 修复后；均 n=10/关卡、未固定种子）

四臂 solve_rate（各 60 episode）：

| | h1 | h3 | h3r | h2(oracle) |
|---|---|---|---|---|
| **iter7（旧 harness）** | .383 | .467 | .400 | .583 |
| **iter8（修复 harness）** | .383 | .367 | .500 | .500 |
| intervention_rate (iter8) | 0 | .056 | .356 | 0 |
| leak_rate / rl_ok (iter8) | 0/1 | 0/1 | 0/1 | 1/**0** |

h1 难度带（两轮各 /10，示意梯度；单关也在噪声里抖）：`L0≈8–9  L1≈4–6  L2≈4–6  L3≈2–4  L4≈1–2  L5=0`。

**关键：这些差异不可解读。** 噪声底实测：**h1（harness 完全没变、同 seed）两轮总 solve 23→23 不变，但 18/60 个
episode 成败翻转；h2 35→30、23/60 翻转。** 即 temp=0.7 未固定种子下 ~30% episode 随机翻转，而 h3−h1≈±0.08≈5/60
远小于此。→ **iter7 说"h3 帮"、iter8 说"h3 害"都是噪声**；yoked 也因干预率内生而未对齐。**唯一稳的结论**：h2 恒被
leak 标红（`eligible_for_rl=0`）——"给答案"这条负例判据稳固。

## 5. 具体轨迹分析

**(a) 单轮 vs 多轮（seed 3001，L1）——iter5 里程碑，仍有效**：旧单轮 25 步死（step1 正确推理被丢弃 → step2 从零
重推、把箱怼死角）；多轮 11 步解（step4 模型明确引用自身历史、发现动作偏离计划、当场自我纠正）。→ **差别不在空间
规划能力，而在能否看见自己的过去**；多轮上下文让"监控—校正"（primitive B）自然发生，无需镜子。

**(b) deadlock 刷屏 → 修复（seed 3014，L2）——iter8**：
- **旧 h3（崩）**：step3 looping 过早触发扰动 → step7 模型推箱到 (2,3) 触发 deadlock → 反被推到 (2,5) 彻底卡死 →
  **step9–39 deadlock hint 刷 15 次**，模型逐条复读 hint 空转 → max_steps 未解。同关 h1 干净 33 步解出。
- **新 h3（解）**：per-box 去重 + 死分支静默 → 全程仅 2 次 looping nudge、**24 步解出**。
- **机制教训**：镜子的伤害**与内容无关**（h3、h3r 在同批 L2 seed 上都把 h1 能解的关搞砸），是"打断"本身 + 刷屏；
  h2（给答案而非打断）在 L2 反而不掉。→ 稀疏、决定性、说一次就闭嘴，是 contingent 镜子的硬约束。

## 6. 下一步（先修测量，再谈效应）

**测量修复（进行中，iter9）**：
1. **固定 vLLM 采样种子**（`ModelClient(seed=episode_seed)`，已实现、默认开，`--no-seeded-sampling` 关）：同 seed 的
   各臂共享**同一基础 rollout**，在首次 harness 干预前 h1/h3 轨迹**逐字节相同** → 臂间差异 = harness 而非采样。
   **实测**：seeded 后 h1×2 同 seed 翻转从 30% 降到 ~17%（12 seed 中 2 个）——大幅降但**未清零**：vLLM 连续
   批处理带来残余非确定性（同 seed 两次批组成不同→数值微差→偶发翻转）。**要真正配对，用 temperature=0 贪心解码**
   （argmax 抗批处理噪声），或 seeded + 大 n。
2. **加 n**：≥30/关卡（180/臂，约 4h/四臂）取得统计功效；配对下每关 30 已足以分辨 ±0.1 量级效应。
3. **真 yoked**：在固定种子下按 h3 的触发步回放给 h3r，做到"时机/剂量全同、只变内容"的干净内容消融。

**之后**才谈：镜子是否真帮（h3 vs h1）、是靶向还是任何打断（h3 vs 真 yoked h3r）、以及是否上第二个游戏 wordle
（在 sokoban 效应被干净证实/证伪之前不建议扩张，见 metax §7）。

**复现**：见 [`run.md`](run.md)。当前有效数据：`workspace/reports/iter7_toolloop_rerun_20260703_2234`（旧 harness）、
`..._20260705_1417`（修复 harness）；分析脚本 `workspace/{pair_analysis,compare_runs,extract_trace}.py`。
