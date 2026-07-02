# self_harness_agent — 核心 insight、目标与设计（中文权威版）

> 写于 2026-06-29。本文是项目的**目标与设计共识**，统御 `goal.md`（设计判据）与
> `implement.md`（实现细节）。当三者冲突时，以本文的目标与训练路线为准。
> 动机：第一轮 H3 真实实验（35B-A3B，`workspace/reports/h3_main_20260629_1550`）暴露了
> 一个参数标定 bug，但同一批轨迹也**第一次用数字坐实了 harness 的价值**，并让"什么才是可
> 训练的轨迹、怎么训"这个核心痛点变得可操作。

---

## 0. 一句话目标（科学问题，不是做游戏 agent）

> **弱 base/instruct 模型"根据持续变化的环境状态做连续决策"的能力，能否被一个 on-policy 的
> harness 激发（elicit）出来，并进一步训练内化（internalize）进权重，使得去掉 harness 后模型
> 自己变强？**

游戏（2048 / Sokoban / Tetris）只是可验证、状态持续变化、需要跨步记忆的最小试验台。我们关心
的从来不是分数，而是"脚手架能否让模型表现出它单独做不到的连续推理，且这种表现 on-policy、
可被训练吸收"。

---

## 1. 认知地基：on-policy = 最小化分布间距（取代"non-substitution"口号）

模型进化 = 后训练（SFT/RL）参数更新，本质是 **on-policy vs off-policy**。轨迹蒸馏（off-policy）
只模仿行为分布；一旦策略进入数据没覆盖的区域，外推误差在 RL/滚动中累积，价值估计与策略优化
偏差放大，所以 off-policy 难学到可靠的泛化决策能力。

但要说清楚一个**容易被"on-policy"这个词误导**的技术点：

- harness + model 生成的是**复合策略 π_h = H(π_0)**，它对我们最终要训练的裸策略 π_0 来说，
  严格意义上**仍是 off-policy** 的（π_h ≠ π_0）。
- 所以真正可操作的目标不是"做到严格 on-policy"，而是**最小化 π_h 与 π_0 的分布间距
  D(π_h ‖ π_0) + 最小化干预预算**。

这就是那个比喻的严格形式：

> harness 是**扶着模型学骑车**（对 π_0 的小扰动，既帮忙又贴近），
> 不是**把自行车改成四轮车**（换成另一个策略，间距巨大 → off-policy 蒸馏没救）。

由此，旧的 "non-substitution"（不注入推荐/最优/排名；非法动作终止而非替代）**仍然成立，但降级
为推论**：它不是道德戒律，而是"让后训练那一步可学"的**分布间距约束**。判据用 strip-test 表达：

> 把 harness 注入的内容去掉，只留模型自己的历史 token，模型能否重建这个功能？
> 能 → 介质、on-policy、可内化；不能（功能被 harness 或第三方代算）→ substitution、不可内化。

**最重要的设计推论（本轮新增）**：扶持必须**触发式（contingent）**，不是**常驻护栏（constant
rail）**。常驻地每步注入会持续把 π_h 推离 π_0；"只在需要时提醒"才能让间距小。这正是 H3 的来由，
也是 H2 在 2048 上回退的根因（见 §3）。

---

## 2. harness 的价值：已被 revisit-rate 坐实（不是分数噪声）

第一轮 35B-A3B 真实数据，**同一关卡** H0 vs H2 的逐 seed 对比（Sokoban 只有 3 个固定关卡
`seed%3`，所以这是真正的同题对照）：

| seed | 关卡 | H0 | H2 | 机制 |
|---|---|---|---|---|
| 3001 | L1 | 10 步解出，revisit 0.30 | **5 步解出，revisit 0** | 记忆消除重复绕圈 |
| 3002 | L2 双 box | **60 步未解，revisit 0.70** | **13 步解出，revisit 0.31** | 失败 → 成功 |
| 3007 | L1 | **60 步未解，revisit 0.75** | **5 步解出，revisit 0** | 失败 → 成功 |
| 3008 | L1 | **60 步未解，revisit 0.70** | **5 步解出，revisit 0** | 失败 → 成功 |

> `revisit-rate` = 1 − 去重状态数 / 总步数，即"原地回到同一棋盘状态"的比例（用每步 `state_hash`
> 算）。

**结论（机制性，非分数噪声）**：H0 的失败局 revisit 高达 0.62–0.75 —— 它在**反复回到同一个棋盘
状态、原地打转**（无记忆 → 每步重解析 → 绕圈）。H2 把同样的关卡 revisit 压到 0、5 步直接解出。
**harness 的价值 = 把"高 revisit 的失败轨迹"转成"低 revisit 的成功轨迹"，即消除原地打转。**
这就是 `goal.md` 想要的 elicitation，现在被 revisit-rate 这个数字坐实。

### 2.1 H3 真实结果：v1 失败（bug）→ v2 成功，三判据全中

两轮 35B-A3B 真实实验（max_steps 加深为 2048=80 / sokoban=60），结论：**修掉 runaway bug 后，
H3 达成了它的设计目标。**

| | sokoban H0/H2/H3 | 2048 H0/H2/H3 |
|---|---|---|
| **v1**（runaway bug，`_RUNAWAY_CHARS=4000`） | solve 0.6/0.9/**0.5**，H3 intervention **0.93** | score 662/317/612，H3 intervention **0.97** |
| **v2**（删 runaway，只留 no_op+no_progress） | solve 0.6/0.8/**0.7**，H3 intervention **0.315** | score 658/246/**587**，H3 intervention **0.000** |

v2 三判据全部命中：
1. **2048 不回退（H3 相对 H2 最关键的胜利）**：H2 回退到 246（常驻 notes 逼死模型，median 仅 148），
   **H3=587≈H0，median 644 > H0 的 640，intervention=0.000** —— 不需记忆的任务上 H3 完全静默、
   行为=裸模型。这是"按需扶一把"的理想形态。
2. **sokoban 用稀疏干预拿到接近 H2 的成功率**：solve 0.70（>H0 0.60，近 H2 0.80），但
   **intervention 仅 0.315、hint 只占输出 0.9%**（v1 是 0.93，强度降 3 倍、分数反而从崩溃恢复）。
   更优的"帮助/分布间距"性价比。
3. **全程干净**：substitution=0、leak=0、rl-eligible=1.0、raw_output_explosion=0。

**正面机制**：H3 把 H0 失败的两个 L1 局（seed3001/3004）救活（触发式提醒后 9 步解出）；最难的
3 个局（3005/3007 + 部分双 box）H0/H2/H3 全失败 —— 这是**能力缺口而非记忆缺口**，harness 扶不动
没苗头的能力（可接受的失败，且是有价值的区分）。

### 2.2 用三道筛跑 v2 时挖出的真漏洞：H2 的污染抓不到（已修，2026-06-29）

把 §5 的三道筛跑一遍 v2（阈值 revisit≤0.30 / intervention≤0.50 / noop≤0.30），结果：

| game | H0 | H2 | H3 | 备注 |
|---|---|---|---|---|
| sokoban | success 6 → 过筛 **3** | 8 → **6** | 7 → **4** | 砍掉 H0 的 3 个"绕圈蒙对"脏成功局 |
| 2048 | 10 → 10 | 10 → 10 | 10 → 10 | 2048 每步必变，revisit/noop 恒 0，全过 |

两个发现：
- **三道筛对 sokoban 真在过滤**（H0 砍掉 3 个高 revisit 脏成功局），对 2048 几乎失效（2048
  状态每步变，revisit/noop 衡量不了它的质量 —— 2048 需要别的质量信号，如 max_tile / 无早死）。
- **真漏洞（核心）**：按纯指标，**H2 的 sokoban 轨迹"质量最高"（过筛 6/10，revisit/noop 最低）**，
  但 H2 轨迹的**可内化性其实最差** —— 它每步强制 notes 模板，strip 掉后剩的模型 token 依赖那个
  模板。现有可内化筛用 `intervention_rate/hint_char_ratio` 让 H2 蒙混过关，**因为 H2 不走 assist
  路径、intervention 恒 0，它的污染在 system prompt 的常驻 notes 模板里，不在 per-step hint 里**。
- **修法（已定）**：可内化筛按 harness 类型区分污染源 —— H3/H0 用 hint 占比 + intervention；
  **H2 额外加"常驻脚手架污染度"度量（system 强制 notes 模板的占比）并据此降权/剔除**。更本质的
  版本是 strip-test 验证（剔除注入文本后，模型剩余 token 是否仍能解析出 action + 连贯 reasoning）。

---

## 3. 为什么不能直接拿 H2 轨迹去训练：2048 的反例

第一轮 2048 逐 seed（H0 最好 662，H2 回退到 317）：

- **H0**：典型 80 步打满、score 600–848，`max_steps` 自然结束。
- **H2**：10 局里 **6 局 `unresolved_action` 早死**（seed3003 12 步、3008 14 步即死）。机制：
  常驻 notes 协议把 thinking 模型逼进"枚举每个 merge 的未来"→ 撑爆 token 预算 → 出不来可解析
  Action → 终止。

**含义**：2048 是浅层贪心、每轮全可见，**根本不需要跨步记忆**。H2 的常驻 rail 在这里纯害。
**拿这种轨迹去 SFT，会把"格式依赖 + 早死"蒸馏进模型** —— 表面叫"模型进化"，实质是
"prompt-protocol 依赖"。这正是"必须先把轨迹做干净，再谈训练"的实证理由。

---

## 4. harness 设计：现在怎么设计的 vs 应该怎么设计

### 4.1 三/四档 harness（现状）

- **H0（裸基线）**：只给游戏名 + 静态动作词表 + 棋盘。无规则、无状态摘要、无 legal 子集、无历史。
- **H1（事实脚手架，原 H0+）**：在 H0 上加 *事实与暴露* —— 规则白话、状态摘要、当前 legal 子集、
  最近 (action→reward) 历史、输出格式说明。**绝不**给推荐/最优/排名/坐标。
- **H2（常驻持久记忆）**：H1 + **每步强制**一个模型自写的 `<notes>` 持久 scratchpad（POSITIONS/
  GOAL/PLAN/LAST 槽）+ 最近 K=3 轮真实多轮对话回放。决策仍 100% 在模型 token 里，但**每步无条件
  灌 notes 模板 = 常驻护栏**。
- **H3（触发式"扶一把"，本轮新增）**：默认等于 H1 事实层（不强制 notes、不强制推理模板）；只有
  当**失败信号触发**时，才注入一句**只读事实**的提醒，并**仅在此时**提供 notes 介质（槽位只剩
  POSITIONS + LAST，**删掉 PLAN** —— PLAN 是 2048 stale-plan 固着的毒源）。

### 4.2 H3 的触发器（全部是"已发生事实"，零启发式，过 strip-test）

- `no_op`：上一步执行后棋盘未变（loop 用 `state_hash` 前后比对得出）。
- `no_progress`：连续 N=2 步未改变棋盘（循环/卡死）。
- ~~`runaway`：上一步输出过长~~ —— **第一轮的设计错误，已删除**（见 §4.4）。

触发内容示例（**只读、只给事实**）："你上一步 X 没有改变棋盘 / 最近 N 步无进展。当前合法动作
{legal}。请重新查看棋盘后自己决定。" **绝不**给推荐动作/排名/计划/坐标/死锁结论。非法动作仍走
loop 既有的 bounded re-prompt → 终止（H3 只把 re-prompt 收紧为列**当前 legal 子集**，是事实非推荐）。

### 4.3 不变式（所有 harness 共同，代码层强制）

- 最终执行动作**永远**来自模型输出；非法/不可解析 → bounded re-prompt → **终止 episode**，
  绝不替选/默认/随机。`action_substitution_rate` 在本架构**结构性恒为 0**（护栏断言，非可调旋钮）。
- `leak_audit` 只扫 **harness-authored 文本**（`injected_texts`：system + 当前 board/state/format +
  触发时的 hint），**不扫**模型回灌的 notes 与历史轮（那是模型自己的 token）。
- 每步记录动作作者（model / parse_repair / invalid）、`harness_triggered/trigger_types/hint_*`、
  `state_hash/state_changed`，供过滤与度量。

### 4.4 第一轮 H3 的 bug 与教训（已修）

`_RUNAWAY_CHARS=4000`，但 **thinking 模型的正常输出中位数是 6400–7400 字符**（serve **故意不开
reasoning-parser**，让整段 `<think>` 推理留在 content 里供轨迹保留 + 自解析；难局上模型逐格数坐标、
枚举 move 后果，推理段轻松 6k–8k）。于是 runaway 阈值卡在正常分布**远下方** → 几乎每步触发
（sokoban 299/322、2048 726/752）→ **H3 退化成比 H2 更重的常驻 rail**（intervention_rate
0.93/0.97），全面劣于 H0/H2。

**教训**：对 thinking 模型，**长输出是常态、不是失败信号**；真正的 token 失控会表现为
`unresolved_action`（已被 terminate 覆盖）。**修复 = 删除 runaway 触发器，只保留 no_op +
no_progress 两个干净的行为触发器。** `metrics.py` 的 `raw_output_explosion_rate` 阈值提到 12000，
仅作"真·失控"观测，不再驱动触发。

**但同一轮也给了正面证据**：v1 H3 在 4 个 L0 简单局上 **0 触发、2 步解出**（"按需静默"机制本身
正确）；seed3007 难局被误触发 11 次仍解出，且其 `LAST` 槽在跨步工作（step11 `changed=False` →
触发 no_op → step12 模型自己改 `down` 成功）—— 这是"卡住→被提醒→自己纠正"的微观成功案例，
说明去掉 runaway 噪声后，稀疏的 no_op/no_progress 干预**有潜力把卡死局拉出来**。

### 4.5 H3 的正确目标定位（重要）

H3 的卖点**不是 sokoban 分数超过 H2**（超不过，H2 已 solve 0.9），而是：

> **用远低于 H2 的"始终在场"强度（低 intervention_rate、低 hint 占比），拿到接近 H2 的成功率，
> 从而产出"近 on-policy、可 strip、可训练"的轨迹**；并且在 2048 这种不需要记忆的任务上
> **不像 H2 那样回退**（H3 应≈H0、几乎不触发）。

即 H3 追求的是更优的**"帮助/分布间距"性价比**，这是它相对 H2 不可替代的价值。

### 4.6 基本预期（诚实版）

- **sokoban**：H3 ≥ H0，**接近但不必超过 H2**；关键看 intervention_rate 是否低（简单局≈0、
  难局适度 ~10–30%）且难局被救活。
- **2048**：H3 mean_score ≈ H0（~660），intervention_rate≈0（不回退是主要胜负手）。
- **tetris**：三档≈0（空间序列规划是能力天花板，harness 修不了），只记录、不进主结论。
- 可接受的失败：若难局被触发后模型仍走不出，说明是**能力缺口而非记忆缺口** —— 也是有价值的结论。

---

## 5. 核心痛点：什么才是"真正可训练"的轨迹（三道筛已实现）

现状所有轨迹 `eligible_for_rl=1.0`，但那只验了"无泄漏 + 模型自主"，**没验"可内化"**。可训练轨迹要
过三道筛，**已实现在 `runner/select_trainable.py`**：

1. **质量筛：成功 + 低 revisit。** 只留成功（sokoban `solved`；2048 用 net reward>0）且
   revisit-rate ≤ `--max-revisit`（默认 0.30）的轨迹。高 revisit 的成功局（绕半天蒙对）会教模型绕圈。
2. **可内化筛：小分布间距 —— 按 harness 类型区分污染源（关键）。**
   - **触发式/无脚手架（h0/h1/h3）**：污染在 per-step 注入 → gate on `intervention_rate` ≤
     `--max-intervention` 且 `hint_char_ratio` ≤ `--max-hint-ratio`。
   - **常驻护栏（h2）**：污染**不在 per-step hint，而在 system prompt 里每步强制的 `<notes>`
     模板**。h2 的 `intervention_rate` 结构性为 0，per-step gate 完全抓不到 → 用 `constant_rail`
     标记识别，**默认从 SFT 集剔除**（不可干净 strip；`--keep-scaffold` 可保留作消融）。
3. **健康筛：no-op 率 ≤ `--max-noop`（默认 0.30）。** 大量 `state_changed=False` 说明模型出无效动作，
   即使解出也是脏路径。

**v2 实跑结果（60 局 → 27 条干净训练集）**：

| 来源 | success | 过三道筛 |
|---|---|---|
| 2048 h0 / h3 | 10 / 10 | **10 / 10**（H3 intervention=0≈裸模型，全留） |
| 2048 h2 | 10 | **0**（constant_rail 全剔） |
| sokoban h0 / h3 | 6 / 7 | **3 / 4**（h0 砍掉 3 个高 revisit 绕圈局） |
| sokoban h2 | 8 | **0**（constant_rail 全剔） |

drop reasons：`constant_rail_scaffold: 16`（H2 漏洞已堵）、`high_revisit: 8`、`not_success: 9`。

**结论坐实：真正可训练集 = H0 的"模型独立成功局" ∪ H3 的"被轻推后成功且低注入"局；H2 全部剔除。**
**但当前 sokoban 只有 3 个固定关卡，过筛的 7 条只覆盖 3 道题 —— 真做 SFT 前必须先扩 Sokoban 难度
梯度（§7.3）**，否则会过拟合 3 道题；2048 的 20 个程序化 seed 是真多样、可直接用。

---

## 6. 怎么训：两阶段，必须 on-policy（不要朴素 SFT 蒸馏）

朴素把 harness 轨迹原样 SFT = off-policy，会把 harness 格式依赖学进权重。正确路径：

**阶段 A — SFT warm-start（只装格式/启动能力，不当主训练）。**
- 数据：§5 筛出的 H0 + H3 成功轨迹。
- **关键：训练样本要 strip 掉 harness 注入文本**（system 里的 notes 模板、那句 fact-hint），
  监督目标只保留 `board → 模型自己的 reasoning → action`，即模型自己的 token，不是脚手架。
- 目的：让裸模型学会"输出格式 + 卡住时自己写一句自检"，而不是"依赖 harness 提醒"。

**阶段 B — on-policy RL（主内化，关键）。**
- 用**裸模型**（无 harness，H0 条件）自己 rollout，reward = 任务成功（solved + 步数惩罚，已有）。
- **奖励加间距正则**：`R' = R_task − β·KL(π_θ ‖ π_0)`，防止 RL 把模型推离初始分布（外推累积误差）。
- GRPO/PPO 这类 trust-region 方法天然符合"别一次改太远"。

**内化验收（唯一标准）**：**去掉 harness 的模型，在 H0 条件下，sokoban 难局 solve-rate 是否从
0.6 涨上去、revisit-rate 是否下降。** 若裸模型 H0 变得像现在的 H2（难局也能低 revisit 解出），
就证明 harness 的能力被吸进权重 —— 这才是"模型进化"。

---

## 7. 我要做什么（落地次序）

1. **修 H3 的 runaway bug**（删触发器，已做）→ 重跑 sokoban+2048 × H0/H2/H3 主对比，确认 H3
   intervention_rate 落到稀疏区间、2048 不回退、sokoban 难局被救活。
2. **把"三道筛"实现成 `runner/select_trainable.py` 的过滤器**，先把已有轨迹筛一遍，看能产出多少
   条干净训练样本（验证"可训练轨迹"这条路通不通）；新增 `dist_gap`（注入占比 + intervention）作为
   Phase-B 数据过滤的核心字段。
3. **扩 Sokoban 难度梯度**（单调：单 box 递增棋盘 → 双 box → 三 box）。可解性用 offline BFS **仅在
   生成期校验**，产物只有 board 文本，**绝不进 obs/prompt/reward**（隔离在 `tools/level_gen.py`）。
   原因：现在 10 seed = 3 个固定关卡重复，区分度受限；扩 LEVELS 才有真正覆盖。
4. **Phase B 内化**（前置 1–3 到位）：SFT warm-start（strip 注入）→ 带 KL 正则的 on-policy RL，
   用"裸模型 H0 难局变强 + revisit 下降"验收。

**明确不做**：模型写"决定动作"的 policy.py（决策离开 token 流，间距=∞，不可内化，已否决）；
2048/tetris 上强推记忆（任务条件性已证伪普适性）；把 H2 的脏轨迹直接拿去训练。
