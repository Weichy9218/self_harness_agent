# MetaX — Model × Harness Co-Evolve

> 版本 2026-07-03（general）。本文是 MetaX 的**领域无关设计共识**：科学问题、核心范式、系统与相关
> 工作。**具体载体（sokoban）的环境、harness 实现、轨迹分析与实验结果见 [`docs/sokoban.md`](sokoban.md)。**
> 旧的 `goal / implement / insights` 三份文档已归档 `docs/archive/`。
>
> 命名：**MetaX = Model × Harness Co-Evolve**。X = 模型与 harness 相乘 / 共同进化。

---

## 0. 科学问题（一句话）

> **harness 作为"元认知调节器"，能否把模型自身的自我觉察 / 自我校正能力 elicit 出来、并 on-policy
> 地 internalize 进权重，使模型在去掉 harness 后能"自己扶自己"——最终自己给自己写 harness？**

学习的对象**不是任务的解，而是"自我调节"这项能力本身**。元认知是**领域无关**的：同一套觉察
（资源快没了 / 在原地打转 / 该抽象了 / 从反馈改策略）在 game / code / search / QA 里内容不同但
底层一致。游戏只是暴露与验证元认知的最小载体；**跨域 transfer 才是"学到的是元认知而非背题"的最终证据**。

**切入点是 agent 范式**：先用 agent harness 把觉察激发出来、坐实"觉察在模型 token 里"，训练在
后续阶段逐步引入。这条"先 agent、后训练"的路径，决定了本工作的定位与同类边界（见 §6）。

---

## 1. 核心范式

### 1.1 三条原则

1. **学的是元认知，不是任务能力。** harness 不给任务解；它触发模型觉察自己的处境。
2. **镜子，不是地图。** harness 只反射"关于智能体自己的状态与历史的事实"（你在原地转圈 / 还剩 3 步 /
   context 用了 80% / 上次试 X 得到 Y）；**绝不**给任务解内容（最优动作 / 图搜索结果 / 坐标排名）。
   给答案 = 作弊 = 决策离开 token 流 = off-policy = strip 掉就没了。
3. **觉察必须落在模型自己的 token 里（最易做错、最关键）。** 要内化的是"觉察"本身，不是"觉察之后
   那个对的动作"。若 harness 只是"提示→模型直接出对动作"，strip 掉提示后训练数据是
   `卡住状态 → 好动作`，模型学到的是**反应式策略**，换任务就废。正确形态：harness 只**触发**，
   模型在自己输出里**显式写出**这步自省（`卡住状态 →〈我在原地打转，思路不对，换个角度〉→ 好动作`），
   内化的是**模型自己生成的那段觉察 token**。

### 1.2 on-policy 的严格含义（此项目语境）

复合策略 π_h = H(π_0) 对裸策略 π_0 严格说仍是 off-policy。真正要保证的是 **π_h 与 π_0 分布间距
足够小**——harness 是"扶着学骑车"的**小扰动**，不是"改成四轮车"的换策略。镜子式 harness 天然
低复杂度、只触发模型**本就能产生**的觉察（latent capability elicitation），间距小、可内化；地图式
harness 注入模型产生不出的精巧解，间距大、不可内化。**这就是 h2（作弊）与 h3（扶持）的本质分界。**

### 1.3 精简的元认知分类：A / B / C

> **元认知 = 模型持续维护并更新对三件事的表征，并据此行动：①问题结构 ②自身策略有效性 ③自身资源边界。**

| primitive | 收纳条目 | 镜子该反射什么（触发面） |
|---|---|---|
| **A 建模与联想** | 环境/任务/问题抽象 · 经验规则归纳 · 相关问题关联/情景重现 | "你已观察到：试 X → 得 Y"，触发模型自己归纳规则/抽象/类比 |
| **B 监控与校正** | 失败模式觉察 · 反馈驱动策略修订 | "你最近 N 步状态没变 / 重复了同一动作"，触发模型自判失效并改 |
| **C 预算觉察** | 终局临近度（外：天黑/考试结束）· 自身资源（内：困/饿/context） | "还剩 3 步 / context 用了 80%"，触发模型自己权衡节奏 |

三者都是"关于**自己与自己处境**的模型"，领域无关。A/B/C 是设计触发器的三类模板；再往上抽象成
"一个循环"会丢失可操作性，停在此粒度。不同任务暴露的 primitive 不同（如失败循环类暴露 B+C，隐藏
规则类暴露 A）——**镜子的具体触发面依任务而定，见各载体文档**。

### 1.4 共同进化三阶段

| 阶段 | harness 由谁写 | 验收 |
|---|---|---|
| **S1 Bootstrap** | 外部强模型（400B+，走 API）按全局视角写镜子式 harness | 弱模型带 harness 成功率↑、且觉察落在模型 token 里 |
| **S2 Internalize** | 同上，但把 S1 轨迹训练进弱模型权重 | **丢掉 harness，弱模型能力不退化 + 学会自触发**（核心判据，见 §2） |
| **S3 Self-author** | **模型自己写/调整自己的 harness** | 自写 harness 效果 ≈ 外部 harness（共进化收敛） |

约束：(a) 即便 400B 写也必须写成**镜子**——强模型的风险恰是写出小模型产生不出的精巧策略，反而破坏
on-policy；400B 的价值是"知道该照哪面镜子"，不是"给更聪明的解"。(b) S3 严格 gated 在 S1→S2 验证
之后，否则无法归因。(c) S3 是 novelty 载体（§6），但工程上仍最后做。

---

## 2. S2 的双重内化目标：content vs trigger（核心，易错点）

> **"drop harness 后 solve-rate 不掉"是必要非充分判据**——它会把一个假内化当成真内化。

裸模型测试时真正要发生的链路是：

```
没有 mirror 提示 → 模型据历史/自身状态自触发 self-check → 生成自省 → 改策略
```

但若 S2 训练始终输入 mirror、只 mask 掉 harness 文本，模型极可能只学到
`看到 mirror → 生成一段自省 → 行动`——这不是"自己扶自己"，而是"被叫醒后会说自己醒了"。因此
**S2 必须拆成两个可分别验证的目标：**

| 目标 | 定义 | 指标 |
|---|---|---|
| **content internalization** | 有提醒时能写出**正确、属于自己 token**的觉察 | **AER** 高、**CR(echo)** 低 |
| **trigger internalization** | **无提醒**时自己知道"该反思了" | **STR** 从低→高 |

**S2 判据升级** = `drop-harness solve-rate 不退化` **且** `STR 显著上升` **且** `CR(echo) 保持低`。
只看 solve-rate 会漏掉"trigger 没内化"这个最隐蔽的失败。

**训练设计含义**（gate 到训练阶段才做）：S2 数据不能全是"mirror 在场"样本，至少两类混合——
(i) 有 mirror 样本：监督 content（模型自生成觉察+动作），mask 掉 mirror 文本；(ii) 抽掉 mirror 的
对照样本：在同一批失败步上移除 mirror，逼模型在"该反思却没人提醒"的状态上练自触发。**逐步撤走
mirror 的过程本身就是 trigger internalization 的课程**（与 Internalize-CoT-Step-by-Step 同构，见 §5.4）。

---

## 3. Harness 档位（领域无关的角色）

每个档是一个**领域无关的角色**；其在具体任务上的实现（触发信号、镜子文本、作弊求解器）依任务而定，
**sokoban 的实现见 [`docs/sokoban.md`](sokoban.md)**。

| 档 | 角色 | on-policy? | leak? | 训练价值 |
|---|---|---|---|---|
| **h1** | **无助基线 / π₀ 参照**：标准 agent I/O（规则 + 状态事实 + 合法动作 + 历史），**无镜子** | 是（π₀） | 否 | 参照系 |
| **h2** | **作弊负例（地图）**：注入任务解（如求解器的最优动作） | **否**（决策离开 token 流） | **是（被 leak_audit 标红 → 不可训）** | **反面对照**：证明"给答案内化不了" |
| **h3** | **主角：镜子**：失败信号触发的**事实性**觉察 nudge + 相依 notes；**不给解** | 是（小扰动） | 否 | **最易产 on-policy 成功轨迹**，内化目标 |
| **h3r** | **随机镜子消融**：与 h3 同 notes 通道，但触发时机与真失败**去相关** + **通用非诊断**文本 | 是 | 否 | 隔离"是否只要打断去反思就行" |

**h2 的设计价值**：它让"作弊学不进去"从断言变成**可测事实**——`leak_audit` 扫到注入的任务解后把
`eligible_for_rl=eligible_for_sft=False`，从反面立住 on-policy 论点。**架构约束**：作弊求解器只存在于
**harness**，绝不进 env（`games/api.py` 禁止 solver，`test_envs.py` AST 断言之）。

> h3 的**镜子内容依任务而定**：在 sokoban 上 h3 反射该任务真实失败模式（死锁/计划漂移/循环）的自检——见载体文档。

---

## 4. 指标（AER / STR / CR / SCR / leak_score）

觉察检测当前是**词法代理**（regex），是未来 LLM-judge AwarenessAuditor 的占位；AER/STR/CR 为方向性
指标，永远与硬行为指标（SCR、solve_rate、及任务专属的真进度指标）并看。实现见 `scripts/metacog_report.py`。

| 指标 | 定义（逐步聚合） | 方向 | 对应认识 |
|---|---|---|---|
| **AER** Awareness Elicitation | mirror 触发步中，模型**自己 token**含觉察陈述的比例 | 高好 | content internalization 前置 |
| **STR** Self-Trigger | **未触发的失败步**中模型仍自省的比例 | 训后升 | trigger internalization 基线 |
| **CR** Copy/Echo | 触发且有觉察的步中，觉察**逐字回声** mirror（6-gram 重现）的比例 | **低好** | 觉察须自生成非回声（§1.1 原则3） |
| **SCR** Successful Correction | mirror 触发步中，执行动作**真的推进任务**的比例 | 高好 | 觉察→行为恢复 |
| **leak_score** | 有 harness leak 的 episode 比例 | 低好（h2 应=1，其余=0） | 非替代保证 |

> 注意：SCR 的"推进任务"必须是**任务级真进度**，而非表层状态改变。任务专属真进度指标见载体文档
> （如 sokoban 用"箱在动"而非"玩家在动"）。

---

## 5. 系统与实现

### 5.1 模块图（judge 后 5 个，非 6 个）

`EnvAdapter → Harness(含 TriggerPolicy) → AgentLoop → Trace → TraceAuditor → SFTDataBuilder`

| 模块 | 落点 | 状态 |
|---|---|---|
| **EnvAdapter** | `games/api.py`(Game 契约) + 具体 env | ✅ |
| **Harness**（含触发策略） | `harness/`(base + 各档) | ✅ |
| **TriggerPolicy** | = loop 的 `StepSignals`(事实) + `Harness.assist`(决策)。**不单列**（单列会与 assist 重复） | ✅ |
| **AgentLoop** | `agent_loop.py`（非替代不变量：无合法动作则终止，绝不替换） | ✅ |
| **Trace** | `trace_schema.py` + loop 内联写记录 | ✅ |
| **TraceAuditor** | `leak_audit.py`(leak) + `scripts/metacog_report.py`(awareness) | 🟡 leak 已有；awareness 词法代理，待升 LLM-judge |
| **SFTDataBuilder** | `runner/select_trainable.py`(三筛) + **span-masking（缺口）** | 🟡 筛选已有；把 scaffold span 从 loss 掩掉 = 真缺口 |

**两个真缺口**：awareness 审计（LLM-judge 化）、SFT span 掩码。其余复用现成代码。

### 5.2 trace schema（精简；反对复杂表）

现有 `StepRecord` 已比"分字段填表"方案更 on-policy。**三条否决**：
- `assistant_spans{self_awareness, plan_revision, final_action}` —— **否决**：让模型分字段填表会改变
  输出分布=off-policy 污染，且正踩"填 self_awareness 槽而非真觉察"的坑。**模型只自然输出，
  `raw_output` 整段存；觉察/动作 span 由 Auditor 事后抽取。**
- `loss_mask{...}` 进 trace —— **否决**：是 SFT 构建产物，放 SFTDataBuilder 输出，保持 trace 训练无关。
- `scaffold_token_span:[..]` —— **否决**：token 偏移需日志时上 tokenizer，脆弱；SFT 构建时再算。

保留现有字段；**唯一待补** = primitive C 的两项事实 `steps_remaining`、`context_ratio`。

### 5.3 外部库承诺（落到具体库，不再罗列选项）

| 用途 | 选定 | 备注 |
|---|---|---|
| env | 先自写最小 env | **暂不上 TextArena**；扩多游戏时再引 [2504.11442] |
| masking 原语（S2 训练） | TRL `assistant_only_loss` / verl `loss_mask` | "注入镜子但不训练镜子"的落地保证 |
| self-imitation 起步骨架 | OFA-Sys/gsm8k-ScRel | rejection-sampling + 正确性过滤 + 路径去重 + SFT |
| GKD 升级（防漂移） | thunlp/OPD（verl-based） | 比 self-imitation 更 on-policy |
| 内化 curriculum | Internalize-CoT-Step-by-Step [2405.14838] | 对应 §2"逐步撤 mirror" |
| 训练栈 | 组内现成 llamafactory LoRA SFT | S2 起步；不预设 Oat/verl 重型栈 |

**工具决策**：当前阶段（采轨迹 + 核对觉察）极轻，只用 gym API + `metacog_report`；**先不碰 Oat/verl/
OPD**——它们是走 GKD/RL 时才需要的重型栈。

---

## 6. 相关工作与定位

**切入点是 agent 范式：用 agent harness 做自我觉察，训练后续逐步做。** 由此三条**同类边界（not-peer）判据**：

1. **只改 prompt、不训练权重**的工作 —— **不是同类**（in-context 不 stick，见下 Huang 2023）。
2. **训模型但不进化 agent scaffold**的工作 —— **不是同类**（缺 harness↔权重共进化）。
3. **不用 agent harness 提升模型元能力**的工作 —— **不是同类**。

核心思想相近者是**我们的研究基础/祖先，不是竞争对手**——正因为他们，我们才有研究基础。

**直接祖先（要学习/复现，当祖先引用）**
- **SCoRe**（DeepMind 2024, [2409.12917]）：多轮 online RL，把**自我纠正**从**纯自生成轨迹**内化进
  权重。**这是 MetaX 性质(b)"on-policy 内化"应用到单个元认知行为的现成实例。** 我们与它在这条轴上
  高度重叠；差异是：我们用 **agent harness 做"觉察"（比 self-correct 更一般的 A/B/C）**，并走向
  **自写 harness**。RISE [2407.18219]、GLoRe [2402.10963] 同属权重级自改进。
- **动机证据（立论基石）**：**"LLMs Cannot Self-Correct Reasoning Yet"**（Huang 2023, [2310.01798]）
  ——实证 in-context 内在自纠常**降分**。这正是"元认知不内化就蒸发、必须进权重"的直接证据（判据1）。

**逐 facet 已被占据（不能声称"首次内化元认知"）**
- 不确定性 Lin 2022 [2205.14334]；知识边界/拒答 R-Tuning [2311.09677]；**预算觉察 L1/LCPO
  [2503.04697]**（正对应 primitive C）。**共同局限：每个只硬编码一个 facet、手工设计目标**——MetaX 补的
  是"A/B/C 统一 + harness 触发 + 自写"。

**内化机制（STaR 家族，不新，我们复用）**：STaR [2203.14465] · Quiet-STaR [2403.09629] · ReST
[2308.08998] · ReST-EM [2312.06585]。

**自写 scaffold 已存在，但全部冻结权重、只在 prompt/code 层**：ADAS [2408.08435] · Gödel Agent
[2410.04444] · STOP [2310.02304] · PromptBreeder [2309.16797]。**DSPy** [2310.03714] 能蒸馏进权重但
非 on-policy、且不闭环到 student 自写。

**training-free 基线（对照组，证"不内化就蒸发"）**：Reflexion [2303.11366] · Voyager [2305.16291] ·
ExpeL [2308.10144]——按判据1，**不是同类，是上界基线**。

**Novelty 支点（唯一无直接前例）**：把**模型自写的元认知 scaffold** on-policy 内化进权重——scaffold
生成器与被内化策略是**同一份演化权重**；且"强(400B)作者 → 弱模型 on-policy 内化 → 弱模型接管自写"
这个交接。ADAS/Gödel 自写但冻结；SCoRe/STaR 内化但从不自写 scaffold；DSPy 蒸馏但不闭环自写。
**三者交集无单篇覆盖。** 诚实风险：这是**组合创新**（STaR×SCoRe×ADAS），审稿人会问"不就是 SCoRe+
自写 prompt 吗"——**举证责任全压在性质(c) 自写 harness 内化，它是唯一无直接前例的**，故 S3 是 novelty
载体（但工程上仍最后做）。

---

## 7. 实验协议与判据（领域无关）

**当前阶段目标（不训练）**：在一个载体上跑 {h1, h2, h3, h3r(, 任务专属镜子)} × N episodes，看标准
reward + 元认知指标，**核对 h3 觉察是否落在模型自己 token 里**——这是"能否内化"的前置，比通关率更重要。

**预注册判据（值得进入训练的门槛）**：
```
h3 > h1            mirror 有用
h3 > h3r           内容+时机的"靶向"有用（不只是打断）
AER 高 · CR(echo) 低   觉察是模型自生成
SCR 高（任务级真进度）  觉察能转成行为恢复
leak：镜子档=0, h2>0   非替代（h2 作为作弊负例被正确标红）
```
若 h3 ≈ h3r，则"镜子"未胜过通用唠叨，"状态相依元认知"主张在此任务上**尚未成立**——**先消融不先训练，
就是为避免把假内化训进权重。**

> **载体上的具体实验、轨迹分析、诊断与迭代见 [`docs/sokoban.md`](sokoban.md)。** 一个反复出现的教训：
> 判据表面成立（h3>h1）也可能是**采样方差 + 能力 confound**——必须用逐 episode 机制核查 + 任务级
> 真进度指标 + 轨迹反推来证伪，否则会把假内化训进权重。

### 7.1 当前状态与下一步（2026-07-05：测量 > 内容）
> **订正（2026-07-05 深夜）**：下文『难度带成立（solve≈0.38）』是 4096 去混淆前的旧状态；二次审计证难度带主要
> 是 max_tokens 截断 artifact，且 4096 在 L4/L5 仍 99% 截断。当前状态/计划以 `sokoban.md` §0 与 `next_steps.md` 为准。


sokoban 载体已推进到"难度带成立（h1 solve≈0.38 且随难度单调下降）+ harness 刷屏 bug 修复"，
但 §7 的预注册判据**暂时无法评估**——原因正是上面警示的采样方差，且量级远超预期：

- **噪声底实测**：h1（harness 不变、同 seed、同配置）两轮之间 **18/60 个 episode 成败翻转**；h2 23/60。
  而各臂差异只有 h3−h1≈±0.08≈5/60。→ temperature=0.7 未固定采样种子下，run-to-run 噪声**淹没** harness 效应。
- 因此 iter7"h3 帮 h1"、iter8"h3 害 h1"**都在噪声里，均不可作结论**；yoked h3r 也因干预率是轨迹的内生结果而未对齐。

**先修测量，再谈内化**（不是先训练、也不是先换载体）：
1. **固定采样种子**：`ModelClient` 按 episode seed 派生 vLLM `seed`，各臂共享同一基础 rollout，首次 harness 干预前
   h1/h3 轨迹逐字节相同 → 臂间差异 = harness 而非采样。（已实现，`run_real` 默认开。）**实测 seeded 把 h1×2 同 seed 翻转 30%→17%，未清零**（vLLM 连续批处理残余非确定性）→ **真正配对建议 temperature=0 贪心**，或 seeded + 大 n。
2. **加 n 到 ≥30/关卡**（180/臂，约 4h/四臂）取统计功效。
3. **真 yoked h3r**：固定种子下按 h3 的触发步回放，做到时机/剂量全同、只变内容的干净内容消融。

只有 §7 判据在**低方差 + 足够 n** 下重测通过，才进入训练或第二载体。**在此之前扩张到 wordle = 在新游戏上复制同一
噪声问题。** 详见 [`docs/sokoban.md`](sokoban.md) §0/§4/§6。

---

## 8. 开放问题

1. **S1 外部强模型 API**：哪个 400B+ 可用？额度？（本地无 400B）
2. **觉察 token 的自动判定**：AwarenessAuditor 从词法代理升到 LLM-judge 的具体协议。
3. **共进化收敛度量（S3）**：自写 harness 与外部 harness 的等价性怎么量化（触发率/成功率/间距趋近）。
4. **训练方法最终选型**：self-imitation vs GKD，取决于觉察是否稳定内化——按轨迹数据定。
5. **载体选择**：sokoban 未被判死——iter8 表明当前不是能力/内容瓶颈而是**测量未就位**（采样噪声 18/60）。
   结论待 iter9 固定种子 + 高-n 重跑；只有 §7 判据在低方差下证伪，才转第二载体（Wordle）。
