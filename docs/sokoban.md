# Sokoban — MetaX 的首个载体

> 本文承载 **sokoban 专属**内容：环境、各 harness 档的 sokoban 实现、真进度指标、轨迹分析与实验
> 迭代。领域无关的范式 / 系统 / 相关工作见 [`metax_design.md`](metax_design.md)。

## 0. 为什么先用 sokoban（及其局限）

sokoban 暴露 primitive **B（失败循环：反复推不动 / 原地打转）** 与 **C（步预算有限）**，且状态持续
变化、需跨步空间记忆——是暴露"监控与校正"的最小载体。

**诚实局限（iter1 已坐实，见 §5）**：在 Qwen3.6-35B-A3B 上，sokoban 的**主瓶颈是空间规划能力**
（推导并守住"重定位→推箱"的多步计划），不是元认知缺失。这让"镜子"缺乏可发挥的杠杆——是选载体时
必须正视的 confound。隐藏规则类（Mastermind/Wordle）暴露 primitive A 且失败模式=不用反馈，镜子更
对症，是候选的下一载体。

## 1. 环境（`games/sokoban.py`）

- **契约**：实现 `games/api.py::Game`；`reset(seed)` 确定性，`step` 推进，`simulate` 纯前瞻（只报结果，
  不打分/排序/推荐），**无 solver/BFS/planner**（`test_envs.py` AST 断言）。
- **状态**：`obs.state = {grid, player:[r,c], boxes:[[r,c]], targets:[[r,c]]}`；`info` 带
  `boxes_on_target/num_targets/solved/level`。render = ASCII grid。
- **动作**：`up/down/left/right`（全集恒为合法子集；非法/推墙=消耗回合的 no-op）。
- **奖励**：每步 `-0.1`，通关 `+1.0`。solved = 每个 target 都被箱覆盖。
- **关卡**：**3 个手写自定义 level**，`reset(seed)` 按 `seed % 3` 选关：
  - L0：单箱 5×5，2 步平凡。
  - L1：单箱 6×6，箱 (2,2)→目标 (3,3)，**需两次正交推 + 中途重定位**（甜点区）。
  - L2：双箱，能力地板。
- **已知不足**：自定义 3 关、难度双峰（平凡/过难），只有 L1 落"甜点区"。→ 建议引入**标准分级集
  （DeepMind Boxoban / microban）**做难度控制与样本量。

## 2. 坐标事实（`harness/h1.py::_sokoban_facts`，轨迹反推的修复）

prelim/iter1 轨迹显示模型连最简单关都因**反复 re-parse ASCII、算错坐标**而失败。但 `obs.state` **本就带**
`player/boxes/targets` 坐标——旧 harness 丢掉、逼模型从 ASCII 重算。**修复**：直接把 env 已算好的坐标
呈现给模型（h1/h3/h3s 共用）；坐标是**世界状态的事实（感知）**，非动作推荐，仍在"facts not hints"内，
移除了**遮蔽元认知信号的能力 confound**。

**二次修复**（iter1 发现）：模型站在目标上时，旧文本同时列 "you at X / target at X"，被读成"矛盾"。现
`_sokoban_facts` 标注 render 图例 + 声明"target 是固定目标格，被占据仍是 target"，并给"you 在目标上"提示。

## 3. Harness 各档的 sokoban 实现

| 档 | sokoban 实现 |
|---|---|
| **h1** | 规则 + `_sokoban_facts`（坐标）+ 合法动作 + 最近 (动作→reward) 历史；无镜子 |
| **h2** | harness 内置 **BFS 求解器**（over `(player, frozenset(boxes))`，关卡小、瞬时），注入 `Recommended action: <move>` → `leak_audit` 标红 → 不可训 |
| **h3** | 触发信号 = `no_op`（上一步没改变棋盘）/ `no_progress`（连续 ≥2 步没变）；触发时注入事实性 nudge + 相依 notes（槽位 POSITIONS / LAST）；不给动作 |
| **h3r** | 与 h3 同 notes 通道；触发时机按 (step+board) 哈希伪随机（与真失败去相关，footprint 相当）+ 通用非诊断反思文本 |
| **h3s** | **sokoban 专属镜子**（见 §4） |

## 4. h3s — sokoban 专属镜子（对症 plan-drift）

iter1 诊断：真失败是**计划漂移**（模型陈述对的子目标却行动偏离），通用 h3 的"你没动、重读"不对症。
h3s 反射**任务级**自我状态（仍"镜子非地图"）：

1. **box-fixation（B）**：连续 `K=3` 回合**无箱移动**才触发（任务级 stuck，替代玩家级 no-op），促发
   模型自查"哪个箱 / 哪个目标 / 是否站在推方向的对侧"——**不给动作**。
2. **deadlock（B）**：箱进死角（两垂直方向抵墙且不在目标）→ 反射"此箱再也到不了任何目标"的不可逆失败事实。
3. **承诺式子目标 notes（A）**：槽位 `ASSIGN`（哪个箱→哪个目标）/ `NEXT-PUSH`（下一步推哪个箱、朝哪）/
   `APPROACH`（要站的格子，模型自己推导）——逼模型**写下并守住**它总丢的计划；值全由模型自撰（on-policy）。

**风险（待调）**：若模型长期推不动箱，box-fixation 近乎每步触发 → 变常驻轨（distribution gap 大）。
stub 下 intervention≈0.79 已暴露；需调 K 或加触发频率上限。

## 5. sokoban 专属真进度指标

标准 `state_changed`/SCR 会因**玩家挪动**就置真，高估进度。sokoban 的**真进度 = 箱在动**
（`scripts/box_progress.py`）：`boxMove%`（推箱步占比）、`postTrig_boxMove%`（镜子触发后下一步是否推箱）。
这是判断"模型是否用镜子推进任务"的关键。

## 6. iter1：结果与诊断（2026-07-03，h1/h2/h3/h3r × 24 ep，坐标事实修复后）

**按关卡拆开**（seed%3；同 seed 跨臂配对）：

| level | 难度 | h1 | h3 | h3r | h2(作弊) |
|---|---|---|---|---|---|
| 0 | 2 步平凡 | 1.00 | 1.00 | 0.88 | 1.00 |
| 1 | 需两次正交推+重定位 | **0.00** | 0.38 | 0.25 | 0.88 |
| 2 | 2 箱 | 0.00 | 0.00 | 0.00 | 0.62 |

聚合 h3(.46) > h3r(.38) > h1(.33)、leak 全 0、h2 leak=1。**但机制核查推翻"insight 已成立"**：

- **effect ≈ 采样方差**：level-1 的 h3 赢 3/8，其中 **2 局镜子零触发**（裸模型 temp=0.7 撞出解，h1 只是 8
  局全没撞上）；**镜子可归因的成功只有 1 局**。n=8 太小。
- **模型没在用镜子推进**：box-move 率 h1=4.1% / h3=7.2% / h2(oracle)=10.1%；**h3 触发后下一步 box-move
  仅 1.9%**——镜子响后模型重读并挪玩家，几乎不推箱。
- **轨迹反推**：h1 seed3001（level1）step2 已正确推理"要把箱右推我得站到 (2,1)"，**下一步却往右挪进
  死角**——陈述了对的计划、行动却漂移。h2(oracle)解 0.88，说明**给出动作就能执行**——瓶颈在"推导/守住
  计划"，不在规则或执行。

**能力 vs harness 设计（回答"是模型不行还是 harness 不行"）——两者都有，能力为主**：
- **能力（主）**：模型能说对局部机制，却无法把"重定位→推箱"多步串起来、行动偏离自陈计划（plan-drift）。
- **harness 设计（次，可修）**：(a) 通用镜子只治循环、不治守不住计划；(b) no-op 跟玩家移动、非箱进度；
  (c) 坐标呈现 bug（已修，见 §2）。

**已落地修正**：坐标呈现修复（§2）+ 新增 h3s（§4，对症 plan-drift）。

**诚实判据**：insight 在 sokoban 上**尚未证明**（方向为正但被采样方差与能力 confound 淹没，镜子未转化为
箱进度）。**下一测试 = h3s vs h3 vs h1**（§7）：若 h3s 显著抬升 box-move 率与 level-1 solve、且觉察落在
模型 token（AER↑/CR↓），才说明"对症的任务级镜子"能激发元认知；否则确认瓶颈=不可被镜子内化的规划能力，
主力载体转 Mastermind/Wordle。

## 7. iter2：h3s vs h3 vs h1（2026-07-03，× 24 ep，坐标呈现已修）

| level | h1 | h3 | h3s | 说明 |
|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.88 | h3s 的多余触发反而略降 |
| 1 | 0.12 | 0.38 | **0.38** | **h3s 未胜 h3**（都 3/8）|
| 2 | 0.12 | 0.00 | 0.00 | 能力地板 |
| 总 solve | 0.42 | 0.46 | **0.42** | h3s 追平 h1、略低于 h3 |

**真进度（箱在动）**：boxMove% h1=5.6 / h3=6.5 / h3s=7.2；**触发后下一步 boxMove% h3=0.0 / h3s=1.8**——
镜子仍几乎不转化为推箱。**intervention_rate h3=0.29 → h3s=0.70**：box-fixation（K=3）近乎每步触发，
**h3s 退化成常驻轨**（此前标注的风险坐实，违背"小扰动"）。

**元认知指标**：

| | h1 | h3 | h3s |
|---|---|---|---|
| AER（觉察激发，高好） | 0 | 0.375 | **0.426** |
| **CR（回声，低好）** | 0 | 0.538 | **0.147** |
| SCR（成功纠正） | 0 | 0.423 | 0.625 |
| leak | 0 | 0 | 0 |

**唯一真赢：CR(echo) 0.54 → 0.15**——**承诺式子目标 notes 让觉察成了模型自己的 token，不再复读镜子**
（对 on-policy 内化论点有意义，即便 solve 没动）。AER 也略升。

### 7.1 iter2 判读（诚实）

- **h3s 的主假设失败**：对症 plan-drift 的任务级镜子**没抬升 solve**（追平 h1、追平 h3 的 level-1），
  触发后箱进度仍 ~2%，且 box-fixation 变常驻轨（interv 0.70）。
- **决定性证据**：连"deadlock + box-fixation + 承诺式子目标"这样精准的 sokoban 专属镜子，都无法让 35B
  推动箱——它会重读、重新规划、仍然漂移。**镜子能提升觉察质量（CR↓/AER↑），但造不出规划能力。**
- 噪声仍大：h1 level-1 从 iter1 的 0.00 跳到 0.12（seed3022 5 步干净解），n=8 太小。

### 7.2 结论与下一步（据 iter1+iter2）

**sokoban 瓶颈 = 空间规划能力，不是元认知**——已被两轮实验 + 轨迹 + 真进度指标 + 精准对症镜子多重坐实。
镜子在此任务上"无杠杆"：它能把觉察打磨成模型自己的 token（CR 从 0.54→0.15 是干净的 elicitation 证据），
但觉察转不成推箱能力。

1. **主力载体转隐藏规则类（Mastermind/Wordle）**：失败模式 = 不用反馈（primitive A/B），镜子对症、
   无空间规划 confound——这才是能正面检验"镜子→觉察→策略修正→解题"的地方。
2. **sokoban 降级为"镜子救不了能力"的负例参照**保留（h2-oracle 解 0.83 证明可解且可执行，缺的是规划）。
3. 若坚持 sokoban：需(a) 标准分级关卡 + n≥40 做显著性；(b) box-fixation 触发**大幅稀疏化**（K 提高/频率上限），
   否则 h3s 是常驻轨，破坏 on-policy。但即便如此，能力瓶颈不解，预期收益有限。

**可迁移的方法论收获**（不依赖 sokoban 成败）：逐 episode 机制核查 + 任务级真进度指标（箱在动）+ 轨迹反推
+ CR(echo) 作为"觉察是否自生成"的度量——这套 audit 拦住了"h3>h1 聚合假象"，是 MetaX 判据的关键工具。

## 8. 复现

```bash
export SHA_MODEL_NAME=qwen36-35b-a3b SHA_MODEL_BASE_URL=http://localhost:18891/v1 SHA_MODEL_API_KEY=EMPTY
.venv/bin/python -m self_harness_agent.runner.run_real \
  --games sokoban --conditions h1,h3,h3s,h2,h3r --episodes 24 --max-steps 25 --out-dir workspace/reports/X
.venv/bin/python scripts/per_level.py     workspace/reports/X h1,h3,h3s      # 分关难度
.venv/bin/python scripts/box_progress.py  workspace/reports/X h1,h3,h3s,h2   # 真进度=箱在动
.venv/bin/python scripts/metacog_report.py --dir workspace/reports/X --conditions h1,h3,h3s
.venv/bin/python scripts/episodes.py      workspace/reports/X 1              # 逐 episode 机制核查
.venv/bin/python scripts/one_ep.py        workspace/reports/X <seed> h3      # 单条轨迹逐步
```
