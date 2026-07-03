# Sokoban — MetaX 的首个载体

> 承载 **sokoban 专属**内容：环境、harness 实现、真进度指标、实验迭代。领域无关的范式/系统/相关工作见
> [`metax_design.md`](metax_design.md)。

## 0. 定位与局限

sokoban 暴露 primitive **B（失败循环）** 与 **C（步预算）**。但 iter1/iter2 已坐实：在 Qwen3.6-35B-A3B 上
**主瓶颈是空间规划能力**（推导并守住"重定位→推箱"的多步计划），不是元认知——纯"你卡住了、重读"式镜子
在此**没有杠杆**。故本载体的镜子（h3）**聚焦到 sokoban 策略层的自检**（见 §4），并诚实接受一个张力：
它已不是纯"领域无关元认知提示"，而是把 primitive B（监控/校正）**实例化到 sokoban 的真实失败模式**
（死锁、计划漂移、循环）。若这样都无效，则确认瓶颈=不可被镜子内化的能力，主力载体转隐藏规则类
（Mastermind/Wordle）。

## 1. 环境与轨迹

- **`games/sokoban.py`**：`reset(seed)` 确定性，`step`/`simulate`（纯前瞻，无 solver）；`obs.state =
  {grid, player, boxes, targets}`，`info` 带 `boxes_on_target/num_targets/solved/level`。
- **动作** `up/down/left/right`；**奖励** 每步 -0.1、通关 +1.0。
- **关卡**：3 个手写 level，`seed % 3` 选关（L0 单箱平凡 / L1 单箱需两次正交推+重定位=甜点区 / L2 双箱=能力地板）。
  自定义、非标准、难度双峰 → 建议引入 **Boxoban/microban** 标准分级集。
- **轨迹保存位置**：`workspace/reports/<run>/sokoban_<arm>.jsonl`（**逐步全量 trace**，gitignore）。
  分析脚本见 §6。

## 2. 坐标事实修复（`harness/h1.py::_sokoban_facts`）

轨迹反推发现模型因**反复 re-parse ASCII、算错坐标**而失败，且站在目标上时把 "you at X / target at X"
读成"矛盾"。修复：直接呈现 env 已算好的 `player/boxes/targets` 坐标 + render 图例 + 声明"target 是固定
目标格"。坐标是**感知事实**非动作推荐，仍在"facts not hints"内，移除了遮蔽元认知信号的能力 confound。
h1/h3 共用。

## 3. Harness 档位（sokoban 实现）

| 档 | sokoban 实现 |
|---|---|
| **h1** | 规则 + 坐标事实 + 合法动作 + 历史；无镜子（π₀ 基线）|
| **h2** | harness 内置 **BFS 求解器** 注入 `Recommended action:<move>` → leak_audit 标红 → 不可训（作弊负例）|
| **h3** | **sokoban 策略元认知镜子**（§4）|
| **h3r** | h3 的随机/通用消融：伪随机触发 + 通用反思文本 + 通用 scratchpad（隔离"是否只要打断即可"）|

> 只保留这四档；此前的 h3s 已并入 h3（认知合并，不再多版本）。h3r 与 h3 是**明确对比关系**（靶向 vs 随机）。

## 4. h3 = sokoban 策略元认知镜子

**三条核心 sokoban 元认知**（设计脊柱）：
1. 要建模的是**箱—目标—通路**三者关系，不是玩家位置；**唯一真进展是"箱到达目标"**，挪玩家不算。
2. **每次 push 都可能改变可解性** → push 前后做 **deadlock / reachability 审计**（箱被推到墙角=永久失败）。
3. **箱结构长时间不变 / 反复操作同一局部 = 在循环，不是在思考。**

**触发（只在关键时刻，避免常驻轨）**：
- `deadlock`：某箱被推进死角（两垂直方向抵墙且不在目标）→ 反射"此箱再也到不了任何目标，考虑放弃该分支"。
- `looping`：连续 K=3 回合无箱移动**且**在重访状态（真循环），或硬阈值 6 回合无箱移动。

**镜子文本 = 引导思考的自检问句**（不给动作，leak 干净）：如"你在挪玩家而非推箱；哪个箱送哪个目标、走哪条路？
你是否站在推方向的**对侧**，好让这一推把箱**推向目标而非墙角**？"

**notes 协议**（模型自填，harness 只给空槽）：`MAP`（箱↔目标+路径）/ `NEXT`（下一步推哪个箱、方向、要站的格）/
`SAFETY`（这一推会否角落化该箱/封死别的箱/切断自己通路）。→ 直接落地上面三条元认知。

**与"纯镜子"的张力（诚实）**：h3 现在带 sokoban 策略（如"别把箱推进角落"）。它仍是自检问句、不给具体动作、
leak 干净；但内化的可能是"sokoban 策略"而非"通用元认知"——这正是要在结果里辨析的（若 h3≈h3r，则策略内容
没帮上；若 h3>h3r，则靶向的策略自检起效）。

## 5. 真进度指标：箱在动

标准 `state_changed`/SCR 因**玩家挪动**就置真，高估进度。sokoban 真进度 = **箱在动**
（`scripts/box_progress.py`）：`boxMove%`、`postTrig_boxMove%`（镜子触发后下一步是否推箱）——判断"模型是否
用镜子推进任务"的关键。

## 6. 实验迭代

**iter1/iter2 诊断结论**（h1/h2/h3(旧通用)/h3r/h3s，各 24 ep）：
- 坐标修复后聚合 h3>h1，但**逐 episode 核查=采样方差**：h3 的 level-1 胜局多为镜子零触发的运气解；镜子
  **触发后箱进度仅 ~2%**（模型重读后挪玩家、不推箱）。
- h1 seed3001 轨迹：step2 已正确推理"要右推得站 (2,1)"，**下一步却往右挪进死角**=**计划漂移**。h2-oracle 解
  0.83 → 给动作就能执行，**瓶颈在推导/守计划**。
- 旧 h3s（box-fixation+deadlock+子目标 notes）：**没抬升 solve**、intervention 冲到 0.70（常驻轨）；**唯一真赢
  CR(echo) 0.54→0.15**（承诺式 notes 让觉察成模型自己的 token）。
- **结论**：sokoban 瓶颈=空间规划能力；镜子能提升觉察质量（CR↓），造不出规划能力。据此重写 h3（§4：更稀疏
  触发 + 策略自检）。

**iter3（新策略 h3 vs h1 vs h3r，24 ep）——负结果，且是三轮里最有说服力的一次**：

| | h1 | h3(策略镜子) | h3r |
|---|---|---|---|
| 总 solve | **0.46** | 0.42 | 0.46 |
| level-1 solve | **0.38** | 0.25 | 0.25 |
| boxMove% | 6.0 | 8.0 | 8.9 |
| postTrig boxMove% | – | 3.1 | 16.1 |
| intervention | 0 | **0.64** | 0.29 |
| CR(echo,低好) | 0 | 0.29 | 0 |

- **策略镜子没胜过基线，反而略低**（level-1 0.25 < h1 0.38）。逐 episode 看：h3 在 level-1 的失败局里
  **每局触发 16–21 次**策略自检（死锁/重分配/推方向对侧/别推角落），模型照答，**仍解不出**——精准的
  策略提示喂到脸上也没用。
- **触发仍是常驻轨（0.64）**：模型推不动箱时"箱结构长期不变+重访状态"几乎恒真，稀疏化没成功——**这本身
  就是"任务超出模型能力"的证据**（无处不卡）。
- 有变化的只是**行为表层**：box-move 6→8%、CR(echo) 0.29（问句式自检确实压低了复读）、SCR 高——**镜子
  改了行为，但改不出规划能力**，所以不转化为 solve。

**三轮总结论（conclusive）**：pure 元认知镜子、任务专属策略镜子，都无法让 Qwen3.6-35B-A3B 在 sokoban 上
多解题。**瓶颈是空间规划能力，不是元认知，也不是 harness 措辞**——已被坐标修复、真进度指标、逐 episode
核查、精准策略镜子四重证伪。sokoban 在此模型规模下**无法正面检验"镜子→觉察→策略修正→解题"**。

**决定**：sokoban 保留为"镜子救不了能力"的**负例参照**（h2-oracle 解 0.83 证明可解可执行、缺的是规划）；
**主力载体转隐藏规则类（Mastermind/Wordle）**——失败模式=不用反馈（primitive A/B），镜子对症、无空间规划
confound。可迁移收获：逐 episode 机制核查 + 任务级真进度指标（箱在动）+ CR(echo) 度量，这套 audit 三次拦住了
"h3>h1 聚合假象"，是 MetaX 判据的关键工具。

## 7. 复现

```bash
export SHA_MODEL_NAME=qwen36-35b-a3b SHA_MODEL_BASE_URL=http://localhost:18891/v1 SHA_MODEL_API_KEY=EMPTY
.venv/bin/python -m self_harness_agent.runner.run_real --games sokoban \
  --conditions h1,h3,h3r,h2 --episodes 24 --max-steps 25 --out-dir workspace/reports/X
.venv/bin/python scripts/per_level.py    workspace/reports/X h1,h3,h3r   # 分关难度
.venv/bin/python scripts/box_progress.py workspace/reports/X h1,h3,h3r   # 真进度=箱在动
.venv/bin/python scripts/metacog_report.py --dir workspace/reports/X --conditions h1,h3,h3r
.venv/bin/python scripts/episodes.py     workspace/reports/X 1           # 逐 episode 机制核查
.venv/bin/python scripts/one_ep.py       workspace/reports/X <seed> h3   # 单条轨迹逐步
```
