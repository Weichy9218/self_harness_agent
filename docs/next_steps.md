# 下一步计划与交接（2026-07-06，Phase A–D 全部跑完 / 决策点：载体选择）

自包含交接。**本轮把 Phase A(scaffold修复)→B(干净基线)→C(纯镜子h3)→D(四臂对比) 全跑完，在可信数据上得到元认知镜子在 sokoban
的决定性结果：无决定性提升，机制=模型本就自省(觉察非瓶颈)。§7 判据未过 → 不进入训练，需定载体方向。** 范式见 `metax_design.md`，
sokoban 细节见 `sokoban.md`，怎么跑见 `run.md`，迁移调研见 `reference.md`，架构见 `agent_base.md`。

---

## 1. 本轮做完的事（Phase A–D）

- **Phase A（scaffold 修复，已 commit）**：Edit B（去 prose-salvage→100% model-authored）；剥 think（`_strip_think` 按最后 `</think>` 切，
  raw 存 trace）；接通 notes 通道（旧代码恒 None）；`LoopConfig`；`--max-tokens 8192`。55 测试绿。
- **Phase A.5（cleanup + review + agent_base.md 重写）**：env 带 level、scripts 修 6 关分组、`select_trainable` 去死代码、
  agent_base.md 加 deferred 迁移节；`--timeout` flag（修 L5 8192 超时）。
- **Phase B（干净基线，n=20/关，0 error）**：`parse_repair=0`、`model%=1.0` 全关。干净 solve：**L2=0.65、L5=0.70（有 headroom），
  L4=1.0（天花板）**——推翻旧"难度带单调"。closure=0.90（=良性 runaway 截断，Edit B 后不再是污染）。14 个干净失败=Phase C 原料。
  失败模式=**游走/反复重规划不推进箱**（元认知监控失败），非死锁。
- **Phase C（纯镜子 h3，已 commit f1e80a8）**：据干净失败重写 h3 提示为**纯自身状态事实**，删方法漂移。leak-clean。
- **Phase D（四臂对比，n=20/关，`workspace/reports/phaseD`）**：见 §2 结果。

## 2. Phase D 结果（可信数据，§7 判据未过）

| | h1 | h3 | h3r | h2 |
|---|---|---|---|---|
| solve | .925 | .950 | .917 | 1.00 |
| **STR 自触发** | **.94** | .87 | .77 | — |
| AER | — | .87 | .80 | — |
| **CR 回声** | — | **.54** | .05 | — |
| leak | 0 | 0 | 0 | **1.0** |

- **solve：h3 比 h1 仅 +3/120，在噪声底内**（seeded 配对翻转 8 救 5 砸，仅 4 救真触发）。有信号的只 L2。
- **机制（真发现，比 solve robust）**：`STR(h1)=0.94`——无镜子时模型**本就 94% 自己写出觉察**。**觉察不是 sokoban 的瓶颈，有效空间行动才是；镜子冗余。**
- **`CR(h3)=0.54`**：h3 陈述式提示高度可回声，触发时半数在复述诊断而非自生成（违 §1.1 原则3）。h3r 通用 nudge CR=.05。
- 干净且 h3 不再有害（旧污染数据 h3 塌 L2；现 h3 L2=17≥h1=14）——Edit B+剥think+纯镜子 修好了刷屏/截断之害。但假设没过门。

## 3. 决策点（需用户定，勿自行进训练）

1. **不进入训练**（§7 未过，metax §7"先消融不先训练"）。
2. **载体选择（metax §8 开放问题）**：sokoban 失败是能力非觉察（STR 0.94），镜子无可 elicit。候选：
   - **转 Wordle**：失败=不整合反馈（真 A/B 元认知失败，觉察可能真缺）——但需先做 Wordle scaffold 重设计
     （`repetition_penalty` 破重复循环 + 闭合词表如何传达不诱导枚举），见 `sokoban.md` §9 / memory `wordle-scaffold-dump-contamination`。
   - **或留 sokoban 但改镜子形态**：改**不可回声**（只 surface 原始信号数值 / 反射"已重复同一计划 N 轮"的历史事实而非诊断句）+
     让触发覆盖"游走式"失败（当前 looping 要求精确状态重访，对访问新状态的游走 under-fire，只触发 37/120）。预期上限仍受 STR=0.94 限制。
3. **训练迁移**（若换载体后判据过了才做）：见 `agent_base.md` §10（env→RAGEN、verl 逐 span mask、`<answer>` 协议、TRL SFT）。

## 4. 参考

- **数据**：`workspace/reports/phaseB`（干净 h1/h2 基线+失败集）、`phaseD`（四臂）、`smoke_A`/`smoke_B`（Phase A 验收）。
- **分析脚本**（`workspace/`）：`phaseB_analyze.py`、`phaseD_analyze.py`（§7判据+配对）、`probe_close.py`/`fail_trunc.py`（截断诊断）；
  `scripts/`：`metacog_report.py`（AER/STR/CR/SCR）、`box_progress.py`（任务级 box-SCR）、`per_level.py`。
- **memory**：`sokoban-mirror-null-clean-str-high`（本轮结论）、`sokoban-scaffold-fix-think-notes-editb`、
  `sokoban-token-starvation-not-capability`、`measurement-before-harness-effect`。
- **commits**：Phase A `27c9d93`、cleanup `1395217`、timeout fix、Phase C `f1e80a8`（均在 origin/main）。
