# 下一步计划与交接（2026-07-05 深夜，审计 + Phase A scaffold 修复后 / 取代"去混淆版" next_steps）

给新 rollout 的自包含交接。**本轮最重要的事：对 `deconfound_sokoban_4096` 做二次审计，推翻了"4096 已去混淆 / Edit B
安全 / h1@0.87 是干净基线"的判断,并落地了一批 scaffold 修复(剥 think + 接 notes + Edit B + LoopConfig),把实验
gate 在 token 真修好之后。** 范式见 `metax_design.md`,sokoban 细节见 `sokoban.md`(§0 已加订正),怎么跑见 `run.md`,
agent 架构见 `agent_base.md`。审计脚本 `workspace/{audit_sok,audit2,audit3}.py`。

---

## 1. 本轮做了什么

**A. 二次审计(推翻"去混淆版"的状态判断)**
- **4096 根本没修好硬关卡截断**:281 个 parse_repair 步里 **279(99%)从没写出 `</think>`**——思考被 4096 token 硬截断,
  不是格式错。按关卡 parse_repair:L4=19%、L5=18.5%、L2=11%,L0/L1/L3 仅 1–3%。"残留 4%"是被易关卡稀释的均值。
- **Edit B 在旧 stack 上不安全**:h1 的 52 个 solved 里 24 个含 ≥1 parse_repair;**L4=7/8、L5=4/5**。直接跑 Edit B 会把
  "截断→捞词"变成"截断→reprompt→episode 死亡",在 L4/L5 造新的截断死亡带 = 重犯 scaffold 错。
- **8 个"死锁"失败被误读**:全是 `max_steps`+高 state_change(17–40/40)。旗舰 seed 3028 实际 36/40 在动、h3 多给 token
  后 24 步就解;seed 3010 有 29/40 步是 parse_repair。**据这些污染轨迹设计 h3 = 对着失真镜像设计。**
- **镜子效应 null-to-negative**:h1/h3 逐 seed 10 翻转(5 救 5 砸,全在噪声底);其中 3 个"救"镜子根本没触发(纯采样噪声);
  触发过镜子的 22 个 episode 里 **h1 独解 5 > h3 独解 2**——镜子一点火反而更差(大概率吃 token 加剧截断)。

**B. Phase A scaffold 修复(纯代码,55 测试绿)**
- **Edit B**(`base.py::_extract_action`)去 prose-salvage:无显式 `Action:`/无 bare-token 末行 → `action=None`。保留,但
  **gate 在 token 修好后**才跑实验。
- **剥 think**(`agent_loop.py::_strip_think`):存入 context 的 assistant 轮只留 `</think>` 后答案;**trace `raw_output`
  仍存完整 think(训练数据不丢)**。旧 bug=含 `<think>` 的完整 raw 全量进 context(8192 下每轮 ~18k 字符挤爆历史)。
- **接 notes**:旧代码恒 `notes=None`、`extract_notes` 从没被调用。现每轮提取 `<notes>` 存 history 并回注为模型自有
  token,`injected_texts` override 排除它(不误报 leak)——做紧凑跨轮记忆替代 think。
- **LoopConfig** dataclass(ctx预算/keep_recent_turns/max_reprompts/strip_think/carry_notes);loop 保持 game/harness 无关,
  任务差异落 config+harness。`run_real --max-tokens` 默认 **8192**、新增 `--keep-recent-turns`、cfg 入 `run_meta`。
- **共享输出协议**(效率提示+`<notes>`约定)静态、h1/h2/h3 同款 → 不差异化臂。

---

## 2. 必须继承的发现(教训,最重要)

1. **归因顺序(再次坐实)**:scaffold(**token 预算 / think-context / 动作解析**)→ harness 内容 → 测量方差 → 最后才是
   模型能力。1024 那层排除了,但"4096 已够"这层没排除,就把"Edit B 安全""8 个死锁失败"推错了。**断言前先看
   `</think>` 闭合率 + parse_repair 分布 + 动作是否 model-authored。**
2. **"去混淆"的正确判据 = L4/L5 `</think>` 闭合率≈100% + parse_repair≈0**,不是聚合 solve(聚合被易关卡稀释)。
3. **h3 从干净失败设计,不从现有数据**。现有 8 个失败是 max_steps+截断+salvage 污染,deadlock 是误读。
4. **角色定案**(据用户):h1=事实基线(通用 sokoban 原则在此)、**h2=oracle**(BFS 强指导,leak 负例上界)、
   h3=h1+元认知镜子(只反射自身状态、去方法漂移)、h3r=yoked。
5. **数据认 `run_meta.json` 不认工作树**(启动后改代码不影响已跑进程;cfg 已入 run_meta)。

## 3. 当前状态

- **代码**:Phase A 全落地(`agent_loop.py`/`harness/{base,h1,h2,h3}.py`/`runner/run_real.py`);`pytest` **55 绿**
  (52 旧 + 3 新:think-strip / notes round-trip / LoopConfig)。各文件 `.bak` 在。
- **数据**:`deconfound_sokoban_4096`(旧,截断污染,仅作审计对象,勿作基线);`smoke_A`(Phase A 验收 smoke)。
- **h3 内容未动**:现 h3 的镜子文本仍带方法漂移("which box/opposite side/along what path"),**Phase C 重写为纯镜子**。

## 4. 下一步(可直接执行)

**Phase B — 干净重测(需 GPU)**
- 双 endpoint(TP=2,不改 GPU 编排),`--max-tokens 8192 --temperature 0.7`(seeded)`--max-steps 40`,seed 集中 L2–L5
  (每关 ≥25)。跑 **h1 + h2**。**验收 = L4/L5 `</think>` 闭合≈100% + parse_repair≈0 + reprompt→unresolved≈0**;
  若闭合 <~95% 升 `--max-tokens 12288`。产出:**真 h1 基线 + 干净 L2–L5 失败集**。

**Phase C — 从干净失败设计 harness**
- 精读 Phase B 干净 h1 失败。重写 **h3 为纯自身状态镜子**(某箱这一步新贴墙且其行/列无目标;N 轮无箱移动+状态重访),
  **删方法漂移**。h2 保持 oracle。h3r 保持 yoked(时机随 h3、内容换通用)。

**Phase D — 对比跑**
- h1 vs h2 vs h3 vs h3r,L2–L5,seeded,8192,n≥30/关。同 endpoint 配对 + per-step box-moved 真进度差。测 metax §7 判据:
  h3>h1、h3>h3r、AER 高/CR 低、box-SCR 高、leak(h2=1 其余=0)、L4/L5 rescue。

**Wordle**:仍暂停,需 scaffold 重设计(repetition_penalty + 闭合词表传达),修好再谈 wh1/wh3。

## 5. 参考

- **审计**:`workspace/{audit_sok,audit2,audit3}.py`(parse_repair 按关卡 / 截断因 / 配对翻转 / Edit B 风险)。
- **旧数据**:`workspace/reports/deconfound_sokoban_4096`(截断污染,勿作基线)、`iter9_greedy_validate`(greedy 翻转)。
- **memory**:`sokoban-scaffold-fix-think-notes-editb`、`sokoban-token-starvation-not-capability`(已订正)、
  `measurement-before-harness-effect`、`moe-vllm-nondeterminism-no-pairing`、`agent-scaffold-before-model-capability`。
- **本轮计划文件**:`~/.claude/plans/robust-beaming-hartmanis.md`(用户已批)。
