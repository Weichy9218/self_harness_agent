# Reference — 可借鉴的 agent/harness 工程与"训练用轨迹"移植调研

> 版本 2026-07-06。本文只收 **工程 / 代码层面** 的可借鉴经验：GitHub 上成熟 agent-RL 项目的
> **agent 结构、轨迹记录、SFT/RL 训练管线**，以及把本项目（`self_harness_agent`）的轨迹接入训练时
> **该抄哪个文件的哪几行 / 改本仓库的哪个文件 / 避开哪个架构坑**。范式/科学问题见
> [`metax_design.md`](metax_design.md)，agent 架构见 [`agent_base.md`](agent_base.md)，当前计划见
> [`next_steps.md`](next_steps.md)。
>
> **不含** reward-shaping / 内化思路建议——那部分与本项目主张（harness→on-policy 提升元能力）路线不同，
> 另行讨论。本文外部行号为各 repo `main`/`master` 2026-07 快照，若 pin 到 tagged release 需 diff。

---

## 0. 一句话结论

本项目唯一的真架构决策是 **"训练用 token-level `loss_mask` 在哪构建、由谁构建"**。当前 `trace_schema.py`
只存文本 `messages`，进训练必然要重新 tokenize + 重建 mask —— 这正是 verl 专门写 `tokenization_sanity_check`
去堵的漂移坑。既然已在往 RAGEN 移植（`ragen_harness_stage/`），正解是：**把多轮 loop 交给 RAGEN，本仓库
只保留 env + harness + 离线审计三块，不要把 `agent_loop.py` 的逻辑重写进 RAGEN**。轨迹字段与 mask 构建
抄 verl，env/config 组织抄 RAGEN，SFT 掩码抄 TRL。

---

## 1. 相关项目速查

| 项目 | repo | 定位 | 对本项目的价值 |
|---|---|---|---|
| **RAGEN / StarPO** | `RAGEN-AI/RAGEN` | 薄 rollout 层 + 包 verl PPO；自带 Sokoban 等 gym env、多轮 rollout、GRPO | **移植目标**：env/memory/config 组织、mask 与 DataProto 装配、rollout→verl 直通 |
| **verl** | `volcengine/verl` | LLM RL 训练框架（RAGEN 的底座，submodule） | **轨迹字段集 + 逐 span mask + tokenization sanity check** 的参考实现 |
| **SkyRL** | `NovaSky-AI/SkyRL` | 多轮 agent RL（generator↔trainer 解耦） | `GeneratorOutput` 契约、token-in-token-out 的 per-turn mask 写法 |
| **TRL** | `huggingface/trl` | SFT/对齐 | **SFT 阶段** 的 `assistant_only_loss` / completion-only 掩码、及其静默失败陷阱 |

结论：不缺"参照项目"，缺的是把 RAGEN/verl 里成熟零件装到本项目已画好的骨架上。**本项目已具备而多数
开源 repo 没做的**：非替代不变量、逐动作 provenance、leak-audit、"剥 scaffold 后是否连贯"的
INTERNALIZABLE 筛——这几块保留，别在移植中弄丢。

---

## 2. 轨迹记录：字段集 + mask 构建

### 2.1 抄 verl 的字段集（对标 `trace_schema.py`）

`verl/experimental/agent_loop/agent_loop.py::AgentLoopOutput`（约 L90）是一条可训练轨迹的最小充分字段集：

```
prompt_ids        # prompt token ids
response_ids      # 模型生成 token + 工具/观测 token
response_mask     # 1 = 模型生成, 0 = 工具/观测   ← 训练掩码就是它
response_logprobs # 采样时 logprob（可选，做 off-policy 校正/蒸馏用）
reward_score      # 标量 reward，放在最后一个 token（as_dict() 里 rm_scores[-1]=reward）
num_turns / extra_fields
```

### 2.2 mask 构建：两行规则（`tool_agent_loop.py`）

verl 的多轮 mask 是**逐 span 累加**，不是事后解析：

```python
# 模型生成一轮后（L~278）：
prompt_ids   += gen_ids
response_mask += [1] * len(gen_ids)      # 模型 token → 训

# 注入工具/观测/hint 一轮后（L~440）：
prompt_ids   += obs_ids
response_mask += [0] * len(obs_ids)      # 非模型 token → 不训
```

**delta tokenization**：每轮只把**新增消息**过 chat template，再剥掉 system 前缀，只 encode 新 slice
（`apply_chat_template(..., remove_system_prompt=True)`，`agent_loop.py` L~420）。

SkyRL 的等价写法（`skyrl/train/generators/skyrl_gym_generator.py::TurnOutput.get_turn_loss_mask`）：
```python
[1]*len(output_ids)  (手动补的 EOS 那位置 0) + [0]*len(obs_ids)
```

### 2.3 关键判断：逐 span mask 优于 RAGEN 的 parity mask（本项目要避的架构坑）

RAGEN 的 `ragen/llm_agent/ctx_manager.py::get_masks_and_scores`（约 L38）靠数 `<|im_start|>` 出现次数、
取**奇偶**来判 assistant/user：

```python
turn_indicators = cumsum(input_ids == special_token)
loss_mask = (turn_indicators % 2 == 1) & (turn_indicators > 1)   # 只训 assistant 轮
```

它假设严格 `system/user/assistant/user/...` 交替、**每个 env step 只有一轮 assistant**。但本项目
`agent_loop.py` 一个 step 内可能有**多段 assistant**：tool 轮（`_run_model_turn` 的 tool 循环）+ reprompt
格式修复轮。parity 会把**被丢弃的失败尝试轮、工具 scaffold 轮全部标成可训**。本项目研究恰恰要"只训模型
真正 commit 的那段 reflection + action"，逐 span mask 能显式把失败段/工具段设 0，parity 给不了这个粒度。

> **落点建议**：mask 在 harness→RAGEN 的 memory 适配层（`HarnessMemory`）里按 span 产出；失败 reprompt
> 段、tool 结果段、hint 段一律置 0，只有模型 commit 的 `<think>+<answer>`（含自生成 `<notes>`）置 1。

### 2.4 别让一个 schema 两用

`StepRecord` 保留为**审计 / 指标产物**（喂 `leak_audit.py` / `scripts/metacog_report.py`）；
token+mask 作为**训练产物**单独产出。硬合并只会互相拖累。

---

## 3. 移植到 RAGEN 的映射（别重写 loop）

RAGEN = 薄 rollout 层 + 包 verl PPO（verl 是其 submodule；RAGEN 不重实现 PPO/GRPO）。它把职责切成三文件，
本项目对号入座、**顺手消灭重复**：

| RAGEN 座标 | 本仓库对应 | 动作 |
|---|---|---|
| `ragen/env/base.py::BaseDiscreteActionEnv` | `games/sokoban.py`（`Game` ABC） | 改造成 RAGEN env（见 §3.1） |
| `ragen/llm_agent/memory/simple_memory.py::SimpleMemory` | `harness/*` + `HarnessMemory`（已起头） | harness 的 assist/trigger 只落 `build_user_content`，别的不碰 |
| `ragen/llm_agent/agent_proxy.py::LLMAgentProxy.rollout` | `agent_loop.py` | **删除**，用 RAGEN 的 loop（多轮/上下文截断/KV cache 归它） |
| 离线脚本 | `leak_audit.py` + `runner/select_trainable.py` | 保留为**后处理工具**，读 RAGEN 输出 |
| `config/envs.yaml` tags | `runner/run_real.py` argparse 的臂/关卡 | 变声明式 YAML（见 §6） |

### 3.1 env 契约（本项目的 game 要满足的）

`ragen/env/base.py` 三个 ABC，选 `BaseDiscreteActionEnv`（Sokoban/FrozenLake 用它）：

- `reset(self, seed=None, mode=None) -> str`：返回**渲染后的文本状态**；决定性（本项目 `Game.reset` 已满足，
  RAGEN 内用 `with all_seed(seed):` 包住并在 `RuntimeError` 时重哈希 seed 重试）。
- `step(self, action: int) -> (next_obs_text, reward, done, info)`：`info` **必须含**
  `{"action_is_effective": bool, "action_is_valid": bool, "success": bool}`（RAGEN 靠这几键聚合指标）；
  `info["raw_reward"]` 会被累加进 `episodic_return`。
- `get_all_actions() -> List[int]`；config 里需有 `action_lookup: {int: "Up", ...}`，es_manager 用它把文本
  动作映射回 int。
- config 用**普通 `@dataclass`**（非 pydantic），字段如 `dim_room / num_boxes / action_lookup / grid_lookup /
  grid_vocab / observation_format(grid|coord|grid_coord)`。
- **注册**：在 `ragen/env/__init__.py` 的两个 dict 里各加一行——
  `REGISTERED_ENVS[env_type]=YourEnv`、`REGISTERED_ENV_CONFIGS[env_type]=YourEnvConfig`（纯 dict，无插件魔法）。

### 3.2 消灭两份 `select_trainable`

现状是漂移源：remote 一份读富 `StepRecord`，`ragen_harness_stage/scripts/select_trainable.py` 一份从
OpenAI-jsonl 靠 `[note] ` 前缀反解 harness span。正解：RAGEN 的 `es_manager` 的 `history` dict 与
`non_tensor_batch` 能带**任意字段**。在 `HarnessMemory` 里把 provenance
（`harness_triggered / trigger_types / state_hash / state_changed / action_source`）直接塞进 RAGEN 每轮
history dict → 流进 `non_tensor_batch["history"]` → dump 到 jsonl 的 `metadata`。**然后只留一份
select_trainable 读 RAGEN jsonl**，不再靠文本前缀反解。

---

## 4. 训练管线：各抄哪几行

### 4.1 RL（RAGEN 已封装 verl，基本直通）

`ragen/trainer/agent_trainer.py::RayAgentTrainer.fit` 里的关键别名，把本项目的 mask 接进 verl：

```python
batch.batch["response_mask"] = batch.batch["loss_mask"]                 # verl 处处用 response_mask
batch.non_tensor_batch["uid"] = batch.non_tensor_batch["group_ids"]     # GRPO 分组键 = 同 seed 同关
```

- reward 走 `rm_scores` 直通：`train.py::DummyRewardManager` 短路（`if 'rm_scores' in data.batch: return`），
  默认路径**无独立 reward-model forward**。
- policy loss 的掩码就一行（`verl/trainer/ppo/core_algos.py::compute_policy_loss`）：
  `agg_loss(loss_mat=pg_losses, loss_mask=response_mask, ...)`；advantage whitening / KL / clipfrac 全用
  `response_mask`。
- 若用 **per-turn reward**（如本项目的 box-moved 真进度）：开 `use_turn_scores`，并注意 Qwen 的
  `roll(shifts=1)` 修正（Qwen 在 `<|im_end|>` 与边界 token 间插了 `\n`，reward 要落在该轮最后一个内容 token）。
- GRPO advantage：`ragen/trainer/core_algos.py::compute_grpo_outcome_advantage`；多轮下 RAGEN 会把
  response mask 换成 `loss_mask[:, -response_length:]`。

### 4.2 SFT（若先做 warmstart，用 TRL）

`trl/trainer/sft_trainer.py`：`assistant_only_loss=True` + chat template 含 `{% generation %}` 标记 →
`apply_chat_template(return_assistant_tokens_mask=True)` 产 `assistant_masks`；`build_labels` 把
`assistant_masks==0` 的 token 置 `-100`（`labels != -100` 才计 loss）。

**本项目三类 token 在此天然分好**：hint 在 user 轮 → 不训（对）；模型 `<notes>` / reflection 在 assistant 轮
→ 训（对）。completion-only 场景用 `completion_mask` 列（prompt 段 `-100`）。

---

## 5. 必避工程坑（逐条，带 file:func）

1. **★ parity mask 训到废弃轮**（§2.3）：tool/reprompt 多段 assistant 会被 RAGEN parity 全标可训。
   → 用 verl 逐 span mask，显式把失败/工具/hint 段设 0。
2. **生成提示 token 被 vLLM 吞、解析前要重加**：RAGEN 在 `add_generation_prompt=True` 后停在
   `<think>`/`<answer>` 处，vLLM 不回显该 token，`get_env_inputs` 解析前要**重新 prepend**。忘了 →
   `_parse_response` 零匹配 → 触发 format penalty。**这与本项目 `wordle-scaffold-dump` 的 82% 伪动作旧账同源。**
   移植时统一输出协议为 `<think>…</think><answer>…</answer>`（`action_sep="||"`），**弃用
   `harness/base.py::_extract_action` 的"最后一行 Action: / 裸 token" prose 解析**（与 RAGEN 正则对不齐）。
3. **tokenization 漂移**：逐轮 tokenize 与整段 tokenize 在消息边界会因空白并入相邻 token 而错位。
   → 抄 `verl/workers/rollout/schemas.py::AsyncRolloutRequest.finalize` 的 `tokenization_sanity_check`
   （整段 vs 逐轮 diff），用 `ignore_strippable` 模式，训练前当 gate 跑一次。配置在
   `actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode`。
4. **TRL 静默失败三件套**（做 SFT 时逐一排除）：
   - Liger kernel 吞 `assistant_masks` → `assistant_only_loss` 静默失效（issue #3781）。
   - seq 长度 > `max_length` 把 assistant token 截光 → 静默无 loss（#3927）。
   - `packing=True` 使 assistant_only_loss 失效（#3728）；`IterableDataset` 崩（#3768）。
   → 保留 TRL 的 `1 not in assistant_masks` 报错守卫，别静默。
5. **val 必须 `es_manager.val.group_size: 1`**（温度≈0 下 group_size>1 → 重复轨迹）；
   **`rollout_filter`（SNR/reward 方差 top-p）会静默清空 batch** 并触发早停——"训练无故停"先查
   `rollout_filter` + reward 方差坍缩 + 低 val success 三处早停（`ragen/trainer/rollout_filter.py` /
   `agent_trainer.py::fit`）。
6. **env `reset(seed)` 必须决定性**，否则 GRPO 同组发散、advantage 归一化失去意义。改造成 RAGEN env 时别
   弄丢 `all_seed`。
7. **上下文截断是按轮、最旧优先、保护 system**（`ctx_manager._apply_max_length`，上限 `rollout.max_model_len`）；
   单轮超长只告警不硬截——**token 饥饿 / 未闭合 `</think>` 就出在这里**，`response_length` 与 `max_model_len`
   要一起调大（对应本项目 `sokoban-token-starvation-not-capability` 的教训）。
8. **`responses = input_ids[:, 1:]`、mask 是 `[:, :-1]`**（RAGEN 不把 prompt/response 拆成两张量）；混用
   假设"独立 prompts/responses 拆分"的 verl 代码路径会 off-by-one。

---

## 6. 代码管理与效率

- **配置声明化**：`run_real.py` 的 ~15 个 argparse flag → RAGEN hydra。臂（h1/h2/h3/h3r）与 6 个 level 变成
  `es_manager.env_configs.tags`；系统提示由 `env_instruction + grid_vocab + action_lookup` 数据驱动拼装
  （`ctx_manager._init_prefix_lookup`）——**加游戏基本只写 YAML 不写 prompt 代码**。实验从"命令行拼参数"
  变"改几行 yaml"。RAGEN 无 `train.sh`，入口 `python train.py --config-name _2_sokoban` + 点分 override。
- **清库存**：remote 的 `*.py.bak`、`workspace/{audit,diag,patch}*.py` 一次性脚本、两份 `select_trainable`——
  移植是收敛时机。审计逻辑收一份、消融脚本进 `scripts/` 带 argparse，别散在 workspace。
- **效率**：现状 sync urllib + `ThreadPoolExecutor(24)` 靠 vLLM 批处理，够用但不复用跨轮 KV cache；
  RAGEN/verl 用 async 单轮一 call + `mode=multiturn-start/middle/end` 显式管 KV cache。**这块交给 RAGEN，
  别自研 threadpool 再优化**——自研 loop 的效率天花板低于 async server 路径。
- **已做得好的别丢**：`run_real.py` 的 `run_meta.json`（git commit/dirty/diff-stat/file mtime + 完整 config）
  比多数开源 repo 规范，移植后继续在 RAGEN run 目录落这个（数据认 run_meta 不认工作树）。

---

## 7. 建议落地顺序

1. **先定 token+mask 产出路径**（verl 逐 span 风格），这是一切训练的地基；在 `HarnessMemory` 侧产
   `response_mask`，失败/tool/hint 段显式置 0。
2. **改造 `games/sokoban.py` → RAGEN `BaseDiscreteActionEnv`**（补 `info` 三键 + `action_lookup`），
   删 `agent_loop.py`。
3. **harness 输出协议对齐 `<think>/<answer>`**，弃 prose 解析。
4. **provenance 塞进 RAGEN history → 单份 select_trainable 读 jsonl**。
5. 训练前跑 `tokenization_sanity_check`；SFT 用 TRL 带静默守卫，RL 用 RAGEN 直通。

---

## 8. 关键文件清单（按优先级读/抄）

**RAGEN（`RAGEN-AI/RAGEN`）**
- rollout 存储 + 轨迹 dict：`ragen/llm_agent/es_manager.py`（`EnvStatus`、`step` / `_update_cache_history`
  / `get_rollout_states`）。轨迹活在 `rollout_cache[env_id]['history']`。
- mask + tokenize + DataProto：`ragen/llm_agent/ctx_manager.py`（`get_masks_and_scores`、
  `_compute_loss_mask`、`_build_samples_full`、`_build_dataproto`、`get_env_inputs` / `_parse_response`）。
- loop + 生成 wrapper + jsonl dump：`ragen/llm_agent/agent_proxy.py`（`LLMAgentProxy.rollout`、
  `_save_as_jsonl`；输出默认 `.pkl`，jsonl 需 `config.output.format="jsonl"`）。
- verl handoff + advantage：`ragen/trainer/agent_trainer.py`（`compute_advantage`、`fit`）、
  `ragen/trainer/core_algos.py`。
- env 契约：`ragen/env/base.py`、`ragen/env/sokoban/{env.py,config.py}`、`ragen/env/__init__.py`。
- config：`config/base.yaml`、`config/envs.yaml`、`config/_2_sokoban.yaml`。
- 可插拔 per-env 提示/历史格式：`ragen/llm_agent/memory/{base.py,factory.py,simple_memory.py}`
  （registry `MEMORY_REGISTRY`，默认 `SimpleMemory`）。
- 训练稳定性/坍缩监控（可选借鉴）：`ragen/trainer/{rollout_filter.py,collapse_metrics.py}`。

**verl（`volcengine/verl`）**
- `verl/experimental/agent_loop/agent_loop.py`（`AgentLoopOutput` / `AgentLoopBase` / `@register`）。
- `verl/experimental/agent_loop/tool_agent_loop.py`（逐 span `response_mask` 累加 + delta tokenization）。
- `verl/workers/rollout/schemas.py`（`AsyncRolloutRequest`：`_update_input_ids` 显式 `loss_mask`、
  `finalize` 的 `tokenization_sanity_check`）。
- `verl/trainer/ppo/core_algos.py`（`compute_policy_loss`：`response_mask` 唯一掩码）。
- `verl/trainer/config/rollout/rollout.yaml`（`multi_turn.*` 配置面）。

**SkyRL（`NovaSky-AI/SkyRL`）**
- `skyrl/train/generators/base.py`（`GeneratorOutput` / `GeneratorInput` TypedDict 契约；
  `TrajectoryID=(instance_id, repetition_id)` 穿 GRPO 分组）。
- `skyrl/train/generators/skyrl_gym_generator.py`（token-in-token-out 的 `get_turn_loss_mask`；
  chat-template 重 tokenize 分支 `return_assistant_tokens_mask`）。

**TRL（`huggingface/trl`）**
- `trl/trainer/sft_trainer.py`（`assistant_only_loss` / `build_labels` / `1 not in assistant_masks` 守卫）。
- `trl/trainer/utils.py`（`DataCollatorForCompletionOnlyLM`，legacy completion-only）。

---

## 9. 待核实 / 版本注意

- **h2 定义漂移（必对齐）**：remote `self_harness_agent` 的 h2 = BFS **oracle 作弊负例**（leak 标红）；
  `ragen_harness_stage/memory/harness.py` 的 h2 = **constant notes rail**（每轮强制 `<notes>`）。两者角色不同，
  移植前按 `next_steps.md §2.4`（h2=oracle）**定案**，否则两侧 h2 分析对不上。
- RAGEN 读的是 `master` HEAD 快照；旧的 paper-release 里 `get_masks_and_scores` 只有单路径（无
  `single_turn` / `limited_multi_turn` 拆分），`config/envs.yaml` 曾内联在 `base.yaml`。若 pin tagged
  release，先 diff 上述文件。
- 观测 masking 的 open question：有 2025-26 工作指 mask 掉 observation 会造成"跨轮证据整合的 supervision
  blind spot"。不影响本项目 mask observation 的正确性，知道该争议存在即可。
- 训练相关的更深内化/reward 设计（SCoRe / Internalize-CoT / Self-Correction Bench 等）本文未纳入——与本
  项目"harness→on-policy 提元能力"路线的差异见后续讨论，勿与本文工程借鉴混引。
