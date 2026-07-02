# self_harness_agent

**无泄漏、step-level 的 self-harness agent** —— MetaX（**Model × Harness Co-Evolve**）的干净试验台。

> **权威设计文档见 [`docs/metax_design.md`](docs/metax_design.md)**（目标 / 范式 / 档位 / 指标 /
> 系统 / 相关工作 / 实验判据）。本 README 是工程快速索引。旧文档已归档于 `docs/archive/`。

## 科学问题

> harness 作为"元认知调节器"，能否把模型的自我觉察/自我校正能力 **elicit** 出来、并 on-policy 地
> **internalize** 进权重，使去掉 harness 后模型能"自己扶自己"——最终自己给自己写 harness？

学的是**元认知（领域无关）**，不是任务解。切入点是 **agent 范式**，训练后续逐步做。当前载体是
**sokoban**（暴露"失败循环"B + "步预算"C）；后续扩到隐藏规则类（Mastermind/Wordle，暴露 A）与跨域。

## Harness 档位（4 臂）

| 档 | 角色 | leak? | 训练价值 |
|---|---|---|---|
| `h1` | 无助基线 / π₀ 参照：规则 + **坐标事实** + legal + 历史，**无镜子** | 否 | 参照系 |
| `h2` | **作弊负例（地图）**：harness 内置 BFS 求解器注入最优动作 | **是（被标红→不可训）** | 反面对照 |
| `h3` | **主角：镜子**：失败信号触发的事实性 nudge + 相依 notes，**不给解** | 否 | 内化目标 |
| `h3r` | **随机镜子消融**：触发时机去相关 + 通用非诊断文本 | 否 | 隔离"是否只要打断即可" |

**镜子非地图**：h3 只反射"关于智能体自己的状态/历史的事实"（你在原地转圈 / 还剩 N 步），绝不给
最优动作。**觉察必须落在模型自己的 token 里**——非替代不变量：无合法动作则 episode 终止，loop 绝不
替换动作。

## 指标（`scripts/metacog_report.py`）

`AER`(觉察激发,高好) · `STR`(无镜子时自触发,训后升) · `CR`(回声率,低好) · `SCR`(成功纠正,高好) ·
`leak_score`(h2 应=1,其余=0)。详见 doc §4。

## 结构

```
self_harness_agent/
  games/    api.py sokoban.py registry.py        # env 契约；无 solver/BFS/oracle；含 simulate(纯前瞻)
  harness/  base.py h1 h2 h3 h3r registry.py     # base 含 StepSignals/AssistDecision/assist 钩子
  model/    client.py(OpenAI 兼容) stub.py       # 真模型走 vLLM；stub 仅测试
  agent_loop.py  trace_schema.py  leak_audit.py  metrics.py
  runner/   play_episode.py  run_real.py(并发)  select_trainable.py(三筛)
scripts/    run_sokoban_experiment.sh  metacog_report.py
docs/       metax_design.md   archive/{goal,implement,insights}.md
tests/      40 passing
```

## 跑（当前只采轨迹，不训练）

```bash
# 离线 stub 冒烟（无需 API）：
.venv/bin/python -m self_harness_agent.runner.play_episode \
    --game sokoban --harness h3 --model stub:random --episodes 2

# 真模型 4 臂对比（先起 vLLM，再设 SHA_MODEL_* 环境变量）：
export SHA_MODEL_NAME=qwen36-35b-a3b
export SHA_MODEL_BASE_URL=http://localhost:18891/v1
export SHA_MODEL_API_KEY=EMPTY
bash scripts/run_sokoban_experiment.sh          # h1,h2,h3,h3r × sokoban + metacog 报告
```

**预注册判据**（值得进入训练）：`h3>h1`、`h3>h3r`、`AER 高 / CR 低`、`SCR 高`、`leak: h2>0 其余=0`。
若 `h3 ≈ h3r`，则"状态相依元认知"主张在此任务上尚未成立——**先消融不先训练**。
