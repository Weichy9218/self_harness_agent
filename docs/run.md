# 运行 Sokoban harness 实验

如何起服务、跑一次 h1/h3/h3r/h2 四臂对比、读结果。**核心原则：把 4 张卡都用上**——两个 vLLM endpoint + 单次
run_real 跨 endpoint 轮询。数字来自 `tyyun_4`（2×A100-80GB 对）。与 `runner/run_real.py`、`workspace/run_iter7_rerun.sh` 保持同步。

## 1. 起服务（两个 vLLM = 4 张卡）

Qwen3.6-35B-A3B（MoE），每 endpoint TP=2。**必须起两个 endpoint**，否则一半 GPU 闲置。

```bash
VLLM=/home/dataset-local/miniconda/envs/vllm/bin/vllm
MODEL=/home/dataset-local/models/Qwen3.6-35B-A3B
nohup env CUDA_VISIBLE_DEVICES=2,3 $VLLM serve $MODEL --tensor-parallel-size 2 \
  --served-model-name qwen36-35b-a3b --port 18891 \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --trust-remote-code \
  > workspace/logs/vllm_18891.log 2>&1 &     # E1 = GPU 2,3
nohup env CUDA_VISIBLE_DEVICES=0,1 $VLLM serve $MODEL --tensor-parallel-size 2 \
  --served-model-name qwen36-35b-a3b --port 18892 \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --trust-remote-code \
  > workspace/logs/vllm_18892.log 2>&1 &     # E2 = GPU 0,1
```

健康检查：`curl -s http://localhost:18891/v1/models`。warmup ~2-3 分钟。

**`--max-model-len 32768` 是必需的**：16384 下 L4/L5 的 ~40 步 episode 会让 `prompt+max_tokens` 溢出、vLLM 返回
`HTTP 400`，静默丢掉这些 episode，正好审查掉我们关心的难度带（§6）。这**不是 OOM**（A3B 的 KV cache 在 2×80GB 很宽裕），
纯是配置上限。**权重量化在此无关**（从来不缺显存）。

**检查是否两卡都在用**：`nvidia-smi` 应看到 GPU 0-3 都有 vLLM 进程且跑起来时 util 都 >0。若只有 2 张卡 100%、另 2 张
0%，说明实验只打了一个 endpoint（见 §3 的 `--base-urls`）。

## 2. 跑一个臂

`run_real` 把 (game, condition, episode) 任务撒到线程池，vLLM 批处理并发请求。**每个 episode 完成即刻落盘**（抗崩溃/kill）。

```bash
export SHA_MODEL_NAME=qwen36-35b-a3b \
       SHA_MODEL_BASE_URL=http://localhost:18891/v1 \
       SHA_MODEL_API_KEY=EMPTY
.venv/bin/python -m self_harness_agent.runner.run_real \
  --games sokoban --conditions h1 --episodes 60 --seed-base 3000 \
  --max-steps 40 --workers 24 --max-tokens 1024 \
  --out-dir workspace/reports/<run>/h1
```

主要参数：
- `--episodes N`：每条件 episode 数。关卡 = `seed % 6`（L0..L5），故 `--episodes 60 --seed-base 3000` = 每关正好 10 seed。用 6 的倍数。
- `--conditions`：`h1,h2,h3,h3r` 的子集（逗号分隔）。
- `--max-steps 40`：每 episode 步数上限（episode 以 `solved`/`max_steps`/`unresolved_action` 终止）。
- `--max-tokens 1024`：completion 预算（思考+动作共享）。均值≈650 tok；硬关卡长推理步想不截断可升到 2048（32k 上下文有空间），单独一次跑、一次只变一个变量。
- `--workers 24`：并发，打满一个 endpoint。
- **`--base-urls`**：见 §3（吃满 4 卡）。
- **`--no-seeded-sampling`**：关掉固定采样种子。**默认开**——采样种子 = episode seed，让各臂在同 seed 上共享同一基础 rollout（配对设计，见 §6）。
- `--fsync`：可选，每行流式写盘后 fsync。

输出（在 `--out-dir`）：`run_meta.json`（**跑之前**写：git commit + dirty diff + 命令 + 配置 + 文件 mtime——iter7 教训：代码在启动后被改、进程用的是旧代码，**认 run_meta 不认工作树**）、`sokoban_<cond>.jsonl`（每行一条完整 Trajectory，流式）、`progress.jsonl`（可 tail 的逐 episode 摘要）、`errors.jsonl`（报错的 episode，隔离在外保持 trajectory 文件 schema 干净）、`comparison.json`（末尾聚合）。

## 3. 吃满 4 卡：两种方式

**方式 A（推荐，单命令轮询）**：`--base-urls` 传两个 endpoint，run_real 把所有任务 round-robin 撒到两卡上，**一条命令吃满 4 卡、无需分阶段、无尾部空转**：
```bash
.venv/bin/python -m self_harness_agent.runner.run_real \
  --games sokoban --conditions h1,h3,h3r,h2 --episodes 60 --max-steps 40 \
  --workers 48 --base-urls http://localhost:18891/v1,http://localhost:18892/v1 \
  --out-dir workspace/reports/<run>
```
`--workers 48`（每 endpoint ~24）。四臂 240 episode 一次跑完，两 endpoint 全程饱和。

**方式 B（分阶段编排）**：`workspace/run_iter7_rerun.sh` —— phase1 `h1@E1 + h3@E2`，phase2 `h3r@E1 + h2@E2`，各条件独立子目录、末尾 `merge_rerun.py` 合并。用于要各臂 run_meta/日志分开时。缺点：一臂先跑完则该 endpoint 尾部空转（方式 A 无此问题）。

> 两种方式都要 `nohup`：SSH 断开或 launcher 被 kill 不会杀掉实验。会写 `phase*.done`/`iter7.done` flag。

## 4. 监控

```bash
bash workspace/rerun_status.sh          # 各臂进度 + phase flag + 活进程数
tail -f <run>/*/progress.jsonl          # 实时 episode 摘要
nvidia-smi                              # 确认 4 卡 util 都 >0
until ssh tyyun_4 test -f <run>/iter7.done; do sleep 90; done   # 等完成
```

## 5. 时间与效率

- **四臂 240 episode ≈ 84 分钟**（分阶段双 endpoint；方式 A 轮询应持平或略快，无尾部空转）。
- 单臂 60 episode（一个 endpoint，24 workers，≤40 步）≈ **40 分钟**。
- 聚合吞吐 ≈ 2.9 ep/min；单 endpoint ≈ 1.5 ep/min。
- 估算：`T ≈ (总 episode / 2 endpoint) / 1.5 ep/min`。例：四臂 × 30/关卡（180/臂，共 720 ep）≈ **~4 小时**。
- **效率要点**：①永远用两个 endpoint（`--base-urls` 或分阶段）；②别在另一 endpoint 闲着时跑单 endpoint 任务；③`--workers` 给到每 endpoint ~24。

## 6. 坑（都踩过）

- **HTTP 400 = 上下文溢出，不是代码 bug**：修法 `--max-model-len 32768`（§1）。随难度上升；Phase1 早期查 `errors.jsonl` 确认已消失。
- **批量写盘丢数据（已修）**：旧版把所有 trajectory 攒内存末尾一次写，崩溃全丢（毁过 iter6/iter7 partial）。现每 episode 流式落盘。
- **版本漂移**：启动后改 harness/loop 代码不影响已在跑的进程（Python 启动时已 import）。认 `run_meta.json`。
- **nohup + venv 绝对路径**：长任务必须 nohup；nohup 下 `bash -c` 不继承激活的 venv，用 `.venv/bin/python`。
- **采样噪声（测量陷阱）**：temp>0 未固定种子时同配置两轮 ~30% episode 成败翻转（h1 实测 18/60），淹没 harness 效应。已加 seeded（`--no-seeded-sampling` 关），把翻转降到 ~17%；**要真正配对用 `--temperature 0`（贪心）** 或 seeded + 大 n。详见 sokoban.md §4/§6。
