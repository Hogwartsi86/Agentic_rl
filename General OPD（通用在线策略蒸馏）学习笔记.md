

> **来源**：Agentic RL Lab — LAB 05: General OPD  
> **核心技术栈**：`Qwen3.5-4B` (Student, LoRA r=32) + `Qwen3.8-27B` (Teacher) + `DeepMath-103K` (Prompt-only) + `PyTRIO` + `SwanLab`

---

## 1. 核心概念：什么是 OPD？

**On-policy Distillation（OPD，在线策略蒸馏）** 是一种面向自回归生成模型的知识蒸馏方法，融合了两个核心思想：
* **GKD (Generalized Knowledge Distillation)**：让学生模型在**自己生成的序列**上接受老师反馈；
* **MiniLLM**：使用更适合生成式任务的 **reverse KL（反向 KL 散度）** 把学生拉向老师。

### 1.1 OPD 与 SFT / 传统离线蒸馏的本质区别

传统 SFT/离线蒸馏让学生“背老师提前写好的答案”，但推理时学生会进入自己的生成分布，容易产生**训练与推理的分布偏移（Exposure Bias）**。OPD 则让学生先暴露自己当前最容易犯的错误，再让老师沿着这些实际出现的路径逐 token 纠正。

| 对比项 | 传统离线蒸馏 / SFT | On-policy Distillation (OPD) |
| :--- | :--- | :--- |
| **训练 completion 来源** | 固定数据集或 Teacher 预生成 | 当前 Student 实时采样（On-policy） |
| **Teacher 的作用** | 生成目标答案或提供固定 soft target | 对 Student 实际轨迹计算逐 token `logprob` |
| **Student 学到什么** | 数据分布中的 Teacher 行为 | 自己当前会访问到的状态中的 Teacher 偏好 |
| **主要优点** | 简单、稳定、可提前准备数据 | 缓解训练与推理的分布偏移，监督信号更柔和 |
| **主要成本** | 需要预先准备蒸馏数据 | 每轮都需要 Student 采样 + Teacher 打分 |

> **关键前提**：`student` 和 `teacher` **必须共享兼容的 tokenizer**（词表与特殊 token 约定一致），否则无法在相同的 token ID 下直接比较 `logprob`。

---

## 2. 数学原理：Reverse KL 与 Advantage

设 $x$ 为 prompt，$y$ 为 student 采样出的 completion，$\pi_\theta$ 为正在训练的 student，$\pi_T$ 为冻结的 teacher。

### 2.1 优化目标：Reverse KL
OPD 的核心目标是最小化 student 到 teacher 的反向 KL 散度：
$$D_{\text{KL}}(\pi_\theta \,\|\, \pi_T) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ \log \pi_\theta(y \mid x) - \log \pi_T(y \mid x) \right]$$

### 2.2 Token 级估计与 Advantage 构造
拆解到第 $t$ 个 completion token：
$$\text{reverse\_kl}_t = \log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_T(y_t \mid x, y_{<t})$$

$$A_t = -\beta \cdot \text{reverse\_kl}_t$$

对应代码实现（仅两行）：
```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

### 2.3 直觉理解
* **当 $\text{student\_logprob} > \text{teacher\_logprob}$**：说明 student 比 teacher 更偏爱该 token $\implies$ `advantage < 0` $\implies$ 训练会**压低**它的概率。
* **当 $\text{student\_logprob} < \text{teacher\_logprob}$**：说明 teacher 更偏爱该 token $\implies$ `advantage > 0` $\implies$ 训练会**提高**它的概率。
* **$\beta$ (`kl_penalty_coef`)**：控制 student 向 teacher 靠拢的力度。
* **常见误区**：单个 token 的 `reverse_kl` **可以为负数**；只有对 student 完整分布取期望后 KL 才保证非负。因此日志中偶尔看到负的 token 级均值并不代表公式失效。

---

## 3. 实验默认配置（`01-demo-sync.py`）

* **数据集**：`AI-ModelScope/DeepMath-103K`（**Prompt-only**，仅读取 `question` 字段，不使用标准答案、不算数学正确率）
* **Student**：`Qwen/Qwen3.5-4B`，训练 `rank=32` 的 LoRA
* **Teacher**：`Qwen/Qwen3.8-27B`，完全冻结，仅调用 `compute_logprobs()`
* **Loss 函数**：PyTRIO 的 `importance_sampling`
* **实现版本**：
  * `01-demo-sync.py`：同步版，适合阅读和调试完整数据流；
  * `02-demo-async.py`：异步版，并发执行 batch 内 prompt 采样和 teacher 打分。

---

## 4. 完整训练流程拆解（8 个核心步骤）

```text
刷新当前 student sampler
          ↓
student 采样并保存 old logprobs
          ↓
teacher 对同一 completion 计算 logprobs（不重新生成）
          ↓
计算 reverse KL advantage = -coef * (student_lp - teacher_lp)
          ↓
构造右移对齐的 Datum
          ↓
importance_sampling + optimizer step
```

1. **准备 Prompt 数据**
   * 从 ModelScope 下载 parquet 分片，固定 seed 打乱并截断。
   * 通过 `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 渲染对话模板，并要求将最终答案放在 `\boxed{}` 中。
2. **创建 Student 与 Teacher Client**
   * `training_client`：持有 student 的可训练 LoRA，负责前向、反向、优化和权重保存。
   * `teacher_client`：始终冻结，仅调用 `compute_logprobs`。若传入 `teacher_model_path`，可指向专门领域的 LoRA sampler 权重。
3. **从当前 Student 导出 Sampler**
   * 每个 step 开始时调用 `training_client.save_weights_and_get_sampling_client()`。
   * 默认 `sampler_refresh_steps=1`，确保严格 on-policy；调大该值可减少同步开销，但数据会逐渐变 stale。
4. **Student 采样自己的轨迹**
   * 对每个 prompt 一次生成 `group_size` 条 completion，保存 `seq.tokens` 和 `seq.logprobs`（旧策略概率）。
   * *注意*：OPD 里的 `group_size` 仅用于增加同 prompt 的轨迹数量，**不会**像 GRPO 那样计算组内相对 reward。
5. **Teacher 给同一条轨迹打分（最关键一步）**
   * 使用 **Teacher Forcing** 机制：将 `all_ids = prompt_ids + completion_ids` 一次性喂给 `teacher_client.compute_logprobs(...)`，只做 **1 次前向传播**。
   * 通过切片 `all_logprobs[len(prompt_ids):]` 取出 completion 区间的逐 token `logprob`。
   * 必须校验长度一致且无 `None`。
6. **构造右移对齐的训练 Datum**
   * 自回归训练用当前位置预测下一个 token，因此输入和目标需右移一位：
     * `prompt_loss_len = len(prompt_ids) - 1`
     * `input_ids = prompt_ids + completion_ids[:-1]`
     * `target_ids = [0] * prompt_loss_len + completion_ids`
     * `padded_logprobs = [0.0] * prompt_loss_len + student_lps`
     * `padded_advantages = [0.0] * prompt_loss_len + list(advantages)`
   * Prompt 区间用 `0` 占位，保证 4 个数组长度完全一致且不参与更新。
7. **更新 Student**
   * 调用 `forward_backward(datums, loss_fn="importance_sampling")` 和 `optim_step(adam)`。
   * `importance_sampling` 使用旧策略 `logprobs` 与当前策略的概率比修正更新。
8. **记录指标并保存权重**
   * 训练结束后调用 `save_weights_for_sampler()` 保存可用于后续推理或评测的权重路径。

---

## 5. 快速运行命令

```bash
# 1. 安装依赖与登录
uv sync
trio login

# 2. Smoke test（验证链路与权重保存）
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 1 --batch-size 1 --group-size 1 \
  --max-tokens 128 --sample-size 20 \
  --swanlab-mode disabled

# 3. 正式同步训练
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 \
  --swanlab-mode online

# 4. 切换异步版（并发采样与打分，算法不变）
uv run python experiments/general-opd/02-demo-async.py \
  --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 \
  --swanlab-mode online
```

---

## 6. 训练指标阅读指南

| 指标 | 含义说明 |
| :--- | :--- |
| `data/datums` | 本 step 实际参与训练的 completion 数 |
| `data/completion_tokens_mean` | 每条 completion 的平均 token 数 |
| `data/completion_tokens_total` | 本 step 的 completion token 总数 |
| `data/completion_tokens_per_second` | **整步训练吞吐**（含采样、打分、反传、优化），非纯生成速度 |
| `opd/reverse_kl_mean` | student 与 teacher 在采样 token 上的平均 logprob 差 |
| `opd/reverse_kl_std` | token 级 reverse KL 的离散程度 |
| `trainer/*` | PyTRIO 返回的 loss 等训练指标 |

**观察重点（切忌只看单个 step 的 `reverse_kl_mean`）：**
1. Reverse KL 是否在多个 step 上整体趋稳；
2. Completion 长度是否突然坍缩；
3. Trainer loss 是否出现 `NaN` 或异常尖峰；
4. 训练前后的**独立任务评测准确率**是否真的提升（KL 下降只说明接近 teacher，不自动等于正确率提高）。

---

## 7. 迁移到自定义 OPD 任务的 Checklist

1. **替换数据集**：只要能构造 prompt（数学题、代码题、多轮对话 `messages`、Agent 历史轨迹），只需修改数据读取和 `build_prompt`。
2. **替换 Teacher**：不一定非要更大模型，只要目标能力强于 student 即可（如领域 SFT/RL 模型、同底座专家 LoRA、带更强 system prompt/上下文的模型）。
3. **检查 Tokenizer 兼容性**：确保 student 与 teacher 词表及特殊 token 约定完全一致。
4. **调整采样分布**（`temperature`, `top_p`, `top_k`, `max_tokens`）：
   * 过于保守 $\implies$ 轨迹多样性不足，能纠正的错误少；
   * 过于随机 $\implies$ 低质量 token 多，训练方差与打分成本升高。
5. **调整 KL 强度**（`kl_penalty_coef`）：建议从 `1.0` 起步，结合 KL、loss、长度和独立 eval 微调。
6. **提升效率**：调试完同步版后，直接切到 `02-demo-async.py` 并发处理远程请求。