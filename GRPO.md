这份笔记围绕 **GRPO（Group Relative Policy Optimization）** 的原理与基于 **PyTRIO** 在 **GSM8K** 上的同步复现实验（`01-demo-sync.py`）整理，重点涵盖组相对优势机制、五步训练闭环、三种 loss 的对比，以及自定义 loss 的实现方式。

## 一、 GRPO 是什么？为什么提出它？

GRPO 最早由 DeepSeek-AI 在 _DeepSeekMath_（2024）论文中系统提出，用于强化学习阶段进一步提升数学推理能力。

- **核心痛点：** 传统 PPO 属于 Actor-Critic 架构，除了策略模型外还需额外训练一个通常规模不小的 `value model` 来估计 baseline，显存与计算开销大；且在数学题等往往只有最终答案可打分的任务中，让 `value model` 为每个 token 精准估值的难度很高。
    
- **核心替换思路：** GRPO 去掉了独立的 `value model`，改为**对同一个问题采样一组回答，用这组回答的平均 reward 作为 baseline**，再依据组内相对高低计算 `advantage` 来更新策略。
    
- **适用场景（RLVR 思路）：** 特别适合数学题、代码题、格式校验、工具调用等具备可验证奖励（Verifiable Rewards）的任务，无需先训练神经 reward model 即可跑通强化学习循环。
    

## 二、 GSM8K Demo 训练闭环（5 个核心步骤）

实验在 `datawhalechina/agentic-rl-lab` 的 GSM8K 训练集上运行（同步版 `experiments/grpo/01-demo-sync.py`，另有并发提交 rollout 的异步版 `02-demo-async.py`），本地负责数据、reward、loss 与实验调度，远端 PyTRIO 承担前向、反向、优化器更新、LoRA 权重保存与采样服务。

1. **准备 prompt 与 reward**
    
    - 在问题后追加 `QUESTION_SUFFIX`，要求将不含单位的数值答案写入 `\boxed{}`，并辅以 `FEWSHOT_PREFIX` 提升格式稳定性。
        
    - 通过正则提取最后一个 `\boxed{...}` 中的答案并与标准答案比对，答对给 `1.0`，答错或未抽取出答案给 `0.0`。
        
2. **用当前策略采样一组回答（Rollout）**
    
    - 每个 step 先通过 `training_client.save_weights_and_get_sampling_client()` 获取当前 LoRA 权重对应的 `sampling_client`（即本轮采样时的 `old policy`）。
        
    - 调用 `sampling_client.sample(..., num_samples=group_size)` 对同一道题生成 `group_size` 条回答，记录每条回答的 completion `tokens`、采样时 `logprobs` 与本地计算的 `reward`。
        
3. **计算组相对优势（Group-Relative Advantage）**
    
    - 计算同一道题 `group` 内所有回答的 `mean_reward`，本 demo 简化采用 `reward - mean_reward`（组内高于均值为正、低于均值为负）。
        
    - 若整组回答的 `advantage` 全为 `0.0`（如全对或全错），说明该组缺乏组内相对优劣信号，代码会累计 `n_degenerate` 并跳过该组。
        
4. **构造 PyTRIO `Datum`（注意右移对齐）**
    
    - 自回归语言模型用前文预测下一个 token，因此 `input_tokens = prompt_tokens + sample.tokens[:-1]`。
        
    - 设 `observation_len = len(prompt_tokens) - 1`，将 `target_tokens`、`padded_logprobs`、`padded_advantages` 的前 `observation_len` 位分别用 `0` 或 `0.0` 占位，后接 `sample.tokens`、`sample.logprobs`、`[sample.advantage] * len(sample.tokens)`，保证各字段与 `model_input` 严格等长，且仅 completion token 参与有效优化。
        
5. **提交前向/反向传播与优化器步进**
    
    - 内置 `importance_sampling` 与 `ppo` 可直接调用 `training_client.forward_backward(datums, loss_fn=config.loss_fn)`，随后调用 `training_client.optim_step(adam_params)` 完成参数更新并读取指标。
        

## 三、 三种 Loss 对比与自定义 Loss 实现

同一份 GRPO rollout 数据（`target_tokens`、采样 `logprobs`、`advantages`）可用于对比三种 loss 目标：

|**Loss 类型**|**核心目标 / 机制**|**特点与观察重点**|
|---|---|---|
|**`importance_sampling`**（内置）|直接优化 `ratio * advantage`（`ratio = exp(current_logprob - old_logprob)`）|信号最直接，但无裁剪限速，策略更新可能较猛|
|**`ppo`**（内置）|对 `ratio` 裁剪后取 `min(unclipped, clipped)`（裁剪区间由 `1 - eps`、`1 + eps` 约束）|给策略更新加“限速”，在同等奖励下通常更稳健|
|**`cispo`**（自定义 loss）|计算裁剪后的 `clipped_ratio` 并 `.detach()` 作为固定权重，乘以 `target_logprobs * advantages`|不直接将越界项梯度清零，而是用 `.detach()` 固定权重系数，重点优化 `target_logprobs`|

### 用 PyTRIO 实现自定义 Loss（以 CISPO 为例）

- **转换输入：** 通过 `build_custom_forward_datum` 仅保留 `model_input` 与 `loss_fn_inputs["target_tokens"]`，让远端计算当前策略对目标 token 的可求导 logprob；将 `sampling_logprobs` 与 `advantages` 通过闭包传入本地 `loss_fn`。
    
- **编写与提交 `loss_fn`：** 在本地用 PyTorch 计算 `prob_ratio`、裁剪后的 `clipped_ratio.detach()` 与加权目标，返回 `(loss, metrics)`，并改用 `training_client.forward_backward_custom(custom_datums, loss_fn)` 提交。
    
- **可扩展性：** 保留采样、判分与优势计算管线，替换 custom loss 即可拓展到 DAPO、GSPO、Dr.GRPO 或自定义加权目标实验。
    

## 四、 关键监控指标、实验对比与 Demo 简化点

### 核心监控指标

- `reward`：当前 batch 各题 group 平均 reward 的均值。
    
- `frac_degenerate`：组内 reward 全相同、无有效训练信号的 group 比例；偏高说明有效信号少（模型过弱全错或过强全对）。
    
- `rollout/avg_gen_len`：平均生成长度，可辅助观察模型是否在拉长推理过程。
    
- `datums` / `train_tokens`：实际进入训练的 completion 数与非零 advantage token 数。
    
- `loss_mean` / `cispo/clip_fraction`：trainer 返回的平均 loss，以及 CISPO 中 `ratio` 被裁剪的比例（过高可能提示学习率过大或新旧策略偏离过远）。
    

### 实验对比与论文差异

- **对比方法：** 固定超参数后切换 `--loss-fn`（`importance_sampling` / `ppo` / `cispo`），并可结合 `group_size`、`learning_rate`、`temperature`、`cispo_clip_high_threshold` 等多组实验在 SwanLab 中横向对比。
    
- **与论文版 GRPO 的主要简化：**
    
    1. 奖励采用规则化的 `0/1` 判分，未展开讨论 reward model、outcome/process supervision 等设置。
        
    2. 优势仅用 `reward - mean_reward`，未除以组内标准差做标准化（`std_reward`）。
        
    3. 未显式加入 reference KL 约束。