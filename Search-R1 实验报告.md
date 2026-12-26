
## 一、 实验摘要

本实验在 `agentic-rl-lab/experiments/search-r1` 目录下，基于 **Qwen/Qwen3.5-4B** 与 **DeepSeek Search** 检索后端完成了 20 步 Agentic RL 训练（`questions-per-batch=8`、`group-size=8`、`save-every=5`），并在固定 70 题评测集上对比了 **Base** 与 **Step 20** 的表现。
  
**核心结论**：20 步训练带来了显著的离线评测提升——**Macro Exact Match 从 34.3% 提升至 48.6%（+14.3 pp）**，**Valid Answer Format Rate 提升 +20.0 pp（Step 20 达 98.6%）**，且两次评测的检索成功率均为 100%。但训练过程波动较大（Step 6 出现 `correct_rate=0.031` 的低谷，Step 20 收尾回落至 `0.281`），说明当前步数与批次规模下策略稳定性仍有提升空间。
  

## 二、 实验配置与产物

- **训练命令**：`uv run python train.py --max-steps 20 --questions-per-batch 8 --group-size 8 --save-every 5 --base-model Qwen/Qwen3.5-4B --search-backend deepseek --run-name search-r1-qwen35-4b-deepseek --swanlab-mode online`
    
- **监控记录**：SwanLab Run `search-r1-qwen35-4b-deepseek`（`hkce0aam`）
    
- **总训练时长**：约 44 分 27 秒（各步 `step_time` 累加为 `2667.0s`，单步均值约 `133.4s`）
    
- **保存的权重与状态**：每 5 步保存一次 `state` 与 `sampler_weights`（Step 5、10、15、20 及 `final`），均位于 `trio://run_jzvftcgng9wh/...`
    

## 三、 训练过程分析（Step 1–20）
<img width="2535" height="1263" alt="image" src="https://github.com/user-attachments/assets/3ab672b6-fbd2-4293-9c44-f3fd0d72e1ea" />

### 3.1 阶段统计

|**阶段**|**平均 mean_reward**|**平均 correct_rate**|**平均 mean_search_calls**|**趋势观察**|
|---|---|---|---|---|
|Step 1–5|0.390|0.404|1.69|起步爬升，Step 5 达到阶段高点（0.625）|
|Step 6–10|0.379|0.398|1.79|剧烈震荡，Step 6 跌至 0.031 后恢复|
|Step 11–15|0.469|0.479|1.81|中枢上移，Step 14 出现一次明显回撤（0.141）|
|Step 16–20|0.510|0.516|1.57|整体最高，Step 19 达 0.750，Step 20 回落至 0.281|
|**全 20 步均值**|**0.476**|**0.483**|**1.71**|整体向上，但尾部与谷值方差大|

### 3.2 关键现象与异常定位

1. **奖励与准确率高度对齐，但存在“塌陷步”**：多数步 `mean_reward` 与 `correct_rate` 仅差 `0.000~0.023`，说明奖励主要由答案正确性主导。但 **Step 6**（`correct_rate=0.031`, `mean_search_calls=2.39`, `loss_tokens=11514`）、**Step 14**（`0.141`）和 **Step 20**（`0.281`）均出现明显下跌，典型表现为“检索次数偏高/有效命中下降”。
    
2. **检索调用与 Token 开销正相关**：高搜索步数通常伴随更高的 `input_tokens` 与 `loss_tokens`（如 Step 12 `mean_search_calls=2.36`、`loss_tokens=26719`；Step 6 `2.39`、`11514`），说明多轮检索失败会放大长上下文训练成本。
    
3. **`loss_mean` 整体极小且符号交替**：范围大致在 `-0.0150`（Step 11）到 `+0.0266`（Step 9），未出现梯度爆炸或 NaN，但 Step 4（`0.0242`）、Step 9（`0.0266`）、Step 10（`0.0231`）的相对跳变值得结合 KL/clip 指标进一步排查。
    
4. **后期单步耗时拉长**：Step 18–20 的 `step_time` 达到 `167.0s~206.5s`，明显高于中段部分步骤，可能与远端采样/检索延迟或检查点保存开销有关。
    

## 四、 离线评测结果分析（Fixed 70-Question Set）

|**指标**|**Base**|**Step 20**|**变化量**|**备注**|
|---|---|---|---|---|
|Macro Exact Match|34.3%|48.6%|**+14.3 pp**|固定 70 题，同 DeepSeek 后端<br>|
|Valid Answer Format Rate|~78.6%（反推）|98.6%|**+20.0 pp**|输出格式规范化效果显著<br>|
|Search Success Rate|100%|100%|0.0 pp|检索链路可用性稳定|
<img width="3762" height="2003" alt="image" src="https://github.com/user-attachments/assets/b22acdc6-43f9-4492-ad02-24133da2e0f7" />

### 图表审阅建议（`deepseek_api_base_vs_step30.jpg`）

- **优点**：核心结论标注清晰，对比了同一后端下的 EM 与格式合规率。
    
- **待修正细节**：两张子图均使用了裁切后的聚焦纵轴（左图 `38%–46%`、右图 `80%–96%`），导致 Base 柱体在图中不可见；同时存在局部文字重叠/溢出（如右图横轴标签与顶部数字排版异常），建议在汇报或论文中改为从 0 起始（或显式标注断轴符号）并修复标签布局。
    

## 五、 风险、局限与下一步建议

1. **样本与步数偏少**：20 步（每步 8 题 × 8 组）更适合验证端到端闭环与格式对齐，建议扩展至 50–100+ 步并增加独立验证集/多次采样均值评估。
    
2. **定位 Step 6 / Step 14 / Step 20 低谷**：导出这三步的 rollout 样本，区分是 **DeepSeek 检索返回空/噪声**、**推理截断**，还是 **组内优势归一化导致的策略震荡**。
    
3. **补充可观测性指标**：在 `train.py` / SwanLab 中增加 `kl_divergence`、截断率、空检索率与分阶段耗时（rollout vs. search vs. backward），便于区分算法问题与系统抖动。
    
4. **对齐脚本与产物命名**：此前 `analyse.py` 预设为 `Step 30` 且文件名不含 `_deepseek_api`，后续建议统一命名规范并在分析脚本中显式记录评测步数与后端标签。
