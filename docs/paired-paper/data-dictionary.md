# 论文结果数据字典

所有路径均相对于本轮输出目录。正式默认目录为 `result/paired_paper/`。冒烟的字段相同，输出目录和种子单独设置。

| 文件与主键 | 读法 |
|---|---|
| `matrix.csv` 的 `method,seed` | 一个已部署策略占一行。学习方法的种子为 11、12、13，确定性方法以 0 标记一次部署。每行给出训练 epoch 和评估车间数 |
| `freeze.json`、`models.json` | 前者列出源码、配置、输入和面板指纹，后者在评估前登记各策略完成凭证的指纹 |
| `policies/<method>/s<seed>/` | `weights.npz` 是按参数名保存的数值张量，`spec.json` 指定网络配置。完整性校验覆盖权重、训练曲线、诊断和成本 |
| `paper_assets/seed_scores.csv` 的 `case,method,seed` | 每行是一次完整在线排程。`orders` 为订单总数，`completed` 为按期履约整单数，`eta = completed / orders`。`steps` 包括派工和等待，`waits` 单列等待次数 |
| `evaluations/<method>/s<seed>/<case>.json` | `data.score.fulfilled` 给出按期订单编号，`data.trace` 按步记录实际动作及该步新增履约数。`verify` 用算例 CSV 和原始动作重新结算每张订单 |
| `paper_assets/case_means.csv` 的 `case,method` | 先在同一车间对该方法的训练种子等权平均。`exact` 保存精确分数，`mean_eta` 是浮点显示值 |
| `paper_assets/ranking.csv` 的 `tier,method` | 每个用途内按车间等权。`seed_sd` 是各独立种子面板均值的样本标准差，确定性方法和单种子工程运行留空 |
| `paper_assets/paired_effects.csv` 的 `tier,other` | `delta` 为主方法减对照的平均履约率差，乘以 100 即百分点。`wins,ties,losses` 按逐例精确差计数，`ci_low,ci_high` 是工况内配对重抽样得到的区间 |
| `paper_assets/conditions.csv` 的 `tier,method,factor,level` | 按订单数、阶段数、负荷、交期系数以及联合工况分别汇总。同一车间会出现在不同因素的汇总中 |
| `paper_assets/training_epochs.csv` 的 `method,seed,epoch` | 每一行都已结算训练车间的全部订单。`role` 区分随机 PPO 回合、分支探索、回放、更新前后贪心及常规学习对照回合。收敛图散点是该 epoch 的跨种子均值，线是移动均值，阴影是各训练种子移动均值的最小至最大范围 |
| `paper_assets/optimization.csv`、`training_costs.csv` | 更新按方法保存。主方法和两个消融的诊断包括策略熵、梯度范数及已保留模型的校准集履约率。成本表逐作业记录用时、固定车间的决策步、辅助决策步和所用模型轮次 |
| `paper_assets/latency_samples.csv` 的 `method,seed,case,step,repeat` | 同一公开状态的单次决策墙钟时间，单位毫秒。`latency.csv` 按方法给出样本数、均值、中位数和 95 分位数 |
| `paper_assets/offline_gaps.csv` 的 `case,method` | 给出在线均值、求解器状态、离线可行值与上界。仅在 `OPTIMAL` 时填入离线最优履约率减在线履约率，原始排程和回放在 `references/` |
| `paper_assets/verdict.json`、`verified.json` | 前者是对预设研究判据的回答，后者记录工程复验、实际重放的步数与结算的订单数。科学判据未通过时，完整的实验结果仍可通过工程复验 |

[正式实验规格](experiment-spec.md) · [运行命令](../../README.md)
