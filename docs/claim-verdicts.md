# 配对后验回报 PPO 正式结果与论文结论

本轮正式实验在 Linux CPU 集群上完成。交付时的工程清单记录的是训练开始前的状态。本页依据正式作业回传的数据。固定主方法为 `paired_ppo`，目标为最大化整张订单按期履约的比例。独立训练种子为 11、12、13。[正式协议](paired-paper/experiment-spec.md) · [运行矩阵](paired-paper/formal/matrix.csv) · [原始正式报告](paired-paper/formal/paper_assets/REPORT.md)

## 完成情况

| 项目 | 核对结果 |
|---|---|
| 作业与训练 | 22 个 Slurm 逻辑作业位最终完成。10 个学习方法各训练 3 个种子，30 个作业各完成 1,500 个完整 CS24 回合，共 45,000 个。3 个规则和 2 个规划器各部署一次，合计 15 个方法、35 个策略单元 |
| 基准与在线评估 | 90 个主比较、12 个长订单流、8 个新布局和 8 个离线参照小车间，共 118 个。每例均有 35 份在线结果，共 4,130 条 |
| 独立复验 | 在隔离副本上使用 Windows、Python 3.13.7 重新运行正式 `verify`，耗时 224.12 秒。重放 661,579 次决策，核对 261,240 张订单。本地所得凭证与集群凭证逐字段相同 |
| 计算成本与离线参照 | 31,500 个同状态计时样本。8 个小规模算例均由全信息 CP-SAT 证明最优，存档排程通过物理回放 |

训练使用集群的 Linux、Python 3.11.13、PyTorch 2.6.0+cpu、NumPy 2.2.6 和 OR-Tools 9.11.4210。本地复核还核对了 137 个源码与输入文件、30 组已训练网络的张量哈希，以及 35 个策略在同一批 180 个公开状态上各 5 次的实测记录。从证据包重算出的 60 行分层排名、56 行配对效应、1,770 行逐例均值、855 行工况汇总均与发表表格一致。[本地独立复核](paired-paper/validation/formal-recheck.json) · [集群正式凭证](paired-paper/formal/verified.json) · [源码与数据身份](paired-paper/formal/freeze.json) · [集群软件版本与发布文件哈希](paired-paper/formal/publication.json)

## 主面板与消融

**主方法在 90 例主面板、15 个方法中以 71.701% 的平均履约率排名第一。** 先在每个车间内对训练种子等权平均，再对车间等权。按预先登记的“更高均值且逐例胜数大于负数”判据，主方法对 12 个外部对照全部达标。消融另行配对。下表各差值均为主方法减对照，单位为百分点。[全部排名](paired-paper/formal/paper_assets/ranking.csv) · [完整配对结果](paired-paper/formal/paper_assets/paired_effects.csv) · [预注册判据结果](paired-paper/formal/paper_assets/verdict.json)

| 对照 | 平均履约率 | 履约率差及分层 95% 区间 | 胜 / 平 / 负 |
|---|---:|---:|---:|
| 六单到达情景规划器（最强外部对照） | 71.343% | +0.359 [+0.027, +0.733] | 22 / 51 / 17 |
| 仅使用组均值的消融 | 71.535% | +0.166 [−0.069, +0.409] | 21 / 50 / 19 |
| 移除额外后验终局模拟的消融 | 71.184% | +0.517 [+0.278, +0.787] | 39 / 39 / 12 |
| 合法事件前瞻规划器 | 69.826% | +1.875 [+1.339, +2.431] | 56 / 23 / 11 |
| 混合最短加工时间（最高均值规则） | 61.250% | +10.451 [+9.383, +11.566] | 86 / 4 / 0 |

与六单规划器相比，51 个车间平局，平均增益较小。分层自助均值区间为 [+0.027, +0.733] 个百分点，附录的双侧 Wilcoxon 原始 p 值为 0.0989。二者分别描述均值差与配对秩，论文应给出检验口径。区间以这三个已训练种子为条件。移除额外终局模拟时性能下降，支持该组件在本协议中的贡献。完整策略与仅用组均值的区间跨零，组间分歧修正带来的独立增益仍有不确定性。[逐车间均值](paired-paper/formal/paper_assets/case_means.csv) · [逐策略逐例数据](paired-paper/formal/paper_assets/seed_scores.csv)

## 泛化、工况与离线最优

| 面板 | 算例数 | 主方法履约率 | 相对六单规划器的差及分层 95% 区间（百分点） | 胜 / 平 / 负 |
|---|---:|---:|---:|---:|
| 主比较 | 90 | 71.701% | +0.359 [+0.027, +0.733] | 22 / 51 / 17 |
| 长订单流 | 12 | 67.918% | +0.166 [−0.333, +0.622] | 6 / 0 / 6 |
| 五／七阶段新布局 | 8 | 77.691% | +2.431 [+1.736, +3.125] | 6 / 1 / 1 |
| 小规模参照 | 8 | 73.611% | +1.042 [0.000, +2.083] | 1 / 7 / 0 |

四个面板中主方法的样本均值均排第一。长订单流上的胜负各半，外推到更长订单流时仍需证据。主面板的 18 个联合工况中，相对六单规划器有 11 个工况均值更高、4 个持平、3 个更低。按 24、48、96 单分别汇总，差值为 +0.231、+0.671、+0.174 个百分点。八个小车间的全信息最优履约率均值为 79.514%，主方法为 73.611%，平均相差 5.903 个百分点，3 例达到离线最优。[因素分解](paired-paper/formal/paper_assets/conditions.csv) · [逐例最优差](paired-paper/formal/paper_assets/offline_gaps.csv)

## 训练曲线与部署成本

主方法在固定训练车间的随机 PPO 回合中，前 300 个与最后 300 个 epoch 内的平均履约率分别为 65.458% 和 67.188%，每个窗口含三个种子合计 600 次随机排程。同期各批更新后的贪心排程均值均为 66.667%。正式部署由训练期校准集择优，种子 11、12、13 分别使用第 300、12、300 个 epoch 的模型。三个作业均训练至 1,500 个完整 epoch。论文可以报告采样履约率的变化，固定算例上贪心策略持续改善的主张缺少支持。[逐 epoch 数据](paired-paper/formal/paper_assets/training_epochs.csv) · [收敛图](paired-paper/formal/paper_assets/training.svg) · [优化诊断数据](paired-paper/formal/paper_assets/optimization.csv) · [诊断图](paired-paper/formal/paper_assets/optimization.svg)

主方法三个种子的记录训练时长合计 11.11 作业小时。同状态推断中，主方法的中位数和 P95 分别为 35.94 和 337.25 毫秒，六单规划器为 7.22 和 57.49 毫秒。主方法的小幅履约收益伴随约 5 倍的中位决策延迟。集群在每个策略内部串行计时，多个策略单元可在集群并发执行。计时包含公开状态上的特征构造与动作选择，适用于本轮软硬件和运行负载。[训练成本](paired-paper/formal/paper_assets/training_costs.csv) · [延迟汇总](paired-paper/formal/paper_assets/latency.csv) · [原始计时](paired-paper/formal/paper_assets/latency_samples.csv)

## 论文结果与复核入口

| 用途 | 文件 |
|---|---|
| 查看主表、消融和三个扩展面板 | [中文报告](paired-paper/formal/paper_assets/REPORT.md) · [各组排名](paired-paper/formal/paper_assets/ranking.csv) · [主比较图](paired-paper/formal/paper_assets/ranking.svg) |
| 导出论文图 | [排名 PNG](paired-paper/formal/paper_assets/ranking.png) · [训练 PNG](paired-paper/formal/paper_assets/training.png) · [优化 PNG](paired-paper/formal/paper_assets/optimization.png)，同目录提供三种 SVG |
| 核对部署身份与逐例排程成绩 | [模型封存清单](paired-paper/formal/models.json) · [逐例成绩与轨迹指纹](paired-paper/formal/paper_assets/seed_scores.csv) · [正式算例索引](../data/instances/paired_paper/index.csv) |
| 校验与重现 | [导出清单](paired-paper/formal/paper_assets/manifest.json) · [发布清单](paired-paper/formal/publication.json) · [数据字典](paired-paper/data-dictionary.md) · [运行命令](../README.md) |

从 GitHub 克隆后，执行 `python scripts/publish_paper_results.py --check-tables` 可直接校验本页对应的正式表图、矩阵和凭证。本地完整推断证据包含 4,353 个文件，其中有 30 组网络权重、4,130 条原始排程、逐策略计时和 CP-SAT 排程。上文的物理回放使用了这些原始记录；公开的逐例成绩中保留了每条轨迹的 SHA-256 指纹。
