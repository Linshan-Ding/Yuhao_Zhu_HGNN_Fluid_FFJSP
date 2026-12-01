# 单算例 epoch 协议修订与验证（2026-10-22）

用户确认每方法、每种子训练 **1,500 个完整调度回合**。本轮完成代码、测试与旧结果重绘，**没有启动新的完整训练**。默认所选算例仍为 `CS24-R1.3-K1.5-r1`；六方法 × 三种子共 18 作业、27,000 回合。完整 12 算例入口仍可用，但本次没有启动。

## 训练与计数

训练本来就反复使用指定固定算例。新协议直接记录每个训练回合的最终履约率，取消周期性及初始化贪心评测；结束后管线仍评测一次最终贪心模型，以区分随机探索中的训练表现和最终部署表现。这不能代替未见算例泛化测试。

一个 epoch 要求算例所有订单均有最终结果（履约或确定失败）、环境正常终止。无望订单会按既有环境规则放弃，不额外加工剩余工序。截断视为失败，不计入 epoch；示范、情景分支和评测也不计入。8 个训练环境共享完成计数，临近目标时限制新回合启动，完成在途回合后恰好停止。

PPO 采样批量、网络、内部优化轮数及其他算法超参数保持不变；调度 epoch 与优化循环 `update` 分开。一个回合可能跨多次更新，一次更新前也可能完成多个回合。原始 updates 流的历史 epoch 字段仍表示内部优化循环，不能直接用作调度回合坐标；新 `epochs.json`、`log.jsonl` 和最终检查点明确记录完成回合。

新结果根为 `result/instance_epochs/`，旧结果 `result/instance/` 不续接到新协议。新模式预算上限为 null，交互与失败预留继续持久化、汇总和审计；正式 v2 的 73 作业／6,400 万交互预算不变。检查点保存回合历史、环境状态、模型/优化器及 RNG；恢复按已提交 update 截断日志，恢复相同训练轨迹。

## 图表与历史结果

- 主图 [instance_convergence_epoch.png](../../result/instance/CS24-R1.3-K1.5-r1/paper_assets/instance_convergence_epoch.png)：按同一完整回合序号对齐各方法固定的三个种子，再作 50 回合向后移动均值。开头使用已有回合；每个方法仅显示所有种子都有记录的区间。
- [instance_epoch_seeds.png](../../result/instance/CS24-R1.3-K1.5-r1/paper_assets/instance_epoch_seeds.png)：**每个完整回合都有一个原始点**，无抽点；线为逐种子 50 回合移动均值。所有方法使用相同横轴范围。
- [instance_epoch_diagnostics.png](../../result/instance/CS24-R1.3-K1.5-r1/paper_assets/instance_epoch_diagnostics.png)：损失、熵、KL、累计接受偏好更新；每个种子保留真实更新位置，不作错位平均。更新并非每回合一次，因此诊断图不要求每回合有点。

累计交互图已移除，审计所需交互数、旧监测表和原始记录继续保留。原始逐回合值见 [instance_training_epochs.csv](../../result/instance/CS24-R1.3-K1.5-r1/paper_assets/instance_training_epochs.csv)，汇总 CSV 保留未平滑均值和样本标准差。PDF/SVG 与 PNG 同名。

旧实验共重建 **25,258** 个完整回合，各作业 1,166～1,648 回合；它们仍由原来的每作业 100,000 交互截止，不补齐到 1,500，不冒充新实验结果。旧 18 作业训练消耗仍为 1,800,000；89 个历史输入文件哈希均未变化。新坐标说明优化进展，不说明等交互或等时间效率。

| 方法 | 种子 1 回合 | 种子 2 回合 | 种子 3 回合 | 主图末回合 |
|---|---:|---:|---:|---:|
| full | 1300 | 1304 | 1166 | 1166 |
| no_graph | 1312 | 1232 | 1224 | 1224 |
| no_scenario | 1645 | 1648 | 1494 | 1494 |
| no_demo | 1283 | 1240 | 1239 | 1239 |
| hgnn | 1534 | 1479 | 1541 | 1479 |
| ppo | 1569 | 1538 | 1510 | 1510 |

## 本轮验证

全部使用 `E:\anaconda3\envs\python3.13\python.exe`，Python 3.13.7、PyTorch 2.11.0+cu128，Windows 11，训练使用 CPU。

- **76 项回归测试通过，284.19 秒**；见 [JUnit 记录](epoch_tests.xml)。新增覆盖六方法完整回合训练、目标小于环境数量时不超额、正常终止/截断、目标身份、固定种子对齐、恢复一致性及导出校验。恢复测试的最终模型参数、回合曲线和交互计数与连续训练完全相同。
- 修复最终所有环境均终止时对空列表求 bootstrap 的边界错误；结束后无未完成训练环境。
- 隔离 **2 个真实子进程**完成 full/PPO 各 4 回合微型管线：训练、最终评测、CP-SAT、原始记录审计、统计、图表均通过。首次耗时 27.63 秒、245 次工程交互，其中训练 122 次；两进程 PID 37856/28000 的执行时间区间重叠。反复复用新增交互 **0**。见 [管线凭证](epoch_pipeline_evidence.json)。微型结果不是性能证据。
- 纯重绘通过禁用模拟器调用的探针，确认不训练、不评测、不重新选择教师。检查点、日志、原始分块、统计表与图表哈希均校验；图表已人工查看，无文字遮挡或图例裁切。见 [导出探针](epoch_export_probe.json) 与 [本轮证据索引](epoch_protocol_evidence.json)。

本轮是此协议变更的回归与定向管线验证，未冒充全新正式规模资源验收。实际训练入口仍要求最终源码的完整工程冒烟通过，并检查当时的可用资源；不会绕过验收或自动启动训练。

## 命令

```powershell
$Python = 'E:\anaconda3\envs\python3.13\python.exe'
# 本轮已执行：回归、隔离微型管线、旧结果纯绘图
& $Python -B -X utf8 -m pytest tests -q
& $Python -B -X utf8 scripts/check_epoch_study.py
& $Python -B -X utf8 scripts/export_instance_study.py 1 --instance CS24-R1.3-K1.5-r1 --legacy

# 后续明确启动时使用；本轮没有执行，入口先完成完整冒烟
& $Python -B -X utf8 scripts/run_instance_study.py 1 --instance CS24-R1.3-K1.5-r1
```

配置与字段说明见 [README](../../README.md)、[数据字典](../data-dictionary.md)、[运行矩阵](../run-matrix.md)；原结果分析仍见 [历史 CS24 报告](CS24_CONVERGENCE_ANALYSIS.md)。
