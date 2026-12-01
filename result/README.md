# 结果目录说明

配对后验回报 PPO 的论文表图、4,130 条逐策略逐例成绩、逐 epoch 记录及复核凭证均可在 GitHub 阅读。作者本地的 `paired_paper/` 另含 30 组模型权重与原始排程。`paired_paper_smoke/` 用于工程自检。[正式结果与论文结论](../docs/claim-verdicts.md) · [运行命令](../README.md) · [论文数据字典](../docs/paired-paper/data-dictionary.md)

| 目录 | 内容 | 代码版本 |
|---|---|---|
| `formal/` | 第一轮正式实验（73 作业、6,400 万交互、50 例固定网格）的已发布结果：日志、评测、统计、表图；不含模型与原始轨迹。**原封保留**，分析见 [docs/results-analysis.md](../docs/results-analysis.md) | 标签 `paper2-v1-formal`（提交 `92f276a`）；用当前代码无法再通过其身份校验，这是预期的 |
| `pilot/` | 第二轮预注册试点（[docs/preregistration-v2.md](../docs/preregistration-v2.md)）：6 配置 × 3 种子 × 50 万交互，裁决在 `pilot_verdict.json` | 当前代码 |
| `formal2/` | 第二轮正式实验（试点通过后启动） | 当前代码 |
| `instance/` | 历史单算例交互预算实验；已完成 CS24 的 18 作业。当前 epoch 图从原始完成事件重建，原训练记录保留 | 冻结于各作业 manifest；用 `export_instance_study.py --legacy --instance <ID>` 重绘 |
| `instance_epochs/` | CS24 的 18 个作业各完成 1,500 个完整回合，共 27,000 个，附逐回合数据、优化诊断和图 | [结果与完成凭证](instance_epochs/CS24-R1.3-K1.5-r1/) |
| `engineering/` | 工程冒烟与验收证据 | 各自目录记录身份 |

公开单算例目录提供报告、表图、逐回合汇总和完成凭证。完整的训练检查点、恢复数据及逐步轨迹由本地实验流程生成。
