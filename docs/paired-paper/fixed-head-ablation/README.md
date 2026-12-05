# 固定评分头补充实验结果

补充实验比较配对后验回报 PPO（`paired_ppo`）与同预算固定评分头（`fixed_posterior_head`）。原 118 个车间的扩展排名包含全部 16 个方法，合计 4,248 条逐例成绩，其中 4,130 条来自原正式归档，118 条来自新增消融。独立验证在 90 个新车间评估三个已封存的主模型和一个确定性固定头，共 360 条逐例成绩。

| 数据 | 逐例成绩 | 排名与配对统计 | 图与凭证 |
|---|---|---|---|
| 原面板 · 118 例 | [4,248 条成绩](published/paper_assets/seed_scores.csv) · [算例索引](../../../data/instances/paired_paper/index.csv) | [16 法分层排名](published/paper_assets/ranking.csv) · [配对差、区间与胜平负](published/paper_assets/paired_effects.csv) | [效果图](published/paper_assets/fixed_head_effect.png) · [完成凭证](published/verified.json) |
| 独立面板 · 90 例 | [360 条成绩](independent/paper_assets/seed_scores.csv) · [新算例索引](independent/panel/index.csv) | [两法排名](independent/paper_assets/ranking.csv) · [配对差、区间与胜平负](independent/paper_assets/paired_effects.csv) | [效果图](independent/paper_assets/fixed_head_effect.png) · [完成凭证](independent/verified.json) |

每个车间先对主方法的三个种子取均值，再计算与固定头的差值。原面板的主比较使用 90 个车间，长订单流、新布局及小车间的结果分别列在分层排名中。下表的差值和分层自助 95% 区间均以百分点计。

| 主比较 | 主方法履约率 | 固定头履约率 | 主方法减固定头（95% 区间） | 胜 / 平 / 负 |
|---|---:|---:|---:|---:|
| 原主面板，90 例 | 71.701% | 71.470% | +0.231 [−0.066, +0.540] | 22 / 47 / 21 |
| 独立面板，90 例 | 73.237% | 73.183% | +0.054 [−0.208, +0.316] | 17 / 54 / 19 |

两个面板的履约率差区间均跨零。每个 `paper_assets/` 还提供逐车间均值、工况汇总、共同状态计时样本和 SVG 矢量图。各面板的 `timing.json` 记录计时环境，`protocol.json` 记录实验配置和源码身份。[原面板文件](published/) · [独立面板文件](independent/)

本地逐步回放了两组新增的 478 条轨迹、73,455 次决策。两组 CSV 均可还原原始完成凭证中的整表哈希。Windows 按相同算法重算时，原面板四个既有对照的 Wilcoxon p 值分别相差一个双精度浮点间隔，导致该面板的逐位复验报告差异。其余字段及独立面板逐位一致。此处发布的文件保留原始运行数值。[文件哈希及逐项复核记录](publication.json)
