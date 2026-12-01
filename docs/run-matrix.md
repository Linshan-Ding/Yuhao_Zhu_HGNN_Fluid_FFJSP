# 实验运行矩阵

配对后验回报 PPO 正式矩阵已完成。30 个学习作业合计 45,000 个完整 epoch，连同 5 个确定性策略共 35 个部署单元，每个部署单元评估 118 例。逐行矩阵、逐作业成本和完成凭证可直接下载。[35 行正式矩阵](paired-paper/formal/matrix.csv) · [30 个学习作业的成本](paired-paper/formal/paper_assets/training_costs.csv) · [结果与裁决](claim-verdicts.md)

## 历史 HGNN 研究（v2）

第一轮正式矩阵（73 作业）已于 2026-10 完成并发布在 `result/formal/`（标签 `paper2-v1-formal`）。下表为 v2 的矩阵：先预注册试点，通过后启动正式 v2（`result/formal2/`）。动态状态以各根目录的 budget_ledger.json 和各作业 status.json 为准。

## 预注册试点（result/pilot，入口 scripts/run_pilot.py）

| 作业 | 方法 | 种子 | 预算 |
|---|---|---:|---:|
| full_s1 | full | 1 | 500000 |
| full_s2 | full | 2 | 500000 |
| full_s3 | full | 3 | 500000 |
| no_graph_s1 | no_graph | 1 | 500000 |
| no_graph_s2 | no_graph | 2 | 500000 |
| no_graph_s3 | no_graph | 3 | 500000 |
| no_scenario_s1 | no_scenario | 1 | 500000 |
| no_scenario_s2 | no_scenario | 2 | 500000 |
| no_scenario_s3 | no_scenario | 3 | 500000 |
| no_demo_s1 | no_demo | 1 | 500000 |
| no_demo_s2 | no_demo | 2 | 500000 |
| no_demo_s3 | no_demo | 3 | 500000 |
| hgnn_s1 | hgnn | 1 | 500000 |
| hgnn_s2 | hgnn | 2 | 500000 |
| hgnn_s3 | hgnn | 3 | 500000 |
| ppo_s1 | ppo | 1 | 500000 |
| ppo_s2 | ppo | 2 | 500000 |
| ppo_s3 | ppo | 3 | 500000 |

共 18 作业，900 万交互；七条规则零训练。通过门槛与裁决见 preregistration-v2.md。

## 单算例收敛研究（result/instance_epochs，入口 scripts/run_instance_study.py）

当前协议每作业训练 1,500 个完整调度回合，六方法和三种子不变。一个所选算例是 18 作业、27,000 epoch；不带 `--instance` 时覆盖 12 例，共 216 作业、324,000 epoch。交互数按实际消耗记录，不再为该研究设固定交互截止。示范 2,000 步、情景分支、评测均不计回合；正式 v2 的 6,400 万交互预算不变。

历史 `result/instance/` 保存原每作业 100,000 交互协议，已完成的 CS24 18 作业仍为 180 万交互。它与新协议结果不合并；新训练尚未启动。具体定义见 [epoch 协议](instance-study/EPOCH_PROTOCOL.md)。

## 正式 v2（result/formal2）

| 作业 | 方法 | 种子 | 预算 | 入口 |
|---|---|---:|---:|---|
| full_s1 | full | 1 | 1000000 | run_02_train_main.py |
| full_s2 | full | 2 | 1000000 | run_02_train_main.py |
| full_s3 | full | 3 | 1000000 | run_02_train_main.py |
| full_s4 | full | 4 | 1000000 | run_02_train_main.py |
| full_s5 | full | 5 | 1000000 | run_02_train_main.py |
| dqn_s1 | dqn | 1 | 1000000 | run_03_train_comparators.py |
| dqn_s2 | dqn | 2 | 1000000 | run_03_train_comparators.py |
| dqn_s3 | dqn | 3 | 1000000 | run_03_train_comparators.py |
| dqn_s4 | dqn | 4 | 1000000 | run_03_train_comparators.py |
| dqn_s5 | dqn | 5 | 1000000 | run_03_train_comparators.py |
| ddqn_s1 | ddqn | 1 | 1000000 | run_03_train_comparators.py |
| ddqn_s2 | ddqn | 2 | 1000000 | run_03_train_comparators.py |
| ddqn_s3 | ddqn | 3 | 1000000 | run_03_train_comparators.py |
| ddqn_s4 | ddqn | 4 | 1000000 | run_03_train_comparators.py |
| ddqn_s5 | ddqn | 5 | 1000000 | run_03_train_comparators.py |
| a2c_s1 | a2c | 1 | 1000000 | run_03_train_comparators.py |
| a2c_s2 | a2c | 2 | 1000000 | run_03_train_comparators.py |
| a2c_s3 | a2c | 3 | 1000000 | run_03_train_comparators.py |
| a2c_s4 | a2c | 4 | 1000000 | run_03_train_comparators.py |
| a2c_s5 | a2c | 5 | 1000000 | run_03_train_comparators.py |
| ppo_s1 | ppo | 1 | 1000000 | run_03_train_comparators.py |
| ppo_s2 | ppo | 2 | 1000000 | run_03_train_comparators.py |
| ppo_s3 | ppo | 3 | 1000000 | run_03_train_comparators.py |
| ppo_s4 | ppo | 4 | 1000000 | run_03_train_comparators.py |
| ppo_s5 | ppo | 5 | 1000000 | run_03_train_comparators.py |
| hgnn_s1 | hgnn | 1 | 1000000 | run_03_train_comparators.py |
| hgnn_s2 | hgnn | 2 | 1000000 | run_03_train_comparators.py |
| hgnn_s3 | hgnn | 3 | 1000000 | run_03_train_comparators.py |
| hgnn_s4 | hgnn | 4 | 1000000 | run_03_train_comparators.py |
| hgnn_s5 | hgnn | 5 | 1000000 | run_03_train_comparators.py |
| dual_attention_s1 | dual_attention | 1 | 1000000 | run_03_train_comparators.py |
| dual_attention_s2 | dual_attention | 2 | 1000000 | run_03_train_comparators.py |
| dual_attention_s3 | dual_attention | 3 | 1000000 | run_03_train_comparators.py |
| dual_attention_s4 | dual_attention | 4 | 1000000 | run_03_train_comparators.py |
| dual_attention_s5 | dual_attention | 5 | 1000000 | run_03_train_comparators.py |
| no_graph_s1 | no_graph | 1 | 1000000 | run_03_train_comparators.py |
| no_graph_s2 | no_graph | 2 | 1000000 | run_03_train_comparators.py |
| no_graph_s3 | no_graph | 3 | 1000000 | run_03_train_comparators.py |
| no_graph_s4 | no_graph | 4 | 1000000 | run_03_train_comparators.py |
| no_graph_s5 | no_graph | 5 | 1000000 | run_03_train_comparators.py |
| no_scenario_s1 | no_scenario | 1 | 1000000 | run_03_train_comparators.py |
| no_scenario_s2 | no_scenario | 2 | 1000000 | run_03_train_comparators.py |
| no_scenario_s3 | no_scenario | 3 | 1000000 | run_03_train_comparators.py |
| no_scenario_s4 | no_scenario | 4 | 1000000 | run_03_train_comparators.py |
| no_scenario_s5 | no_scenario | 5 | 1000000 | run_03_train_comparators.py |
| no_demo_s1 | no_demo | 1 | 1000000 | run_03_train_comparators.py |
| no_demo_s2 | no_demo | 2 | 1000000 | run_03_train_comparators.py |
| no_demo_s3 | no_demo | 3 | 1000000 | run_03_train_comparators.py |
| no_demo_s4 | no_demo | 4 | 1000000 | run_03_train_comparators.py |
| no_demo_s5 | no_demo | 5 | 1000000 | run_03_train_comparators.py |
| impact_only_s1 | impact_only | 1 | 1000000 | run_03_train_comparators.py |
| impact_only_s2 | impact_only | 2 | 1000000 | run_03_train_comparators.py |
| impact_only_s3 | impact_only | 3 | 1000000 | run_03_train_comparators.py |
| impact_only_s4 | impact_only | 4 | 1000000 | run_03_train_comparators.py |
| impact_only_s5 | impact_only | 5 | 1000000 | run_03_train_comparators.py |
| sensitivity_kmax4_s1 | full | 1 | 500000 | run_04_train_sensitivity.py |
| sensitivity_kmax4_s2 | full | 2 | 500000 | run_04_train_sensitivity.py |
| sensitivity_kmax4_s3 | full | 3 | 500000 | run_04_train_sensitivity.py |
| sensitivity_kmax16_s1 | full | 1 | 500000 | run_04_train_sensitivity.py |
| sensitivity_kmax16_s2 | full | 2 | 500000 | run_04_train_sensitivity.py |
| sensitivity_kmax16_s3 | full | 3 | 500000 | run_04_train_sensitivity.py |
| sensitivity_t03_s1 | full | 1 | 500000 | run_04_train_sensitivity.py |
| sensitivity_t03_s2 | full | 2 | 500000 | run_04_train_sensitivity.py |
| sensitivity_t03_s3 | full | 3 | 500000 | run_04_train_sensitivity.py |
| sensitivity_t07_s1 | full | 1 | 500000 | run_04_train_sensitivity.py |
| sensitivity_t07_s2 | full | 2 | 500000 | run_04_train_sensitivity.py |
| sensitivity_t07_s3 | full | 3 | 500000 | run_04_train_sensitivity.py |
| sensitivity_w003_s1 | full | 1 | 500000 | run_04_train_sensitivity.py |
| sensitivity_w003_s2 | full | 2 | 500000 | run_04_train_sensitivity.py |
| sensitivity_w003_s3 | full | 3 | 500000 | run_04_train_sensitivity.py |
| sensitivity_w03_s1 | full | 1 | 500000 | run_04_train_sensitivity.py |
| sensitivity_w03_s2 | full | 2 | 500000 | run_04_train_sensitivity.py |
| sensitivity_w03_s3 | full | 3 | 500000 | run_04_train_sensitivity.py |

共73作业，6400万交互。CPU单进程一线程，上限8并发；初始化与情景已包含于作业预算。敏感性单因素：kmax4/kmax16（最大未来数）、t03/t07（可靠性阈值）、w003/w03（辅助权重）。
