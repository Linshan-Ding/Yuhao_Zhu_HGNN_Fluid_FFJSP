# 稿件题目、摘要与大纲（建议稿 v0.2）

- 状态：draft，待作者确认（2026-12-03）。
- 已定：不再补充实验（2026-12-03）。大纲只保留正式结果能支撑的小节，修订记录见文末。
- 依据：代码仓库的主方法 `paired_ppo` 与正式结果 `docs/paired-paper/formal/paper_assets/`。事实与数字的出处见 `docs/paper-writing/code-analysis.md`。
- 版式：沿用 v1 稿件的 Elsevier CAS 单栏模板（`cas-sc`，以 JMS 为参照），章节按 `opt-paper-manuscript` 的默认结构排。
- 用法：每条都有编号（T 题目、S 摘要句、§ 章节、D 待定事项），提修改意见时报编号即可。

## 1. 题目

| 编号 | 题目 | 词数 | 侧重与取舍 |
|---|---|---:|---|
| T1（推荐） | Calibrating scenario lookahead with reinforcement learning for on-time order fulfillment in dynamic flexible flow shops | 15 | 写明强化学习的角色是校准前瞻。学习增量大或小，题目都成立 |
| T2 | Posterior scenario planning with learned confidence calibration for order fulfillment in dynamic flexible flow shops | 15 | 规划在前、不出现 reinforcement learning，更保守 |
| T3 | Paired posterior-return actor–critic for on-time order fulfillment in dynamic flexible flow shops | 12 | 方法名直接作题目，与仓库命名一致 |
| T4 | Scenario-assisted reinforcement learning for on-time order fulfillment in dynamic flexible flow shops | 12 | 与 v1 题目只差一个词。现在部署时也做情景模拟，assisted 偏弱 |

T1 的中文对照：用强化学习校准情景前瞻的动态柔性流水车间订单按期履约调度。

题目不再保留 graph。主方法是候选动作集合上的注意力演员–评论家，图网络策略（`hgnn`、`dual_attention`、`full`）现在是对照。

## 2. 摘要

单段，245 词（上限 250），按“背景、需求、缺口、本文、方法两句、结果、意义”排列。方法名暂用 paired posterior-return actor–critic，缩写 PPR-AC（见 D2）。

| 句 | 功能 | 英文 |
|---|---|---|
| S1 | 背景 | Dynamic flexible flow shops commit processing capacity before future orders are known. |
| S2 | 需求 | An order is fulfilled only if its whole route finishes by the due date, so when demand reaches or exceeds capacity each assignment also decides which other orders can be delivered. |
| S3 | 缺口 | However, dispatching rules and learned policies choose from the current shop state alone, and lookahead on a few sampled futures gives noisy estimates that fixed rules cannot weigh. |
| S4 | 本文 | Here we formulate this online problem as an event-driven decision process on public shop information and propose a paired posterior-return actor–critic (PPR-AC). |
| S5 | 方法 1 | At each decision, a Bayesian posterior of the remaining order stream generates future scenarios, and a few candidate assignments are simulated to completion on the same scenarios, which yields exact differences in on-time orders relative to a reference assignment. |
| S6 | 方法 2 | An attention actor–critic trained with proximal policy optimization learns how much confidence to place in these differences and adds a bounded correction. |
| S7 | 结果 1 | On 90 test shops with 24 to 96 orders, PPR-AC outperformed 12 baselines, including dispatching rules, deep reinforcement learning schedulers and lookahead planners. |
| S8 | 结果 2 | It completed 71.7% of the orders on time. |
| S9 | 结果 3 | This rate is 10.5 to 14.5 percentage points above the rules and learned schedulers and 0.4 to 1.9 points above the planners, at a median decision time of 36 ms. |
| S10 | 结果 4 | The same policy also ranked first on shop layouts unseen in training. |
| S11 | 意义 | Production planners can therefore weigh each assignment against anticipated orders within the response time of shop floor control. |

中文对照：

> 动态柔性流水车间必须在未来订单未知时承诺加工产能。订单只有整条工艺路线在交期前完成才算履约，因此当需求达到或超过产能时，每次派工同时决定了其他哪些订单还能交付。然而，调度规则和学习得到的策略只依据当前车间状态做选择，基于少量采样未来的前瞻只能给出带噪声的估计，固定规则无法权衡其可信程度。本文把这一在线问题表述为只用公开车间信息的事件驱动决策过程，并提出配对后验回报演员–评论家方法（PPR-AC）。在每个决策时刻，剩余订单流的贝叶斯后验生成未来情景，少数候选派工在相同情景上被模拟到全部订单结算，由此得到相对参照派工的按期订单数的精确差值。一个带注意力的演员–评论家网络用近端策略优化训练，学习对这些差值给予多大置信度，并加上一个有界修正。在 90 个测试车间（24 至 96 张订单）上，PPR-AC 优于 12 个对照方法，包括调度规则、深度强化学习调度器和前瞻规划器。它使 71.7% 的订单按期完成。这一比例比规则和学习型调度器高 10.5 至 14.5 个百分点，比规划器高 0.4 至 1.9 个百分点，决策时间中位数为 36 毫秒。同一策略在训练中未见过的车间布局上同样排名第一。因此，生产计划人员可以在车间控制的响应时间内，针对预期订单权衡每一次派工。

数字出处（均为主面板 90 例，除非另注）：

| 摘要中的数字 | 来源 |
|---|---|
| 12 个对照 | 3 个规则、7 个学习型调度器、2 个前瞻规划器；预注册判据 12/12 通过（`verdict.json`） |
| 71.7% | `ranking.csv`：71.701% |
| 10.5 至 14.5 | `paired_effects.csv`：对 SPT-mixed +10.451，对 `full` +14.529 |
| 0.4 至 1.9 | 同上：对 `six_arrival` +0.359，对 `legal_rollout` +1.875 |
| 36 ms | `latency.csv`：中位 35.94 ms（P95 为 337.25 ms） |
| 未见布局排名第一 | 新布局面板 8 例：77.691%，第二名 77.344% |

## 3. 大纲

三级标题都给了编号，方便指认。第 5 节的三级条目按 `opt-paper-manuscript` 的默认做法排成段首引导词，不单列编号标题（见 D4）。所有小节都有正式结果支撑。

### 1 Introduction（引言，不设小节，六段）

- P1 背景：按订单生产的柔性流水车间，订单陆续到达，整单按期完成才算履约。负荷从临界到过载时必有订单失约。
- P2 难点：加工不可抢占，派工就是产能承诺；立即派工与等机之间要权衡；未来订单未知。
- P3 现有研究各覆盖一部分：调度规则、端到端深度强化学习、情景前瞻。以定位表（Table 1）收尾。
- P4 本文做法（两三句）：订单流后验、候选派工的配对评估、学习得到的置信校准。
- P5 贡献三条：
  - 问题建模：只用公开信息的事件驱动决策过程，含有支配条件的等机动作和无望订单判定。
  - 方法：后验情景上的配对闭环评估给出精确的按期订单数差，注意力演员–评论家学习置信度和有界修正。
  - 结果：90 个测试车间上 15 个方法中履约率最高（71.7%），比 3 个规则和 7 个学习型调度器高 10.5 至 14.5 个百分点，在未见布局上仍排第一。
- P6 组织结构。

### 2 Literature review（文献综述）

- **2.1 Dynamic scheduling of flexible flow shops with due dates**（动态柔性流水车间与交期类目标）：调度规则、拖期类目标与整单按期履约的区别，插入空闲时间（等机）。
- **2.2 Deep reinforcement learning for production scheduling**（生产调度中的深度强化学习）：值函数、策略梯度、图网络调度器，训练分布与跨算例迁移。对照组的出处在这里交代。
- **2.3 Scenario-based lookahead and its combination with learning**（情景前瞻及其与学习的结合）：rollout、在线随机组合优化、搜索与学习结合、在已有策略附近的有界改进。
- 节末：定位段加 Table 1，不另设小标题。
- 备注：v1 的 `refs.bib` 有 36 条，以图强化学习为主。2.3 的规划类文献需要补充并核实。

### 3 Problem formulation（问题描述与模型）

- **3.1 Problem description**
  - 3.1.1 Shop, products and orders：阶段、非相关并行机、加工资格、单件订单、到达与交期。`data/generator.py`、`environment/problem.py`
  - 3.1.2 Assumptions：不可抢占、中间缓冲不限、订单等值、无望订单立即移出、迟完工不计。`environment/env.py`
  - 3.1.3 Information available online：只有已到达订单、机器占用和工艺目录可见。`environment/public.py`
  - 配 Fig. 1（问题示意）和 Table 2（符号表）。
- **3.2 Mathematical model**
  - 3.2.1 Objective and constraints：最大化按期履约率 η；到达、工序先后、机器不重叠、交期约束。全信息版本即离线参照模型。`environment/offline_cpsat.py`
  - 3.2.2 Capacity load of the order stream：分数路由线性规划给出单位负荷 L*，到达率 λ = ρ / L*。`data/generator.py:capacity_unit_load`

### 4 Paired posterior-return actor–critic（方法，节名即方法名）

节首是总览段加框架图（Fig. 2），不设 Overview 小标题。

- **4.1 Decision process**（决策过程）：决策时刻、公开状态、合法动作（派工加有支配条件的等机）、状态转移、奖励（按期完工增量除以订单数，不折扣）。`environment/env.py`、`environment/public.py`
- **4.2 Posterior model of the order stream**（订单流的后验模型）`agent/_causal_six_population.py`、`agent/paired_dispatch.py:posterior_worlds`
  - 4.2.1 Arrival rate and remaining stream length：到达率网格后验，订单流是否结束与剩余长度。
  - 4.2.2 Product mix and due-date allowance：产品构成的 Dirichlet 后验，交期宽裕尺度的网格后验。
  - 4.2.3 Scenario sampling：两组各 8 个 Sobol 情景，每个情景至多 12 张未来订单，视界 H。
- **4.3 Paired evaluation of candidate assignments**（候选派工的配对评估）`agent/_causal_six_native.py`、`agent/causal_six_kernel.cpp`、`agent/closed_return_kernel.cpp`
  - 4.3.1 Reference assignment and query set：参考规划器给出参照派工，查询集为参照加至多 4 个挑战者。`agent/causal_six.py`、`paired_dispatch.py:76-92`
  - 4.3.2 Causal continuation policy：首动作之后只看已揭示订单的束搜索（宽 4、深 3），以流体对偶价格计价。
  - 4.3.3 Exact return differences by state merging：分支到达相同公开状态后合并，按期订单数差为精确整数。
  - 4.3.4 Paired mean and conservative value：两组均值的平均 μ̂ 与较小者 ℓ̂。配 Fig. 3（配对评估示意）。
- **4.4 Confidence-calibrated scoring network**（置信校准的打分网络）`agent/paired_dispatch.py:102-129`、`agent/experience_graph.py`
  - 4.4.1 Candidate features：每个合法动作 37 维特征。
  - 4.4.2 Network architecture：编码、4 头集合注意力、评论家，共 52,905 个参数。
  - 4.4.3 Scoring rule：后验增益项（置信度 κ、分歧折扣 β）、有界残差、参照与先验项；输出头零初始化时退化为固定打分。
- **4.5 Training method**（训练方法）`scripts/paper_study/training.py`、`scripts/resource_price_learning.py`、`scripts/experience_graph_learning.py`
  - 4.5.1 Prefitting on generated shops：108 个生成车间的语料，750 步。
  - 4.5.2 Online training：125 批，每批 12 个完整回合；PPO、配对策略梯度、见证轨迹模仿。
  - 4.5.3 Model selection on calibration shops：18 个校准车间，在第 12、300、600、900、1200、1500 回合比较。
  - 配 Algorithm 1（单个决策时刻的在线决策）和 Algorithm 2（训练与选模）。

### 5 Computational experiments（计算实验）

- **5.1 Experimental setup**
  - 5.1.1 Test instances and data separation：118 个车间（主面板 90、长订单流 12、新布局 8、小规模 8），固定训练车间，订单流指纹隔离。`configs/paired_paper.json`、`scripts/paper_study/design.py`
  - 5.1.2 Compared methods：3 个规则、7 个学习型调度器、2 个前瞻规划器、2 个消融，附信息与计算预算表。
  - 5.1.3 Training protocol and budgets：种子 11、12、13，每个学习方法 1,500 个完整回合。
  - 5.1.4 Evaluation metrics and statistical analysis：精确分数、先种子后车间平均、工况内分层自助区间、逐例胜平负、预注册判据。`scripts/paper_study/reporting.py`
- **5.2 Training convergence**
  - 5.2.1 Training curves by episode type：采样、贪心、见证重放分开画；学习对照的训练曲线。`training_epochs.csv`
  - 5.2.2 Checkpoints selected on calibration shops：三个种子保留第 300、12、300 回合的模型。
  - 边界：贪心成绩在训练车间上全程 16/24，不写“持续改进”。
- **5.3 Comparison with baselines**
  - 5.3.1 Overall ranking on the main panel：15 个方法的排名表。`ranking.csv`
  - 5.3.2 Paired differences against each baseline：差值、区间、胜平负。`paired_effects.csv`
  - 5.3.3 Gap to full-information optimal schedules：8 个小车间，CP-SAT 全部证明最优，平均差 5.9 个百分点。`offline_gaps.csv`
- **5.4 Generalization to longer order streams and new shop layouts**：长订单流 12 例（对最强规划器 6 胜 6 负，照实写），新布局 8 例（+2.43 个百分点）。
- **5.5 Ablation study**
  - 5.5.1 Paired posterior evaluation removed：`no_posterior_ppo`，−0.517 个百分点。
  - 5.5.2 Disagreement discount removed：`mean_return_ppo`，−0.166 个百分点，区间跨零。
  - 5.5.3 Reference planner alone：`six_arrival`，−0.359 个百分点。
  - 边界：学习部分的单独贡献没有对应实验，正文不下论断，写进结论的局限段。
- **5.6 Effects of instance factors**：订单数、负荷和交期松紧对履约率及相对优势的影响，共 18 个工况，配 Fig. 6。`conditions.csv`
- **5.7 Computational efficiency**
  - 5.7.1 Decision time：同一批 180 个状态上的延迟分布。`latency.csv`、`latency_samples.csv`
  - 5.7.2 Training cost：训练时长与辅助决策步。`training_costs.csv`
- **5.8 Managerial insights**（三到四条，每条落到一个数字或一张表）
  - 负荷达到或超过产能时，前瞻类方法比规则多交付约 10 个百分点的订单。
  - 模拟预算换来的履约收益与决策时间的对应关系（7 ms 的规划器与 36 ms 的本文方法）。
  - 收益最大的工况是 48 单、负荷 1.6；96 单、负荷 1.6 时落后于参考规划器。
  - 同一策略可用于产品、阶段和机器数不同的布局。

### 6 Conclusions（结论，不设小节，四段）

- 做了什么。
- 主要结果。
- 局限（一段，写成可判定的条件）：只在本生成器分布上测试；3 个训练种子；对最强规划器的增益为 0.36 个百分点且 51/90 例平局；长订单流上胜负各半；训练车间上贪心成绩不变；决策时间约为参考规划器的 5 倍；开发阶段依次打开过多个选型面板；与参考规划器的差距没有把模拟预算和学习两部分分开；学习型对照只在固定训练车间上训练，没有用生成车间的辅助数据；情景数、查询动作数和打分常数没有做敏感性分析。
- 未来方向（两到三条）：突发到达下的后验失配、订单价值不等、有限缓冲与加工时间不确定。

### Appendix（附录）

- **A. Properties of the paired evaluation**：状态合并后差值精确的命题、零初始化时与固定打分等价、单次决策的复杂度、离线模型保序整数时间映射的精确性。
- **B. Features, hyperparameters and computing environment**：37 维特征表、超参数表、软硬件环境。
- **C. Instance generation and data separation**：生成器、流体线性规划、先验拟合（720 个车间）、指纹隔离。
- **D. Baseline specifications**：12 个对照的设置，两个规划器的细节。
- **E. Supplementary results**：逐工况与逐例结果、未校正的 Wilcoxon p 值、训练诊断、开发与选型历史。

### Back matter（声明小节，见 D5）

v1 稿件带五项：CRediT authorship contribution statement、Declaration of competing interest、Data availability、Acknowledgments、Declaration of generative AI and AI-assisted technologies in the writing process。

## 4. 图表与算法清单

- 示意图：Fig. 1 问题示意；Fig. 2 方法框架；Fig. 3 配对评估与分支合并。
- 数据图：Fig. 4 训练曲线（按回合类型）；Fig. 5 主面板对比；Fig. 6 18 个工况的差值热图；Fig. 7 决策时间分布。
- 表：Table 1 定位表；Table 2 符号表；Table 3 算例设计；Table 4 对照方法与预算；Table 5 主结果；Table 6 泛化面板；Table 7 消融；Table 8 离线最优差；Table 9 计算效率。
- 算法：Algorithm 1 在线决策；Algorithm 2 训练与选模。

## 5. 待定事项

- **D1 方法定位与 `six_arrival` 的角色。** 建议稿把方法写成两层：后验情景规划层加学习校准层。`six_arrival` 在方法节是给出参照派工的参考规划器（§4.3.1），在实验节仍作为对照单列（与预注册一致），同时出现在消融表（§5.5.3）。
- **D2 方法名与缩写。** 暂用 paired posterior-return actor–critic（PPR-AC），与仓库里的“配对后验回报演员–评论家”一致。
- **D3 摘要 S9 是否写出对规划器的差距。** 建议保留“0.4 to 1.9 points above the planners”，正文表格里读者看得到这个数。删掉则 S9 更有冲击力，但容易被认为摘要说过头。
- **D4 结构。** 不设 Discussion，实践启示写成 §5.8，局限并入结论；第 5 节的三级条目排成段首引导词。v1 稿件有 Discussion 和实验节三级标题，要沿用 v1 的排法请指出。
- **D5 声明小节与目标刊物。** 五项声明保留哪几项；目标刊物是否仍是 JMS（兼顾 RCIM）。
- **D6 补充实验（已定，2026-12-03）。** 不再补充实验。原 §5.5.4 至 §5.5.6 和 §5.6.2 已删除，§5.6 改名为 Effects of instance factors。
- **D7 摘要 S3 的缺口表述。** “learned policies choose from the current shop state alone”需要文献综述支撑，文献核查后可能要收紧措辞。

## 6. 修订记录

- v0.2（2026-12-03）：作者决定不再补充实验。删除 §5.5.4 至 §5.5.6 和 §5.6.2；§5.6 由 Sensitivity analysis 改名为 Effects of instance factors；§5.5 加一条论断边界；结论的局限段增加三条没有实验回答的问题。
- v0.1（2026-12-03）：初稿。
