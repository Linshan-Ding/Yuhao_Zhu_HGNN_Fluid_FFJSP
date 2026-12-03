# 论文代码仓库解析：动态订单柔性流水车间的配对后验回报演员–评论家

本文供撰写论文时查阅，内容依据仓库当前代码（分支 `claude/epic-noether-xzua5s`，基于提交 `50d55dbd`）和已发布的正式结果。每条结论都注明代码或数据位置。公式按代码实际行为写出，常数与代码一致。凡是论文中容易说过头的地方，都单独标注了证据边界。

> 阅读顺序建议：先看 §0 一页摘要和 §8 主张边界，再按需查方法（§3）、实验（§5–§7）和审稿风险（§10）。

---

## 0. 一页摘要

| 项目 | 内容 |
|---|---|
| 问题 | 在线动态订单柔性流水车间（FFS，Flexible Flow Shop）。订单陆续到达，未来不可见。每单为单件，依次经过全部阶段；阶段内是带资格约束的非相关并行机；加工不可抢占 |
| 目标 | 最大化**整单按期履约率** $\eta=\frac1S\sum_s\mathbb 1[C_s\le d_s]$ |
| 决策 | 每个决策时刻选择"哪张已到达订单派到哪台空闲机器"，或在满足支配条件时"等机"（Wait） |
| 主方法 | `paired_ppo`，配对后验回报演员–评论家（Paired Posterior-Return Actor–Critic）。代码：`agent/paired_dispatch.py` |
| 核心思想 | ① 由已到达历史和总体先验构造未来订单流的**贝叶斯后验**；② 用两组各 8 个准蒙特卡洛（Sobol）假设未来，在**共同随机数**下对少数候选首动作做**配对闭环模拟**，得到相对锚点动作的整单数差；③ 注意力网络学习"信多少"（状态相关的置信度与组间分歧折扣）和一个有界的残差偏好；④ 用 PPO、配对策略梯度、经验图见证模仿和离线语料联合训练 |
| 正式实验 | 10 个学习方法 × 种子 11/12/13，各在固定算例 `CS24-R1.3-K1.5-r1` 上完成 1,500 个完整 epoch（共 45,000 个）。15 个方法在 118 个独立车间上共产生 4,130 条在线轨迹 |
| 主结果 | 主面板 90 例平均履约率 **71.701%**，15 个方法中排名第一。相对最强外部对照（六单到达情景规划器，71.343%）高 **+0.359 pp**，分层 95% 区间 [+0.027, +0.733]，22 胜 / 51 平 / 17 负，Wilcoxon 原始 p = 0.0989 |
| 消融 | 相对"移除额外后验模拟"高 +0.517 pp [+0.278, +0.787]，39/39/12；相对"仅用组均值"高 +0.166 pp [−0.069, +0.409]，区间跨零 |
| 主要代价 | 中位决策延迟 35.94 ms（P95 337.25 ms），约为六单规划器（7.22 ms）的 5 倍；三个种子训练合计 11.11 作业小时 |
| 必须如实写明的弱点 | 对最强规划器的增益小且半数以上为平局；组间分歧项的独立贡献不确定；在固定训练算例上贪心策略始终为 16/24（66.667%），没有改善；部署模型由校准集选出，三个种子分别取第 300、12、300 个 epoch；最强对照六单规划器本身就是主方法的锚点和训练参考策略（§4.4）；主方法使用了学习对照没有的辅助训练数据（§5.2） |

---

## 1. 仓库结构与"论文版本"定位

仓库保留了多代研究。正式论文只对应下表第一行，其余是历史阶段（§9），可作为动机、附录或负结果。

| 代际 | 方法 / 代码入口 | 结果位置 | 论文用途 |
|---|---|---|---|
| **正式论文（当前）** | `paired_ppo`：`agent/paired_dispatch.py`；入口 `scripts/run_paper.py`；流程 `scripts/paper_study/{design,training,evaluation,reporting}.py` | `docs/paired-paper/formal/`、`docs/claim-verdicts.md` | 正文全部实验 |
| 选型预实验 S7 | 同上，`scripts/train_paired_dispatch.py` | `docs/paired-search-comparison/` | 方法选择过程（须标注为选型证据） |
| 选型预实验 S6 | `capacity_ppo`：`agent/price_actor.py` | `docs/price-comparison/` | 未晋升的候选 |
| DRL 多轮预实验 S5 | r01–r16：`configs/drl_rounds/r*.json` | `docs/drl-epoch-pilot/` | 设计演进、负结果 |
| 策略重构 S4 | 合法事件规划器：`agent/dispatch_redesign.py` | `docs/redesign-pilot/` | 引出"规划器为强基线" |
| CS24 收敛研究 S3 | v1 方法族 | `result/instance*/`、`docs/instance-study/` | 单算例优化能力 |
| v1 正式实验 S1 | `full`（HGNN + 竞争图 + 情景偏好 + 示范）：`agent/model.py`、`agent/graph*.py` | `result/formal/`、`docs/RESULTS_ANALYSIS.md` | 附录；`full` 在正式实验中作为对照 |

规模：约 9,980 个文件（334 MB，绝大部分是结果 JSON/CSV）。共约 250 个 Python 文件和 10 个 C++ 内核；`agent/`、`environment/`、`configs/`、`result/`、`scripts/` 下的源码约 2.9 万行，另有 `tests/` 中 37 个测试文件。

### 1.1 主方法调用链

```
scripts/run_paper.py  (plan / smoke / prepare / train-main / train-ablations / train-controls /
                       evaluate / reference / timing / report / verify / all)
 └─ scripts/paper_study/design.py      研究身份冻结、118 例面板生成与训练/测试隔离
 └─ scripts/paper_study/training.py    train_candidate(): 预拟合 750 步 + 125 批在线训练 + 校准选模
     ├─ agent/paired_dispatch.py       PairedDispatchActor, evidence_frame, posterior_worlds
     │   ├─ agent/price_actor.py       price_frame(): 28 维公开特征 + 8 个价格剖面 + 六单规划器分
     │   │   ├─ agent/recourse_features.py   encode_public(): 公开候选特征
     │   │   ├─ agent/resource_prices.py     paired_menu(): 价格剖面下的前瞻分
     │   │   └─ agent/causal_six.py          strong_return(): 六单到达情景规划器（锚点）
     │   ├─ agent/_causal_six_population.py  belief(): 未来订单流的贝叶斯后验
     │   ├─ agent/_causal_six_native.py      closed_margins(): 配对闭环模拟（C++）
     │   │   └─ agent/causal_six_kernel.cpp + closed_return_kernel.cpp + belief_beam_kernel.cpp
     │   └─ agent/experience_graph.py        ExperienceGraphActor 基础网络, pack()
     ├─ scripts/experience_graph_learning.py rollout(), ppo_loss(), TrajectoryGraph（经验图与见证）
     └─ scripts/resource_price_learning.py   improve_price(): 复合损失, paired_loss(), PriceReturns 语料
 └─ scripts/paper_study/evaluation.py  冻结模型、118 例在线评估、CP-SAT 参照、同状态计时
 └─ scripts/paper_study/reporting.py   精确分数排名、分层自助区间、胜平负、Wilcoxon、绘图、复验
```

---

## 2. 问题定义与环境（论文"问题描述"一节）

### 2.1 符号与算例生成

代码：`data/generator.py`、`environment/problem.py`、`scripts/paper_study/design.py:case_instance`。

| 符号 | 含义 | 代码 |
|---|---|---|
| $r\in\mathcal R$ | 产品类型。主面板 $\lvert\mathcal R\rvert=3$，新布局 6 | `product_count` |
| $j=1,\dots,J$ | 阶段。主面板 $J=3$，新布局 5 或 7 | `stage_count` |
| $\mathcal M_j$ | 阶段 $j$ 的并行机。主面板每阶段 2 台，新布局 3 台 | `machines_per_stage` |
| $p_{rjm}$ | 产品 $r$ 第 $j$ 道工序在机器 $m\in\mathcal M_j$ 上的工时。$p_{rjm}\sim U\{4,\dots,30\}$；每台机器以 0.8 的概率具备资格（至少保留一台），无资格记 0 | `build_instance`，`proc_time_range=(4,30)`，`eligibility_prob=0.8` |
| $s=1,\dots,S$ | 订单。每单是单件工件，产品 $r_s$ 均匀抽取，按 $j=1,\dots,J$ 顺序加工 | `order_product` |
| $a_s$ | 到达时刻，Poisson 过程 | `sample_arrivals` |
| $d_s$ | 交期 | `due_dates` |
| $P^{\min}_{r,j}$ | 剩余路线下界 $\sum_{j'\ge j}\min_{m}p_{rj'm}$；$P^{\min}_r=P^{\min}_{r,1}$ | `Problem.residual` |

**交期。** $d_s=a_s+\kappa\,u_s\,P^{\min}_{r_s}$，其中 $u_s\sim U(0.9,1.1)$，交期系数 $\kappa\in\{1.5,2.0\}$。逐单抖动是为了让 EDD 与 FIFO 可区分（`generator.py:214-220` 的注释）。

**负荷与到达率（流体松弛）。** 到达率由目标负荷 $\rho$ 反推。设产品比例 $\pi_r=1/\lvert\mathcal R\rvert$，求分数路由线性规划

$$
L^*=\min_{x\ge 0,\,L}\ L\quad\text{s.t.}\quad \sum_{m\in\mathcal M_j}x_{rjm}=\pi_r\ \ \forall r,j;\qquad \sum_{r,j}p_{rjm}\,x_{rjm}\le L\ \ \forall m,
$$

则 $\lambda=\rho/L^*$，平均到达间隔为 $L^*/\rho$（`capacity_unit_load`，`generator.py:110-138`）。$\rho>1$ 表示渐近意义下产能不足，必然有订单无法按期完成。主面板 $\rho\in\{1.0,1.3,1.6\}$，即临界到过载区间，这是方法要解决的"争用"场景。

这一流体松弛贯穿全仓。方法中的时间单位"节拍" $\tau$ 取瓶颈阶段每单的流体负荷，机器影子价格取自其对偶（`agent/event_frontier.py:_anchor_prices`、`_fluid_prices`）。仓库名中的 "Fluid" 即来源于此（第一篇论文 FSHGRL 的流体松弛，见 §9）。

### 2.2 离散事件环境的规则

代码：`environment/env.py`（`SchedulingEnv`）、`environment/public.py`（公开状态）。

1. **决策时刻**：当存在空闲机器 $m$ 与等待订单 $s$，且 $m$ 可加工 $s$ 的下一道工序时，环境停下来请求决策（`_advance_to_decision`、`_has_feasible`）。否则推进到下一事件（到达或完工）。
2. **派工动作**：$(s,m)$，要求 $s$ 处于等待状态、$m$ 空闲且有资格。候选按"工序类型 → 可救优先（临界比 $<1.5$）→ 松弛"排序（`exposure: hopeful_first`，`exposure_threshold: 1.5`），排序只影响枚举顺序和平局。
3. **等机动作 Wait**（`dominating_wait`，`env.py:22-54`）：仅当某张可派订单存在一台**忙碌**的有资格机器 $m'$，使得 $F_{m'}+p_{r_sj_sm'}<t+\min_{m\ \text{idle}}p_{r_sj_sm}$（即等它比用任何空闲机都更早完工）时才可选。执行后推进到下一事件，被闲置的机器时间记为 `held_time`。
4. **无望订单丢弃**：若 $t+P^{\min}_{r_s,j_s}>d_s$，订单立即判失败并移出系统，不再占用产能（`_discard_hopeless`）。
5. **迟完工**：完工晚于交期，记为失败（`_release_machines`）。
6. **奖励**：每步 $r_t=\Delta N^{\text{on-time}}_t/S$，无折扣，回合总回报即 $\eta$。
7. **公开信息隔离**：`PublicSchedulingState.capture` 只复制已到达订单（产品、到达、交期、阶段、状态）、机器空闲时刻和公开工艺目录；未到达订单不进入状态，订单编号被重映射（`public.py:58-69`）。`fork()` 可在公开状态后追加假设未来，供模拟使用。

### 2.3 MDP 表述（可直接写入论文）

- 状态 $s_t$：公开快照（工艺目录 $p$、已到达订单集合及其产品、交期、当前阶段与状态、各机器空闲时刻、当前时刻 $t$）。
- 动作 $\mathcal A(s_t)=\{(s,m)\}\cup\{\textsf{Wait}\ \text{若可行}\}$，大小随状态变化。
- 转移：给定真实到达流时确定；对策略而言，未来到达未知，因而随机。
- 奖励：按期完工数增量 / $S$；$\gamma=1$。

---

## 3. 主方法：配对后验回报演员–评论家（`paired_ppo`）

### 3.1 决策流程

```mermaid
flowchart LR
  S["公开快照 s_t"] --> F["候选特征 x_a ∈ R^37<br/>28 维公开特征 + 价格剖面 + 六单规划器分"]
  S --> A0["锚点 a⁰ = 六单规划器的选择"]
  S --> B["贝叶斯后验<br/>到达率 · 订单流长度 · 产品构成 · 交期尺度"]
  B --> W["16 个 Sobol 假设未来<br/>分两组 G1、G2，各 8 个"]
  A0 --> Q["查询集 Q_t：a⁰ + 至多 4 个挑战者"]
  F --> Q
  Q --> C["共同随机数配对闭环模拟<br/>首动作后由因果束搜索延续至全部订单结算"]
  W --> C
  C --> M["μ̂：两组均值的平均<br/>ℓ̂：两组均值的较小者"]
  M --> N["注意力演员–评论家<br/>学习置信度、分歧折扣与有界残差"]
  F --> N
  N --> D["argmax 部署 / 采样训练"]
```

### 3.2 候选特征（每个合法动作一行，共 37 列）

代码：`agent/price_actor.py:14-25`、`agent/paired_dispatch.py:62-99`、`agent/recourse_features.py:11-22`。

| 列 | 含义 |
|---|---|
| 0–27 | 公开局部特征：`is_wait, stage_progress, remaining_fast_time, processing_time, extra_processing_time, order_age, due_window, projected_slack, completion_regret, idle_choice_share, machine_load_price, priced_processing_time, rival_newly_late, rival_delayed, rival_mean_delay, rival_viability_loss, projected_viable_share, projected_mean_slack, earliest_release, busy_share, log_active_orders, arrival_pressure, stage_queue_work, eligible_machine_share, protected_progress, occupied_capacity, ready_order_share, wait_until_event` |
| 28–32 | 5 个机器价格剖面（catalog、low、high、smooth、uniform）下的前瞻得分，相对当前最优动作（`agent/resource_prices.py:paired_menu`） |
| 33 | 六单到达情景规划器得分 $\sigma(a)$，相对最大值，胜者另加 0.045（`price_actor.py:19-21`） |
| 34 | 后验配对均值 $\hat\mu(a)$（§3.4）。未查询动作为 0 |
| 35 | 保守值 $\hat\ell(a)$；`mean_return` 消融中等于 $\hat\mu(a)$ |
| 36 | 锚点指示 $\mathbb 1[a=a^0]$，$a^0=\arg\max\sigma$ |

`no_posterior` 消融使用 `base_frame`，第 34、35 列恒为 0（`paired_dispatch.py:62-75`）。

### 3.3 未来订单流的贝叶斯后验

代码：`agent/_causal_six_population.py:belief`、`agent/paired_dispatch.py:posterior_worlds`。先验参数冻结在 `configs/drl_rounds/assets/causal_six_population.npz`，由 720 个独立生成的训练车间（18 个工况 × 40 个，种子 72380419）拟合，与测试面板隔离。

记已到达订单数 $n$，节拍 $\tau$，观测跨度 $A=(a_{\max}-a_{\min})/\tau$，静默期 $Z=(t-a_{\max})/\tau$。

| 隐变量 | 先验 | 后验（代码行为） |
|---|---|---|
| 到达强度 $\lambda$ | 48 点网格 $\{\lambda_k\}$ 及总体权重 $w_k$ | $\Pr(\lambda_k\mid\mathcal H_t)\propto w_k\,\lambda_k^{\,n-1}e^{-\lambda_kA}\,e^{-\lambda_kZ}$ |
| 订单流是否结束 / 剩余长度 | 有限车间规模分布 $q(N)$（均值 56.7 单） | 由剩余长度先验和"静默期内无到达"的生存概率得到 $p_{\text{end}}$，再条件化剩余长度分布 |
| 产品构成 $\pi$ | 总体频率 $\bar\pi$，Dirichlet 浓度 $c=3268.6$ | $\hat\pi_r\propto n_r+c\,\bar\pi_r$ |
| 交期宽裕尺度 $\mu$ | 500 点网格上的总体密度 $g(\mu)$，半宽 $h=0.1006$ | 设 $(d_s-a_s)/P^{\min}_{r_s}=\mu(1-h+2hU_s)$。在 $[\max_s\text{ratio}_s/(1+h),\ \min_s\text{ratio}_s/(1-h)]$ 上取 32 点，$\Pr(\mu\mid\mathcal H_t)\propto g(\mu)\,\mu^{-n}$ |

**假设未来的抽取。** 使用两个独立扰乱的 Sobol 序列，各 $2^3=8$ 点，维度 $3+3\times12$（`integration_nodes`）。前三维分别抽取 $\lambda$、订单流长度和 $\mu$，其余每 3 维抽一张未来订单的间隔、产品和交期抖动。每个世界最多 12 张未来订单（`forecast_offers=12`），截止于视界

$$
H=\min\bigl(9\bar g,\ \max(3\bar g,\ 2.8\,T_{\text{ref}})\bigr),\qquad \bar g=\frac{t-a_{\min}+6\tau}{n+5},
$$

其中 $T_{\text{ref}}$ 为平均最短路线（`max_arrival_gaps=9`，`lookahead_service_times=2.8`）。共 $K=16$ 个世界，记为两组 $\mathcal K_1,\mathcal K_2$。

### 3.4 配对后验终局回报（方法的核心）

代码：`agent/_causal_six_native.py:closed_margins`、`agent/causal_six_kernel.cpp:coupled_differences`、`agent/closed_return_kernel.cpp`。

对查询集 $Q_t$ 中每个首动作 $a$ 和每个世界 $\omega_k$：执行 $a$，之后由**因果延续策略** $\pi_c$ 一直排到所有订单结算，记按期整单数为 $G(a,\omega_k)$。配对差为

$$
\Delta_k(a)=G(a,\omega_k)-G(a^0,\omega_k)\in\mathbb Z .
$$

所有首动作在同一个 $\omega_k$ 上比较，即共同随机数。由于各分支面对相同的未来到达，结果正相关，配对差的方差通常远小于两次独立估计之差。

**因果延续策略 $\pi_c$。** 在模拟的每个决策点：若无争用（只有一个候选、无可行等待），直接执行；若有争用，只对模拟世界中**已经揭示**的订单运行宽 4、深 3 的束搜索，以影子价格加权的工时为代价（`choose_visible`，`closed_return_kernel.cpp:137-179`）。未揭示订单只通过事件时钟进入模拟（`advance_clock` 的注释，第 68-76 行）。因此延续策略本身不偷看未来，$\Delta$ 衡量的是"在一个可实现的因果策略下，不同首动作造成的差异"。

**精确合并。** 两个分支到达相同的公开状态键（时刻、已揭示数、机器剩余时间、各订单状态）后，未来轨迹完全相同，回报差从此固定。内核用带偏移的并查集记录 $R[a]-R[b]=d$，一旦所有分支与锚点合并或全部到达终局即停止（`Offsets`、`differences`，`causal_six_kernel.cpp:16-103`）。差值是精确整数，不是近似。

**两个统计量。**

$$
\bar\Delta_g(a)=\frac18\sum_{k\in\mathcal K_g}\Delta_k(a),\qquad
\hat\mu(a)=\tfrac12\bigl(\bar\Delta_1(a)+\bar\Delta_2(a)\bigr),\qquad
\hat\ell(a)=\min\bigl(\bar\Delta_1(a),\bar\Delta_2(a)\bigr)=\hat\mu(a)-\tfrac12\bigl|\bar\Delta_1(a)-\bar\Delta_2(a)\bigr| .
$$

组间分歧 $\lvert\bar\Delta_1-\bar\Delta_2\rvert$ 是蒙特卡洛不确定性的廉价代理：两组扰乱独立，估计越不稳定，分歧越大。

### 3.5 查询集

代码：`paired_dispatch.py:76-92`。$Q_t$ 以锚点 $a^0$ 开头，再从 4 个排序中轮流取不重复的动作，直到 $\lvert Q_t\rvert=\min(5,\lvert\mathcal A\rvert)$（`queried_actions=5`）：

1. 只看已到达订单的束搜索（宽 16、深 5）的可行完成数；
2. 同一束搜索的先验值；
3. 8 个价格剖面得分的均值；
4. 六单规划器得分 $\sigma$。

未进入查询集的动作 $\hat\mu=\hat\ell=0$，即"没有证据就不加分"。只有一个合法动作时不做任何计算。

### 3.6 策略网络与打分

代码：`agent/experience_graph.py:36-73`（基础结构）、`agent/paired_dispatch.py:102-129`（打分）。宽度 $d=64$，可训练参数 **52,905** 个（本次分析实测）。

- 编码：$h_a=\mathrm{Lin}_{d\to d}\circ\mathrm{GELU}\circ\mathrm{LN}\circ\mathrm{Lin}_{37\to d}(\mathrm{clip}(x_a,-10,10))$；
- 集合注意力：4 头自注意力 $\tilde h_a=\mathrm{MHA}(h,h,h)_a$，按合法掩码屏蔽；
- 上下文：$c=[\mathrm{mean}_a h_a;\ \max_a h_a]\in\mathbb R^{2d}$；
- 动作表示：$z_a=\mathrm{MLP}([h_a;\tilde h_a;h_a-\mathrm{mean}\,h])$；
- 分布式残差：$\psi(a)=w^\top z_a+\sum_{i}\mathrm{softmax}(Uz_a)_i\,v_i$，原子 $v=\{-2,-1,0,1,2\}$；
- 置信与折扣：$(\kappa(s),\beta(s))=\mathrm{sigmoid}(\mathrm{MLP}(c))\in(0,1)^2$；
- 评论家：$V(s)=\mathrm{MLP}(c)$。

**打分公式**（常数均来自 `configs/paired_search_comparison.json` 的 `actor` 段）：

$$
\boxed{\;
\ell_\theta(a)=
\underbrace{3.8\,\bigl(0.8+0.4\kappa(s)\bigr)\Bigl[\hat\mu(a)-\bigl(0.15+0.55\beta(s)\bigr)\bigl(\hat\mu(a)-\hat\ell(a)\bigr)\Bigr]}_{\text{后验配对增益}}
+\underbrace{2.5\bigl(0.07+0.48[\hat\mu(a)]_0^1\bigr)\tanh\bigl(\psi(a)-\psi(a^0)\bigr)}_{\text{有界学习残差}}
+0.095\,\mathbb 1[a=a^0]+0.16\,[\sigma(a)]_{-2}^{0}\;}
$$

解读：

- 第一项中，$\hat\mu-(0.15+0.55\beta)(\hat\mu-\hat\ell)=\hat\mu-\tfrac{0.15+0.55\beta}{2}\lvert\bar\Delta_1-\bar\Delta_2\rvert$。网络学的是**状态相关的风险厌恶系数**，对组间分歧的惩罚在 $[0.075,0.35]$ 之间；$\kappa$ 调节对整体证据的信任，倍率在 $[3.04,4.56]$ 之间。
- 残差项经 $\tanh$ 有界，并按后验证据缩放：后验认为动作更有利时（$\hat\mu>0$），网络有更大空间调整；否则残差权重只有 $2.5\times0.07=0.175$。
- 末两项是对锚点和六单规划器的小幅先验。
- 输出头零初始化（`experience_graph.py:49-52`、`paired_dispatch.py:108-109`），未训练时 $\kappa=\beta=0.5$，残差项为 0，策略等价于"六单规划器锚点 + 后验配对增益"。本次在 CS24 的真实状态上实测验证了这一点：未训练网络对 $\hat\mu=-1.812$、$\hat\ell=-1.875$、$\sigma=-1.719$ 的动作输出 −7.263，与公式手算一致。
- 部署时取 $\arg\max_a\ell_\theta(a)$（`act_public`）。

**写作建议**：把方法定位为"以规划证据为结构先验、由强化学习校准置信度和残差的策略"，而不是从零学习的端到端策略。这既符合代码，也与 §7.6 的训练诊断一致。

### 3.7 训练算法

代码：`scripts/paper_study/training.py:train_candidate / run_batch`、`scripts/resource_price_learning.py:improve_price / paired_loss`、`scripts/experience_graph_learning.py:rollout / ppo_loss / TrajectoryGraph`。

**阶段 0：语料预拟合（750 步）。** 语料 `PriceReturns` 来自 108 个生成训练车间（域 62978011），每个车间跑 9 条完整排程（8 个价格策略 + 1 个六单规划器），共 5,444 个决策节点、18,034 个带实测终局回报的动作（`configs/drl_rounds/assets/price_returns.json`）。每步抽 96 个节点（严格分歧、分支、带见证三类各 1/3），损失为

$$
\mathcal L_{\text{pop}}=\underbrace{\mathbb E\Bigl[\log\!\!\sum_{a\in\text{measured}}\!e^{\ell_\theta(a)}-\log\!\!\sum_{a\in\text{best}}\!e^{\ell_\theta(a)}\Bigr]}_{\text{最优集合似然}}
+0.35\,\mathrm{CE}\bigl(\text{atoms},\ \mathrm{clip}(q_a-q_{\text{ref}},-2,2)\bigr)
+0.85\,\mathrm{CE}(\ell_\theta,\ a^{\text{witness}})
$$

（`experience_graph_learning.py:33-55`）。优化器 AdamW，学习率 $6.5\times10^{-4}$，权重衰减 0.005。

注意：语料帧在载入时统一经过 `base_frame`（`training.py:122`），第 34、35 列为 0。因此预拟合不接触后验配对证据：增益项恒为 0，$\kappa$、$\beta$ 两个头没有梯度，评论家也不参与 $\mathcal L_{\text{pop}}$；被训练的只有编码器、集合注意力、动作表示以及偏好 / 分布式残差头。网络如何使用后验证据，完全在阶段 1 学习。阶段 1 中 $\mathcal L_{\text{pop}}$ 仍作为正则项参与每次更新。

**阶段 1：在线训练（125 批 × 12 个完整 epoch = 1,500 epoch）。** 每批在固定训练算例 CS24 上：

| 回合 | 次数 | 作用 |
|---|---|---|
| `on_policy_ppo` | 8 | 按行为策略 $\pi_b=(1-\epsilon)\,\mathrm{softmax}(\ell/T)+\epsilon\,\mathrm{Unif}$ 采样；$T:0.85\to0.50$，$\epsilon:0.065\to0.015$，随批次线性衰减 |
| `branch_explore` | 1 | 沿当前见证轨迹走到随机前缀，换一个非见证动作，之后按经验图上的最优策略或贪心继续 |
| `witness_replay` | 1 | 重放经验图上已发现的最好轨迹，并核对它能复现 |
| `greedy_before` / `greedy_after` | 各 1 | 更新前后的贪心排程，仅作记录 |

另外每批生成 1 个辅助车间（`population_shop`，域 `28413017 + 101·seed`，第 index 个）：先跑一次参考策略（即六单规划器锚点，`Reference` 只读第 36 列），再用当前策略采样 2 次。

**经验图与见证。** `TrajectoryGraph` 按公开动态状态合并训练算例上访问过的状态，记录实际发生的 (动作 → 后继, 新增履约数) 边。`solve()` 在这张已实现的图上做动态规划，得到已发现的最好排程（"见证"）及其策略（`experience_graph_learning.py:67-115`）。这是一种自模仿 / 经验拼接机制，不需要额外的模拟器调用。

**每批 8 次更新**，损失为

$$
\mathcal L=0.30\,\mathcal L^{\text{fixed}}_{\text{PPO}}+0.40\,\mathcal L^{\text{gen}}_{\text{PPO}}+0.45\,\mathcal L_{\text{paired}}+\mathcal L_{\text{pop}}+0.40\,\mathcal L_{\text{guide}} .
$$

- $\mathcal L_{\text{PPO}}$：每次抽 96 个样本，截断比率 $[0.82,1.18]$，优势为蒙特卡洛剩余回报减评论家值后标准化。剩余回报按 $1/\sqrt S$ 缩放，以便 24 与 96 单车间可比。另加 $0.22\cdot$SmoothL1 评论家损失，减 $0.009\cdot$熵（`ppo_loss`）。
- $\mathcal L_{\text{paired}}$：辅助车间上，以策略与参考策略的终局整单数差 $(G_\pi-G_{\text{ref}})/\sqrt S$ 作为整条轨迹的优势，每条轨迹抽 48 个决策，比率截断同上（`paired_loss`）。同一车间、确定性参考，使该优势与采样动作无关。
- $\mathcal L_{\text{guide}}$：在经验图上抽 40 个见证状态，对见证动作做交叉熵。
- 梯度范数裁剪 1.0；AdamW，学习率 $2.2\times10^{-4}$，权重衰减 0.005。
- 全程 `torch.use_deterministic_algorithms(True)`、单线程，可逐位复现。

**选模（校准）。** 在第 12、300、600、900、1200、1500 个 epoch，用贪心策略排 18 个校准车间（`calibration_domain=93487103`，第 $i$ 个车间正好对应主面板的第 $i$ 个工况，`build_tree_corpus.py:population_shop`），按"校准均值，再按 CS24 贪心完成数"字典序保留最好的模型（`training.py:153-164`）。**测试面板不参与任何选择。**

**伪代码（可直接改写为论文 Algorithm 1）：**

```
输入：固定训练算例 I₀；语料 D；生成器 P_gen；校准集 C（18 例）
θ ← 零初始化输出头的网络
for k = 1..750: θ ← AdamW(θ, ∇L_pop(D))                   # 阶段 0
Graph ← ∅；保留模型 θ* ← θ
for b = 0..124:                                           # 阶段 1，每批 12 个完整 epoch
    T, ε ← 退火(b)
    B_fix ← 8 条 I₀ 上的采样轨迹（π_b）；更新 Graph
    (G*, W) ← Graph.solve()；跑 1 条分支探索、1 条见证重放、1 条更新前贪心
    I_b ~ P_gen；G_ref ← 参考策略在 I_b 上的结果；B_gen ← 2 条 I_b 上的采样轨迹
    for u = 1..8: θ ← AdamW(θ, ∇[0.30 L_PPO(B_fix) + 0.40 L_PPO(B_gen)
                              + 0.45 L_paired(B_gen, G_ref) + L_pop(D) + 0.40 L_guide(W)])
    跑 1 条更新后贪心
    if b = 0 或 (b+1) mod 25 = 0: 若 C 上贪心履约率更高，则 θ* ← θ
输出 θ*
```

### 3.8 超参数总表

| 组 | 参数 | 值 | 位置 |
|---|---|---|---|
| 网络 | 宽度 / 注意力头 / 分布原子 | 64 / 4 / 5（−2..2） | `paired_search_comparison.json`，`experience_graph.py` |
| 后验 | 世界数 / 分组 / 每世界最多未来订单 | 16 / 2×8 Sobol / 12 | `integration_seed=867913`，`forecast_offers=12` |
| 后验 | 视界参数 | `max_arrival_gaps=9`，`lookahead_service_times=2.8` | 同上 |
| 查询 | 查询动作数 / 已知束搜索 | 5 / 宽 16、深 5 | `queried_actions`，`known_width`，`known_depth` |
| 延续策略 | 因果束搜索 | 宽 4、深 3 | `_causal_six_native.py:130` |
| 打分 | 增益 / 残差 / 锚点 / 先验 | 3.8 / 2.5 / 0.095 / 0.16 | `gain_scale`，`neural_scale`，`anchor_bonus`，`prior_weight` |
| 预拟合 | 步数 / 学习率 / 批量 | 750 / 6.5e-4 / 96 | `prefit_steps`，`prefit_learning_rate` |
| 在线 | 批数 / 每批 epoch / 每批更新 / 学习率 | 125 / 12 / 8 / 2.2e-4 | `epochs`，`episodes_per_batch`，`update_steps`，`learning_rate` |
| PPO | 截断 / 评论家 / 熵 / 每次样本 | ±0.18 / 0.22 / 0.009 / 96 | `experience_graph_learning.py:166-181` |
| 探索 | 温度 / ε | 0.85→0.50 / 0.065→0.015 | `training.py:39` |
| 损失权重 | fixed PPO / gen PPO / paired / pop / guide | 0.30 / 0.40 / 0.45 / 1.0 / 0.40 | `resource_price_learning.py:75-76` |
| 选模 | 校准车间 / 检查点 | 18 / epoch 12, 300, …, 1500 | `calibration_shops`，`training.py:153` |
| 种子 | 正式训练 / 选型 | 11, 12, 13 / 1, 2, 3 | `paired_paper.json`，`paired_search_comparison.json` |

这些常数在 S5–S7 预实验（r17 actor）中确定，正式实验前冻结。论文应说明它们来自选型阶段、未在测试面板上调节。

### 3.9 两个消融

| 方法键 | 改动 | 保持不变 |
|---|---|---|
| `mean_return_ppo` | 第 35 列也写入 $\hat\mu$，所以增益项不再含组间分歧，$\beta$ 失去作用 | 相同的 16 个世界、相同查询集与计算量、相同训练 |
| `no_posterior_ppo` | 不做后验模拟，第 34、35 列为 0；增益项消失，残差权重固定为 0.175 | 价格剖面、六单规划器得分与锚点、网络与训练流程 |

注意：`no_posterior_ppo` 同时减少了计算（中位延迟 19.04 ms 对 35.94 ms），所以与它的差异混合了"信息"与"算力"两个因素，论文应说明。

---

## 4. 对照方法

名单在 `configs/paired_search_comparison.json` 中固定为 15 个方法（含主方法）。`policy` 字段决定实现，分派见 `scripts/paper_study/training.py:load_model`：`rule` → `agent/rules.py:RulePolicy`；`fixed` → `agent/model.py:Policy`；`planner` → `agent/dispatch_redesign.py:LegalRolloutPolicy`；`native_six` → `agent/tree_baseline.py:RecourseReference(view="six_only")`；主方法与两个消融 → `PairedDispatchActor`。

### 4.1 汇总

| 方法键 | 中文名 | 类别 | 描述 | 关键设置 | 代码 |
|---|---|---|---|---|---|
| `SPT` | 最短加工时间 | 规则 | 取归一化加工时间最短的派工，次级键为到达、订单号、机器 | 无参数 | `agent/rules.py` |
| `SPT-mixed` | 混合最短加工时间 | 规则 | 同 SPT，平局时取环境暴露顺序的第一个（可救优先、再按松弛） | 无参数 | `rules.py`、`agent/graph.py:rule_index` |
| `EDD` | 最早交期 | 规则 | 交期最早优先 | 无参数 | `rules.py` |
| `dqn` | DQN | 学习 | 逐候选 Q 值，经验回放 + 目标网络，Huber 损失 | 宽 128；lr 3e-4；缓冲 5 万；批 128；2,048 步后开始；每 4 步更新；每 1,000 次同步目标；ε 1→0.05（5 万步） | `agent/learning.py:q_update`、`agent/training.py` |
| `ddqn` | Double DQN | 学习 | 同上，目标值由在线网络选动作 | 同 DQN | `learning.py:q_bootstrap` |
| `a2c` | A2C | 学习 | 每 256 步一次演员–评论家更新，GAE | 宽 128；lr 3e-4；$\lambda$=0.95；$\gamma$=1；值 0.5；熵 0.01 | `learning.py:on_policy` |
| `ppo` | PPO | 学习 | 截断 PPO，带事务式 KL 回滚 | 宽 128；lr 1e-4；8 环境 × 1,024 步；3 轮；minibatch 128；clip 0.2；目标 KL 0.03 | `agent/ppo.py` |
| `hgnn` | HGNN 策略 | 学习 | 3 层异构图注意力（订单–工序归属、工序先后、工序–机器资格），两类边合并后用单头注意力，PPO 训练 | $d$=64；$L$=3；lr 1e-4 | `agent/graph_layers.py:GraphLayer(generic=True)`、`agent/model.py` |
| `dual_attention` | 双注意力策略 | 学习 | 交付关系与竞争关系各用一套注意力，再融合；另加同一工序可选机器间的机器–机器竞争边 | 同 hgnn | `GraphLayer(generic=False)` |
| `full` | 原完整 HGNN（v1 方法） | 学习 | hgnn + 门控争用者注意力修正（门控偏置初始 −2，零初始化读出）+ SPT 示范预训练 + 情景偏好学习 | 示范 2,000 步 × 10 轮、lr 1e-3；情景 2–8 个未来、偏好权重 0.1、KL 0.01、情景预算 20% | `model.py`、`agent/preference.py`、`agent/future.py`、`agent/training.py` |
| `legal_rollout` | 合法事件前瞻规划器 | 规划 | 对每个合法首动作，只用已到达订单、假设无新到达，分别用 3 个贪心专家（紧迫、工作量、产能）推演至已知订单全部处理完 | 动作分 = 0.75 × 最佳专家 + 0.25 × 中位专家；机器价格取自流体 LP 对偶 | `agent/dispatch_redesign.py:LegalRolloutPolicy` |
| `six_arrival` | 六单到达情景规划器 | 规划 | 先用后验对全部动作打先验分并选锚点；再对至多 3 个动作在 8 个"每世界至多 6 张未来订单"的后验世界上做配对闭环模拟；两组均值都 ≥ 0.25 单才替换锚点 | 已知束搜索宽 12、深 4；32 + 8 + 8 个世界；延续束宽 4、深 3 | `agent/causal_six.py:strong_return` |

### 4.2 学习对照的共同协议

- 训练入口：`scripts/paper_study/training.py:control_outputs` → `scripts/pipeline.py:worker` → `agent/training.py`。在同一个 CS24 上用 8 个并行环境副本训练，满 1,500 个完整 epoch 即停止，**取最终检查点**，不做校准选择（`retained_epoch=1500`）。
- 网络（`agent/model.py:Policy`）：只输入已到达订单。节点为订单、工序、机器，另有工序–机器边、候选、全局特征和 12 维"已知承诺边界"特征（`agent/observation.py`）。对每个合法 (工序, 机器, 订单) 三元组打分，Wait 作为额外候选；softmax 只在合法集合上归一化。dqn / ddqn / a2c / ppo 是"逐候选 MLP + 池化"，没有消息传递（`CLASSIC`）。
- 优化器为 Adam，无权重衰减，沿用 v1 的配置（`configs/experiment.yaml` 的 `training` 与 `classic` 段）。

### 4.3 规划器细节

- `legal_rollout`：价值函数 = 完成数 + $0.12\sum$ 提前量奖励 − pressure × (0.8 × 价格加权占用 + 0.2 × 清空时间)，pressure $=0.8\hat\rho/(1+\hat\rho)$，$\hat\rho=(n+3)\tau/(t-a_{\min}+4\tau)$。没有视界参数，每次决策做 $\lvert\mathcal A\rvert\times3$ 次推演，中位延迟 0.22 ms。
- `six_arrival`：与主方法共用后验模型、闭环配对内核和因果延续策略。区别在于：每个世界最多 6 张未来订单（视界 $\min(4.5\bar g,\max(1.8\bar g,1.4T_{\text{ref}}))$），只有 8 个世界、至多 3 个查询动作，并用固定阈值规则决定是否替换锚点，不做学习。

### 4.4 与主方法的关系（论文必须披露）

`six_arrival` 的输出嵌在主方法和两个消融里：它的得分是输入第 33 列，它的选择是锚点（第 36 列）和配对差的基准，它也是训练中配对策略梯度的参考策略（`train_paired_dispatch.py:Reference` 只读第 36 列）。因此主方法应表述为"在六单规划器之上，用更宽的后验模拟和学到的置信校准做改进"。两者在主面板有 51/90 例平局，与这一结构一致。主方法相对它的改动有三处：未来订单上限从 6 增至 12、世界数从 8 增至 16、查询动作从 3 增至 5，再加上学习的打分函数。若审稿人追问"增益是否只来自更多模拟"，现有消融无法完全分离这一点，可考虑补一个"六单规划器 + 主方法的模拟规模、固定阈值规则"的对照。

### 4.5 公平性措施

1. 所有方法在同一个 `SchedulingEnv` 与同一组动作合法性规则下执行，非法动作直接报错（`environment/env.py:step`）。
2. 118 个算例 CSV 有 SHA-256 校验；评估前封存全部模型的完成凭证哈希（`evaluation.py:freeze_models`）。
3. 所有学习方法使用种子 11、12、13，与选型种子 1、2、3 不重叠；评估全部为贪心、确定性、单线程。
4. 计时在同一批 180 个公开状态上进行。
5. 不对称之处：学习对照只见过 CS24 且取最终检查点；主方法族使用辅助数据并按校准集选模。规则实际上从不等机（规则只在没有派工候选时选 Wait，而环境只在有派工候选时才提供 Wait）。

---

## 5. 实验设计

代码：`configs/paired_paper.json`、`scripts/paper_study/design.py`；规格：`docs/paired-paper/experiment-spec.md`。

### 5.1 训练与评估数据

| 用途 | 设计 | 数量 |
|---|---|---|
| 固定训练算例 | `CS24-R1.3-K1.5-r1`：3 产品 × 3 阶段 × 每阶段 2 机，24 单，$\rho=1.3$，$\kappa=1.5$。所有学习方法都在它上面完成 1,500 个完整 epoch | 1 |
| 主方法辅助数据 | 预拟合语料（108 车间）、在线辅助车间（每种子 125 个）、校准车间（18 个）、总体先验（720 车间）。仅主方法族使用 | — |
| **主面板** `main` | 3 产品、3 阶段、每阶段 2 机；订单 {24, 48, 96} × $\rho$ {1.0, 1.3, 1.6} × $\kappa$ {1.5, 2.0}，18 个工况各 5 例 | 90 |
| 长订单流 `long` | 同布局，订单 {128, 192} × $\kappa$ {1.5, 2.0}，$\rho=1.3$，每格 3 例 | 12 |
| 新布局 `layout` | 6 产品、5 或 7 阶段、每阶段 3 机，48 单，$\rho=1.3$ × $\kappa$ {1.5, 2.0}，每格 2 例 | 8 |
| 离线参照 `small` | 标准布局，{12, 18} 单 × $\rho$ {1.0, 1.6}，$\kappa=1.5$，每格 2 例；CP-SAT 求全信息最优 | 8 |

每个算例由 `SeedSequence([41783059, group, cell, replicate])` 独立生成并写成 CSV（`data/instances/paired_paper/`，索引含 SHA-256 与订单流指纹）。

**训练 / 测试隔离**（`design.py:excluded_streams`）：生成时对比以下全部订单流指纹，任何重复都会报错——预拟合语料的 108 个车间、`fixed2` 全部算例、18 个校准车间、正式与选型种子各自的 125 个在线辅助车间、两轮选型面板（901、902）的全部订单流。

### 5.2 训练预算与公平性口径

- 每个学习方法 × 每个种子：在 CS24 上恰好 1,500 个**完整结算**的 epoch（`training_epochs.csv` 逐行可查）。
- 比较按"已结算的固定算例回合数"对齐；主方法额外使用的辅助车间、规划计算和决策开销另列在 `training_costs.csv`：主方法每种子约 10.6 万个固定算例决策步，另有约 7 万个辅助决策步；学习对照的辅助步为 0（`full` 为约 2.5 万步示范 / 情景步）。
- 规则和规划器各部署一次（标记种子 0）。

### 5.3 计时

从主面板每例的 SPT 轨迹中，取至多 2 个有多于一个合法动作的公开状态，共 180 个状态（`evaluation.py:common_states`）。每个策略在同一批状态上先预热 1 次、再记录 5 次，并检查动作不变。学习策略 3 个种子 × 180 × 5 = 2,700 个样本，确定性方法 900 个，合计 31,500 个。集群上不同策略可以并发计时，绝对值受负载影响。

### 5.4 离线参照（CP-SAT）

代码：`environment/offline_cpsat.py`、`result/offline.py`。全信息（已知全部到达）模型：二元变量 $z_s$ 表示订单 $s$ 全部工序排上并按期完成；$z_s=0$ 时工序不占产能。约束包括可选区间、同机不重叠、工序先后、到达和交期，目标为 $\max\sum_s z_s$。时间轴用**保序整数映射** $\phi(I+f_k)=IK+\mathrm{rank}(f_k)$，把连续到达时刻无损映射到整数域，CP-SAT 的最优值即连续模型的最优值（`_TimeScale` 的注释说明了旧版取整会造成偏差）。单线程，每例上限 1,800 墙钟秒和 300 确定性时间单位；所得排程左移后回放进离散事件环境核对。正式 8 例全部 `OPTIMAL`。

---

## 6. 统计方法

代码：`scripts/paper_study/reporting.py:rank_panel`。

1. 每条在线轨迹记录精确分数 `completed/orders`（`fractions.Fraction`）。
2. 每个车间内先对训练种子等权平均，再对车间等权平均。各面板分别排名，主面板排名不受其他面板影响。
3. 逐例胜 / 平 / 负按精确差判定。
4. 95% 区间：在每个工况内对车间有放回重抽，共 10,000 次（种子 229703），取均值差的 2.5% 与 97.5% 分位数。区间**以已训练的三个种子为条件**，不反映重新训练的随机性；跨种子标准差单列（`seed_sd`）。
5. Wilcoxon 符号秩检验，双侧，正态近似，报告**未经多重比较校正**的原始 p 值，供附录使用。
6. 预注册判据：对每个外部对照，"均值严格更高且胜例多于负例"。12 个外部对照全部满足时记为通过（`verdict.json`：`externals_met: 12`）。

---

## 7. 正式结果（可直接制表）

数据：`docs/paired-paper/formal/paper_assets/`。单位为百分比或百分点（pp）。

### 7.1 主面板排名（90 例）

| 排名 | 方法 | 类别 | 平均履约率 | 跨种子 SD |
|---:|---|---|---:|---:|
| 1 | **paired_ppo** | 主方法 | **71.701** | 0.125 |
| 2 | mean_return_ppo | 消融 | 71.535 | 0.071 |
| 3 | six_arrival | 规划器 | 71.343 | — |
| 4 | no_posterior_ppo | 消融 | 71.184 | 0.194 |
| 5 | legal_rollout | 规划器 | 69.826 | — |
| 6 | SPT-mixed | 规则 | 61.250 | — |
| 7 | ppo | 学习对照 | 61.026 | 0.968 |
| 8 | SPT | 规则 | 60.926 | — |
| 9 | a2c | 学习对照 | 60.532 | 0.424 |
| 10 | dual_attention | 学习对照 | 59.425 | 0.477 |
| 11 | hgnn | 学习对照 | 58.819 | 0.035 |
| 12 | EDD | 规则 | 58.692 | — |
| 13 | ddqn | 学习对照 | 58.252 | 1.052 |
| 14 | dqn | 学习对照 | 57.847 | 0.972 |
| 15 | full（原完整 HGNN） | 学习对照 | 57.172 | 1.597 |

### 7.2 主面板配对效应（主方法减对照）

| 对照 | 差（pp） | 分层 95% 区间 | 胜 / 平 / 负 | Wilcoxon 原始 p |
|---|---:|---:|---:|---:|
| mean_return_ppo | +0.166 | [−0.069, +0.409] | 21 / 50 / 19 | 0.470 |
| no_posterior_ppo | +0.517 | [+0.278, +0.787] | 39 / 39 / 12 | 2.8e-4 |
| six_arrival | +0.359 | [+0.027, +0.733] | 22 / 51 / 17 | 0.0989 |
| legal_rollout | +1.875 | [+1.339, +2.431] | 56 / 23 / 11 | 4.1e-8 |
| SPT-mixed | +10.451 | [+9.383, +11.566] | 86 / 4 / 0 | <1e-15 |
| SPT | +10.775 | [+9.541, +12.018] | 85 / 5 / 0 | <1e-14 |
| EDD | +13.009 | [+11.458, +14.583] | 86 / 4 / 0 | <1e-15 |
| ppo | +10.675 | [+9.657, +11.759] | 85 / 5 / 0 | <1e-14 |
| a2c | +11.169 | [+10.054, +12.307] | 85 / 5 / 0 | <1e-14 |
| dual_attention | +12.276 | [+11.127, +13.453] | 89 / 1 / 0 | <1e-15 |
| hgnn | +12.882 | [+11.640, +14.140] | 89 / 1 / 0 | <1e-15 |
| ddqn | +13.449 | [+12.245, +14.680] | 90 / 0 / 0 | <1e-15 |
| dqn | +13.854 | [+12.620, +15.104] | 90 / 0 / 0 | <1e-15 |
| full | +14.529 | [+13.272, +15.818] | 90 / 0 / 0 | <1e-15 |

### 7.3 泛化面板

| 面板 | 例数 | paired_ppo | 第二名 | 相对 six_arrival（pp） | 胜/平/负 | 相对 mean_return | 相对 no_posterior |
|---|---:|---:|---|---:|---:|---:|---:|
| 主面板 | 90 | 71.701 | mean_return_ppo 71.535 | +0.359 [+0.027, +0.733] | 22/51/17 | +0.166 [−0.069, +0.409] | +0.517 [+0.278, +0.787] |
| 长订单流 | 12 | 67.918 | six_arrival 67.752 | +0.166 [−0.333, +0.622] | 6/0/6 | +0.210 [−0.123, +0.564] | +0.427 [−0.029, +0.883] |
| 新布局 | 8 | 77.691 | mean_return_ppo 77.344 | +2.431 [+1.736, +3.125] | 6/1/1 | +0.347 [−0.260, +0.955] | +2.083 [+1.128, +3.038] |
| 小规模 | 8 | 73.611 | legal_rollout / six_arrival 72.569 | +1.042 [0.000, +2.083] | 1/7/0 | +2.546 [+2.083, +3.009] | +1.505 [+0.463, +2.546] |

新布局（6 产品、5/7 阶段、每阶段 3 机）不在训练分布内，主方法相对规划器的优势在这里最大；学习对照在新布局上大幅退化（dqn 34.7%、ddqn 37.9%），说明直接在单一算例上训练的网络难以迁移到新的车间结构。

### 7.4 主面板因素分解（相对 six_arrival）

| 因素 | 水平 | paired_ppo | six_arrival | 差（pp） |
|---|---|---:|---:|---:|
| 订单数 | 24 | 71.90 | 71.67 | +0.23 |
| | 48 | 72.62 | 71.94 | +0.67 |
| | 96 | 70.59 | 70.42 | +0.17 |
| 负荷 $\rho$ | 1.0 | 79.93 | 79.62 | +0.31 |
| | 1.3 | 71.99 | 71.67 | +0.32 |
| | 1.6 | 63.18 | 62.74 | +0.44 |
| 交期系数 $\kappa$ | 1.5 | 64.61 | 64.21 | +0.40 |
| | 2.0 | 78.80 | 78.47 | +0.33 |

18 个联合工况中，11 个更高、4 个持平（24 单的 $\rho$=1.0 两格、24 单 $\rho$=1.3/$\kappa$=1.5、48 单 $\rho$=1.0/$\kappa$=2.0）、3 个更低（48/1.3/1.5：−0.14；96/1.6/1.5：−0.97；96/1.6/2.0：−0.14）。最大优势出现在 48 单、$\rho$=1.6（+1.53、+1.11）。**大规模高负荷工况（96 单、$\rho$=1.6）是主方法唯一系统性落后的区域**，可在讨论中结合固定视界与 12 张未来订单的上限解释。

### 7.5 离线最优差（8 个小车间，CP-SAT 均为 OPTIMAL）

全信息最优平均 79.514%。

| 方法 | 在线均值 | 平均最优差（pp） | 达到最优的例数 |
|---|---:|---:|---:|
| paired_ppo | 73.611 | 5.903 | 3/8 |
| legal_rollout | 72.569 | 6.944 | 2/8 |
| six_arrival | 72.569 | 6.944 | 2/8 |
| no_posterior_ppo | 72.106 | 7.407 | 1/8 |
| mean_return_ppo | 71.065 | 8.449 | 2/8 |
| ppo | 64.699 | 14.815 | 0/8 |
| a2c | 63.079 | 16.435 | 0/8 |
| SPT | 58.681 | 20.833 | 0/8 |
| dqn | 52.315 | 27.199 | 0/8 |

最优差包含"不知道未来"的信息代价，不能全部归于策略质量不足。

### 7.6 训练过程诊断（写作时务必如实）

数据：`training_epochs.csv`、`optimization.csv`、`training_costs.csv`。

| 方法 | 回合类型 | 前 300 epoch | 后 300 epoch |
|---|---|---:|---:|
| paired_ppo | 采样（on_policy_ppo，3 种子合计 600 次） | 65.458 | 67.188 |
| paired_ppo | 更新前 / 后贪心 | 66.667 / 66.667 | 66.667 / 66.667 |
| paired_ppo | 见证重放（已发现最好排程） | 75.722 | 79.167 |
| paired_ppo | 分支探索 | 72.167 | 75.167 |
| no_posterior_ppo | 采样 | 50.410 | 51.632 |
| ppo（学习对照） | 训练回合 | 47.477 | 70.431 |
| a2c / hgnn / dual_attention | 训练回合（后 300） | 68.491 / 68.954 / 70.032 | |

要点：

1. **主方法在训练算例上的贪心排程从头到尾都是 16/24 = 66.667%**；采样履约率提高约 1.7 pp。经验图上已发现 19/24（79.167%）的排程，与 CP-SAT 在 CS24 上的离线最优 19/24 相同（`docs/instance-study/CS24_CONVERGENCE_ANALYSIS.md`），但这一知识没有进入贪心策略。
2. 学习对照在 CS24 上训练到约 70%，在测试面板上只有 57–61%：它们拟合的是单一算例。主方法在训练算例上并不更好，测试面板上却高出约 10 pp。泛化优势来自后验规划证据和辅助训练分布，而不是对训练算例的优化。
3. 校准集上的保留模型：种子 11 在 epoch 12 时为 72.40%，epoch 300 时为 72.45%，之后不再更新；种子 12 始终保留 epoch 12（72.69%）；种子 13 从 72.34%（epoch 12）升到 72.74%（epoch 300）。**第一批之后的在线训练对校准成绩的提升不超过约 0.4 pp。**
4. 因此论文不应声称"PPO 在线训练带来持续改进"或"固定算例上贪心策略收敛到更优"。可以写的是：预拟合与在线训练学到了一组状态相关的置信度 / 折扣参数，在校准集上选出的模型在独立测试上排名第一。如果需要量化在线训练的作用，建议补做"仅预拟合、不在线训练（epoch 0）"的同面板评估（见 §10）。

### 7.7 计算成本

| 方法 | 中位延迟（ms） | P95（ms） | 训练时长（3 种子合计） |
|---|---:|---:|---:|
| paired_ppo | 35.94 | 337.25 | 11.11 h |
| mean_return_ppo | 36.11 | 337.86 | 11.00 h |
| no_posterior_ppo | 19.04 | 69.05 | 2.91 h |
| six_arrival | 7.22 | 57.49 | — |
| legal_rollout | 0.22 | 0.84 | — |
| SPT / SPT-mixed / EDD | ≈1.55 | ≈2.0 | — |
| dqn / ddqn / a2c / ppo | ≈3.0 | ≈3.5 | 0.29–0.97 h |
| hgnn / dual_attention / full | 4.4 / 5.8 / 4.6 | 5.0 / 6.4 / 5.6 | 0.54–0.72 h |

规则的延迟高于 `legal_rollout`，是因为规则走的是构造完整观测图的 `reference` 接口（`evaluation.py:156-160`）。主方法的 P95 较高，来自争用状态下的 16 个世界 × 至多 5 个分支的闭环模拟；即使取 P95，仍远低于车间工序的分钟级时间尺度，可在论文中据此论证在线可用性（需说明硬件与并发条件）。

---

## 8. 论文主张与证据边界

| 主张 | 结论 | 推荐表述 / 注意事项 |
|---|---|---|
| 主方法整体优于全部外部对照 | **支持**（预注册判据 12/12） | "在 90 个独立车间上平均履约率最高，并对每个外部对照同时满足更高均值与更多逐例胜数" |
| 显著优于最强规划器 | **弱支持** | 均值差 +0.359 pp，自助区间不含 0，但 Wilcoxon p=0.099，51 例平局。须同时报告两种口径，避免"显著"一词，或明确指出是哪种检验 |
| 后验终局模拟有贡献 | **支持** | 对 `no_posterior_ppo`：+0.517 pp [+0.278, +0.787]，39/39/12。注意该消融同时减少了计算 |
| 组间分歧修正有独立贡献 | **不支持 / 不确定** | +0.166 pp，区间跨零（选型面板上也只有 +0.032）。可写"有正向趋势但不确定"，不要列为主要贡献 |
| 对大幅优于深度强化学习基线 | **支持** | +10.7 到 +14.5 pp，85–90 胜、0 负。需同时说明对照只在单一算例训练、未使用辅助数据（§10） |
| 跨规模 / 跨布局泛化 | **部分支持** | 新布局 +2.43 pp（6/1/1）支持；长订单流 +0.17 pp、6/0/6，不能宣称优势 |
| 接近离线最优 | **支持（小规模）** | 平均差 5.9 pp，3/8 达到最优；仅限 12–18 单 |
| 训练稳定、持续改进 | **不支持** | 贪心在训练算例上不变；保留模型多为早期 epoch。可报告"采样履约率提升"与"跨种子 SD 0.125 pp"的稳定性 |
| 实时可用 | **支持（有条件）** | 中位 36 ms、P95 337 ms；约为六单规划器的 5 倍，需写明硬件与集群并发 |

---

## 9. 研究历程与负结果

正式方法是多轮迭代的结果。论文可在"方法动机"或附录中简述这段历程；选型证据必须标注性质，不可与正式测试混用。

### 9.1 时间线

| 阶段 | 时间 | 核心问题 | 结局 | 证据 |
|---|---|---|---|---|
| S0 FSHGRL（第一篇论文） | 2026-09-24 前 | HGNN + 流体松弛 + 剪枝 | 已录用；代码在提交 `83e08a82` 中移除 | git 历史 |
| S1 v1 正式实验 | 2026-09 至 10 | `full`（ACG-RL）：HGNN + 竞争图修正 + 情景偏好 + SPT 示范 | 与最强对照持平，两项机制增益未被识别 | `docs/RESULTS_ANALYSIS.md`、`docs/results-analysis.md`、`result/formal/` |
| S2 v2 重设计与预注册 | 2026-10-21 | 争用基准、"等机"语义、争用者注意力 | 预注册试点 H1–H4 **未执行**（仓库无 `result/pilot/`、`result/formal2/`） | `docs/preregistration-v2.md`、`docs/research-proposal.md` |
| S3 CS24 单算例收敛 | 2026-10-22/23 | 同一算例上的优化能力 | `full` 在 6 种配置中最差；示范初始化使策略近乎确定 | `docs/instance-study/` |
| S4 策略重构 | 2026-11-27 | 不训练的公开前瞻 + 瓶颈定价 | 规划器在确认面板 101 上为 70.35%，比最好的 DRL（PPO，60.96%）高 9.39 pp [8.26, 10.57]，52/1/1 | `docs/redesign-pilot/REPORT.md` |
| S5 DRL 多轮预实验 r01–r16 | 2026-11 | 让 DRL 超过规划器和同预算纯搜索 | 多轮通过外部对照，但"学习贡献"检验全部失败 | `docs/drl-epoch-pilot/REPORT.md` |
| S6 价格比较（面板 901） | 2026-11 | 产能价格 PPO（`capacity_ppo`） | 低于六单规划器 −0.219 pp，无候选晋升 | `docs/price-comparison/` |
| S7 配对搜索比较（面板 902） | 2026-11-29 | 配对后验回报 PPO | 三个候选均合格，`paired_ppo` 均值最高，被选定 | `docs/paired-search-comparison/` |
| 正式实验 | 2026-11-29 之后 | 新种子 11–13、新面板 118 例 | 预注册判据 12/12 通过 | `docs/paired-paper/formal/` |

### 9.2 v1 正式实验（附录素材）

50 个固定算例、73 个作业、6,400 万交互；核心方法 5 种子 × 100 万交互。主测试 12 例的平均履约率：`no_scenario` 90.399%、`full` 90.243%、`ppo` 90.139%、EDD 90.017%、`hgnn` 89.896%。大车间上 `full` 88.809%，低于 `hgnn` 的 90.521%（差 −1.712 pp [−2.546, −0.781]）。组件效应均不显著：`full − no_graph` +1.354 [−0.104, 3.611]，`full − no_scenario` −0.156 [−0.851, 0.295]，`full − no_demo` +1.128 [−0.122, 2.292]。主要原因是基准接近饱和、情景标签 83.4% 为平局、可靠性超过 0.5 的标签只有 3.8%。v1 与正式实验的基准、等待语义和预算口径都不同，90% 与 71% 不可比较。

### 9.3 选型面板排名

**S6（面板 901，54 例）**：six_arrival 70.274%，capacity_ppo 70.055%，fixed_mix_ppo 69.940%，price_only_ppo 69.586%，legal_rollout 68.519%；最好的学习对照 ppo 58.629%，`full` 52.353%。`verdict.json` 记为 `selected: null`。

**S7（面板 902，54 例）**：paired_ppo 71.721%，mean_return_ppo 71.689%，no_posterior_ppo 71.373%，six_arrival 71.258%，legal_rollout 70.255%，ppo 61.690%。`paired_ppo` 相对 six_arrival +0.463 pp [+0.135, +0.817]，15/27/12；相对 mean_return_ppo 只有 +0.032 pp [−0.225, +0.283]。该面板同时用于晋升，71.721% 带选择偏差。选型时三个候选在 CS24 上的贪心成绩同样都是 16 → 16。

### 9.4 应写入讨论或局限的教训

1. **固定算例收敛 ≠ 泛化。** S5 中各轮在 CS24 上几乎都达到 19/24，但开发集和确认集多次低于自身初始化或同预算纯搜索（如 r07/r08 显著低于纯搜索，r09 打平，r15 低于初始化 0.424 pp）。正式实验中学习对照的表现（训练约 70%、测试 57–61%）是同一现象。
2. **训练采样表现 ≠ 贪心部署表现。** S3 中 PPO 采样达到过 19/24，贪心只有 17/24；正式实验中主方法贪心始终 16/24。
3. **探索强度与权重学习混杂。** r12 种子 3：学习权重 +5.38 pp，单纯降低探索 +4.90 pp；r14 仅降低探索就提高 4.14 pp。报告训练曲线时应区分采样回合与贪心回合（正式数据已按 `role` 区分）。
4. **经验中已有好方案，但网络学不进去。** 经验图拼接显示训练经验中已含 19 单方案，只需拼接约 50 处派工；以此训练的网络在开发集上只有约 59.8%。
5. **估值更准不等于决策更好。** 情景条件化估计的 MSE 下降，但动作收益略差。
6. **组间分歧项未被支持**（S7 +0.032 pp，正式 +0.166 pp，区间均跨零）。

### 9.5 证据边界

**可引用（须注明预实验 / 选型性质）**：v1 结果（动机与负结果，附录）；CS24 单算例研究（只说明单一工况上的优化能力）；S4、S5 的设计演进与审计；面板 901 和 902 的排名（"用于晋升的选型面板"）。

**不可混用**：
- 面板 902 的 71.721% 不能与正式 71.701% 合并或并列为"重复验证"；
- 确认面板依次被打开（101、201、202、203、204、901、902），18 例开发面板也被反复使用，论文应披露尝试次数；
- 不同面板的绝对水平不可比（同一 six_arrival 在 901 上为 70.274%，在 902 上为 71.258%）；
- 方法在同一生成器分布上经多轮开发得到，泛化主张应限定在该生成器。

### 9.6 文档间的不一致（写作时注意核对）

- `preregistration-v2.md` 称 v1 主测试 12 例中"8 个所有方法约 100%"，按 `results-analysis.md` 的逐单元表，不低于 99% 的只有 6 个单元。
- `results-analysis.md` §9.1 称 `full` 是"唯一单调上升"的方法，同表中 `no_scenario` 也单调上升。
- 关于 v1 门控是否被启用，`results-analysis.md` 与 `RESULTS_ANALYSIS.md` 的解读不一致（种子 5 的门控约为 5e-7）。
- DRL 报告中 r12 种子 1 标为"仍在训练"，r13、r16 没有最终成绩；若写"16 轮"，需说明。
- S4 与 r07–r10 的 `selection.json` 时间戳集中在 2026-11-27 同一天，若论文需给出日期，应以原始运行目录为准。

---

## 10. 审稿风险与应对建议

| 风险 | 说明 | 建议 |
|---|---|---|
| 对照公平性 | 学习对照只在 CS24 上训练，主方法另用了 108 车间语料、720 车间先验、每种子 125 个辅助车间和 18 个校准车间 | 在实验设置中单列"信息与计算预算"表（数据来源、辅助决策步、训练时长、推理延迟）。可补充一组"学习对照也在同一生成分布上训练"的实验，或至少论证其预算口径 |
| 对最强对照的增益小 | +0.359 pp，51/90 平局 | 主文强调"在 41 个有差异的车间上 22 胜 17 负"、各工况分解和新布局 +2.43 pp；在讨论中说明为何多数车间平局（主方法以六单规划器为锚点，只在存在可靠证据时偏离） |
| 在线 RL 作用存疑 | 贪心在训练算例上不变，选模多为早期 epoch | 补做"预拟合后、未在线训练"的模型（epoch 0）和"未训练网络（零初始化头）"在同一 90 例上的评估，量化学习的增量。若增量很小，把方法定位为"后验规划 + 学习校准"，而非"RL 驱动" |
| 手工常数多 | 打分公式中有 8 个固定常数 | 说明来源（选型轮 r17 冻结），并在附录给出敏感性分析，或说明它们定义了网络可学习调节的区间 |
| 多轮选型的选择偏差 | 选型面板 101、201–204、901、902 依次被打开 | 正式实验使用新种子和指纹隔离的新面板；在附录如实列出尝试次数（§9） |
| 只有三个训练种子 | 区间以种子为条件 | 报告跨种子 SD；必要时补种子 |
| 未做多重比较校正 | 14 个配对比较 | 主张以预注册判据为准；p 值放附录并注明未校正，或给出 Holm 校正 |
| 推理延迟 | P95 337 ms | 给出延迟分布图，说明与工序时间尺度的比例；可讨论减少查询数或世界数的折中 |
| 泛化范围 | 生成器分布固定（工时 U{4..30}、资格 0.8、Poisson 到达） | 结论限定在该生成器；可补充 MMPP 突发到达（生成器已支持 `mmpp`）作为分布外测试 |

---

## 11. 论文章节与代码 / 数据对照

| 论文部分 | 代码 | 数据 / 图表 |
|---|---|---|
| 问题描述、模型 | `environment/env.py`、`environment/problem.py`、`data/generator.py` | 算例示例：`data/instances/fixed2/cases/CS24-R1.3-K1.5-r1.csv` |
| 方法：后验模型 | `agent/_causal_six_population.py`、`agent/paired_dispatch.py:posterior_worlds` | 先验：`configs/drl_rounds/assets/causal_six_population.{npz,json}` |
| 方法：配对模拟 | `agent/_causal_six_native.py`、`agent/causal_six_kernel.cpp`、`agent/closed_return_kernel.cpp` | — |
| 方法：网络与训练 | `agent/paired_dispatch.py`、`agent/experience_graph.py`、`scripts/paper_study/training.py`、`scripts/resource_price_learning.py`、`scripts/experience_graph_learning.py` | 超参数：`configs/paired_search_comparison.json` |
| 对照方法 | `agent/rules.py`、`agent/model.py`、`agent/dispatch_redesign.py`、`agent/causal_six.py`、`agent/tree_baseline.py`、`scripts/pipeline.py` | — |
| 实验设置 | `configs/paired_paper.json`、`scripts/paper_study/design.py` | `data/instances/paired_paper/index.csv`、`docs/paired-paper/formal/matrix.csv` |
| 主结果表 | `scripts/paper_study/reporting.py` | `ranking.csv`、`paired_effects.csv`、`ranking.svg/png` |
| 工况分析 | 同上 | `conditions.csv`、`case_means.csv` |
| 离线最优差 | `environment/offline_cpsat.py`、`scripts/paper_study/evaluation.py:references` | `offline_gaps.csv` |
| 训练曲线 | `reporting.py:figures` | `training_epochs.csv`、`training.svg`、`optimization.csv`、`optimization.svg` |
| 计算成本 | `evaluation.py:latency` | `latency.csv`、`latency_samples.csv`、`training_costs.csv` |
| 可复现性声明 | `scripts/run_paper.py`、`docs/paired-paper/validation.md` | `docs/paired-paper/formal/{freeze,models,publication,verified}.json` |

以上表格路径均位于 `docs/paired-paper/formal/paper_assets/`。复现命令：

```bash
python scripts/run_paper.py plan
```

```bash
python scripts/run_paper.py all
```

```bash
python scripts/publish_paper_results.py --check-tables
```

正式实验软件环境：Linux、Python 3.11.13、PyTorch 2.6.0+cpu、NumPy 2.2.6、OR-Tools 9.11.4210；每个作业单线程。C++17 内核首次运行时本地编译。

---

## 12. 术语中英对照（建议论文统一使用）

| 中文 | 英文建议 | 代码标识 |
|---|---|---|
| 配对后验回报演员–评论家 | Paired Posterior-Return Actor–Critic (PPR-AC) | `paired_ppo`、`PairedDispatchActor` |
| 仅用组均值的消融 | Mean-return ablation | `mean_return_ppo` |
| 移除后验终局模拟的消融 | No-posterior ablation | `no_posterior_ppo` |
| 六单到达情景规划器 | Six-arrival scenario planner | `six_arrival`、`causal_six.strong_return` |
| 合法事件前瞻规划器 | Legal-event rollout planner | `legal_rollout`、`LegalRolloutPolicy` |
| 整单按期履约率 | On-time order fulfillment rate | `eta` |
| 等机 | Wait-for-machine | `Wait`、`dominating_wait` |
| 无望订单丢弃 | Hopeless-order discard | `_discard_hopeless` |
| 共同随机数 | Common random numbers (CRN) | 同一 `_Scenarios` 用于所有首动作 |
| 因果延续策略 | Causal continuation policy | `choose_visible` |
| 见证轨迹 / 经验图 | Witness trajectory / experience graph | `TrajectoryGraph.solve` |
| 校准集选模 | Calibration-based model selection | `calibration_shops` |
| 节拍（流体瓶颈负荷） | Fluid bottleneck takt | `_Prices.takt` |

---

## 13. 写作建议

### 13.1 与代码一致的贡献表述（草稿）

1. **问题建模**：在订单动态到达、不可抢占的柔性流水车间中，以整单按期履约率为目标，给出只使用公开信息的事件驱动 MDP，包括"等机"动作的支配可行条件和无望订单的即时判定。
2. **后验配对回报**：由已到达历史推断未来订单流（到达率、订单流长度、产品构成、交期尺度）的贝叶斯后验；在共同随机数下，对少数候选首动作做因果闭环模拟，并用状态合并得到精确的整单数差。
3. **学习的置信校准**：注意力演员–评论家不直接替代规划，而是学习对后验证据的置信度、对组间分歧的风险厌恶和一个有界残差。训练结合 PPO、配对策略梯度、经验图见证模仿和离线语料。
4. **预注册的大规模评估**：15 个方法、118 个独立车间、4,130 条在线轨迹、精确分数下的配对统计、全信息 CP-SAT 最优参照与同状态计时，所有原始轨迹可物理回放复验。

不建议列为贡献的：组间分歧修正的独立增益（区间跨零）；"PPO 带来持续改进"（训练诊断不支持）。

### 13.2 图表计划

| 图 / 表 | 内容 | 数据来源 |
|---|---|---|
| 图 1 | 方法框架（§3.1 流程图） | — |
| 图 2 | 配对闭环模拟示意：同一假设未来上多个首动作分支，状态合并后差值固定 | `causal_six_kernel.cpp` |
| 表 1 | 超参数（§3.8） | `paired_search_comparison.json` |
| 表 2 | 方法名单与信息 / 计算预算（§4.1、§5.2） | `training_costs.csv`、`latency.csv` |
| 表 3 | 主面板排名与配对效应（§7.1–7.2） | `ranking.csv`、`paired_effects.csv` |
| 图 3 | 主面板排名条形图 | `ranking.svg` |
| 表 4 | 泛化面板（§7.3） | `ranking.csv`、`paired_effects.csv` |
| 图 4 | 18 个工况相对六单规划器的差值热图（订单数 × 负荷 × 交期） | `conditions.csv` 中 `factor=cell` |
| 表 5 | 离线最优差（§7.5） | `offline_gaps.csv` |
| 图 5 | 训练曲线：按 `role` 区分采样、贪心、见证重放 | `training_epochs.csv` |
| 图 6 | 延迟分布（箱线图或 ECDF，对数轴） | `latency_samples.csv` |

`reporting.py` 自带的 `training.svg` 只画了各方法的混合回合散点和移动均值，没有按 `role` 区分。论文的训练曲线图建议重画，把主方法的采样回合、贪心回合和见证重放分开，否则读者会误以为贪心策略在提升。

### 13.3 建议补做的实验（按优先级）

1. **在线训练的增量**：用每个种子的 `initial.pt`（750 步预拟合后、在线训练前）和零初始化网络，在同一 90 例上评估。这能直接回答"RL 学到了什么"。`initial.pt` 位于完整运行目录 `result/paired_paper/training/<method>/s<seed>/`，未随 GitHub 发布；没有它时可用相同种子重跑预拟合（750 步，单线程确定性，可逐位复现）。
2. **模拟规模与学习的分离**：六单规划器换成主方法的模拟规模（12 张未来订单、16 个世界、5 个查询动作）、保留固定阈值规则，检验增益是来自更多模拟还是来自学习的打分。
3. **对照的数据公平性**：至少让一个强学习对照（如 ppo 或 hgnn）也在同一生成分布（`population_shop`）上训练，或在正文中明确论证预算口径。
4. **分布外到达**：生成器已支持 MMPP 突发到达（`data/generator.py:sample_arrivals`），可加一个小面板检验后验模型失配时的稳健性。
5. **打分常数的敏感性**：对 `gain_scale`、`neural_scale`、`queried_actions`、世界数做单因素扰动。
