# 动态订单柔性流水车间调度 · 配对后验回报 PPO

本仓库实现论文主方法 **配对后验回报演员–评论家**（`paired_ppo`）。车间在订单陆续到达时决定把哪张订单派给哪台机器，目标是提高整单按期履约率。已发布的正式实验包含 15 个方法。10 个学习方法各用种子 **11、12、13**，在 `CS24-R1.3-K1.5-r1` 上完成 **1,500 个完整 epoch**。15 个方法在 118 个独立车间产生 4,130 条在线轨迹，已通过集群和本地全量回放。[正式协议](docs/paired-paper/experiment-spec.md) · [复验凭证](docs/paired-paper/formal/verified.json)

主方法在原 15 法的主面板 90 例上平均履约率为 **71.701%**，排名第一。相对最强外部对照六单规划器，均值高 **0.359 个百分点**，逐例为 **22 胜、51 平、17 负**。长订单流、消融、最优差、训练曲线与推断代价的证据一并列在结果页。[正式结果与论文结论](docs/claim-verdicts.md) · [论文表图](docs/paired-paper/formal/paper_assets/REPORT.md) · [4,130 条逐策略逐例成绩](docs/paired-paper/formal/paper_assets/seed_scores.csv)

**补充实验已完成。** 第三个消融 `fixed_posterior_head` 使用与主方法相同的后验模拟预算。原 118 个车间的 16 法扩展比较已发布 4,248 条逐例成绩，另有 90 个新车间的 360 条独立验证成绩。[补充结果与数据下载](docs/paired-paper/fixed-head-ablation/README.md) · [补充实验命令](#补充实验)

**只评估的补充实验 E1、E2 已完成。** E1 是偏离先验的测试集：120 个新车间，720 局。E2 在 90 个独立车间上补跑 PSL、KOR 和三种规则，共 450 局。两者都在产生任何结果前预注册，不训练任何策略。[说明与命令](#只评估的补充实验e1e2)

## 1. 方法和代码导航

策略只读取公开工艺目录、已到达订单和当前机器状态。它生成两组各 8 个假设未来，在相同未来中比较不同首动作能多完成几张订单。注意力网络结合配对履约差、两组分歧和学得的动作偏好，给全部合法派工及等机动作打分。PPO 使用实际排程的回报训练策略和评论家。完整方法、仅用组均值和移除额外模拟的两个消融分别初始化、采样和更新。

```mermaid
flowchart LR
  CFG[协议与种子] --> DATA[训练算例与独立评估 CSV]
  DATA --> ENV[离散事件车间]
  ENV --> STATE[当前公开状态]
  STATE --> PPO[配对后验回报 PPO]
  PPO --> ENV
  PPO --> CKPT[校准并封存权重]
  CKPT --> EVAL[同场评估与串行计时]
  DATA --> EVAL
  DATA --> EXACT[小规模离线 CP-SAT]
  EXACT --> REPORT[配对统计和论文表图]
  EVAL --> REPORT
```

| 位置 | 读者从这里了解 |
|---|---|
| [实验配置](configs/paired_paper.json) · [15 个方法和网络参数](configs/paired_search_comparison.json) | 固定主方法、预算、种子、算例设计、离线求解和计时 |
| [数据生成](data/generator.py) · [设计与校验](scripts/paper_study/design.py) | 固定算例、训练与测试隔离、阶段身份 |
| [环境](environment/env.py) · [公开状态](environment/public.py) | 动作合法性、等机、可见信息、订单结算 |
| [策略网络](agent/paired_dispatch.py) · [训练循环](scripts/paper_study/training.py) · [PPO 更新](scripts/resource_price_learning.py) | 后验模拟、注意力、回报分布、真实轨迹与校准 |
| [评估](scripts/paper_study/evaluation.py) · [统计与绘图](scripts/paper_study/reporting.py) | 同车间比较、推理成本、逐例复验、图表导出 |
| [统一入口](scripts/run_paper.py) | 按阶段调度、并发、重试和日志 |
| [固定评分头](agent/fixed_posterior_head.py) · [补充协议](configs/fixed_head_ablation.json) · [补充实验入口](scripts/run_fixed_head_ablation.py) | 同预算消融、扩展至 16 法的排名与独立算例配对验证 |

## 2. 运行环境

在仓库根目录执行下列命令。本机解释器为 `E:\anaconda3\envs\python3.13\python.exe`，验收环境为 Windows、Python 3.13。激活后可用 `python -c "import sys; print(sys.executable)"` 核对。安装项目依赖，并确认 PATH 中能找到支持 C++17 的 g++ 或 clang++。数值内核首次运行会本地编译。训练与在线推断使用 CPU，每个作业一个 Torch 线程。

正式成绩使用 Linux、Python 3.11.13 和 PyTorch 2.6.0+cpu 生成。在 Python 3.11.13 的 Linux 环境中，执行 `python -m pip install -r configs/requirements-formal-linux.txt` 可安装正式实验的 Python 软件版本。[正式环境依赖](configs/requirements-formal-linux.txt)

```powershell
conda activate python3.13
python -m pip install -r requirements.txt
```

## 3. 冒烟与正式一键命令

先查看正式计划，再用独立工程目录走通真实训练、四类数据、全部 15 个在线方法、离线求解、统计和复验。

```powershell
python scripts/run_paper.py plan
python scripts/run_paper.py smoke
```

冒烟在 `result/paired_paper_smoke/` 使用种子 71，每个学习方法训练 12 个完整回合。成功标志为最后输出含 `"mode": "engineering"` 的复验统计，并生成 `verified.json`。

训练开始前的工程验收通过了全部 183 项测试。独立源码包重放了 60 条工程轨迹、1,267 次决策和 360 张订单，两次独立冒烟产生了相同的 10 组网络张量和全部动作序列。正式作业完成后的本地复核另有记录。[工程验收](docs/paired-paper/validation.md) · [正式结果复核](docs/paired-paper/validation/formal-recheck.json)

**以下命令从头训练原正式协议的 30 个作业，生成 15 法论文表图并复验。** 已完成的相同步骤可校验复用。第 16 个方法使用下节的独立入口。

```powershell
python scripts/run_paper.py all
```

## 补充实验

**在原 118 个车间补跑固定评分头并生成 16 法表图**。在仓库根目录执行。第一行显示矩阵，第二行逐例运行并回放新增策略，第三行从原始记录复核表图。这个面板直接读取公开的逐例成绩，无需下载网络权重。

```powershell
python scripts/run_fixed_head_ablation.py plan
python scripts/run_fixed_head_ablation.py run
python scripts/run_fixed_head_ablation.py verify
```

原 15 法的 4,130 行逐例成绩通过归档哈希校验后并入分析；新增确定性策略在每例运行一次，共补跑 118 条，合计 **4,248 条、每例 36 个策略实例**。种子 0 标识确定性策略。两个原 PPO 消融和全部规则、学习与规划对照均参与排名。主方法种子 11、12、13 先在同例上取均值，再与固定头计算逐例胜／平／负及分工况的 95% 自助区间。主表使用 90 个主面板车间，长订单流、新布局和小车间各自单列。

固定头复用主方法的公开状态、参考动作、至多 5 个候选的配对模拟、两组各 8 个共享未来，以及全体合法动作和等机选项。它将神经偏好残差置零，两个门控固定为 0.5。若 `m` 是两组平均增益的均值，`l` 是较低一组的平均增益，终局增益项为 `3.8 × [m − 0.425 × (m − l)]`，再加原参考动作奖励与公共先验评分。公共先验沿用原标定值。固定头无需单独训练，对应产物是逐例履约率和推理成本。相同公开状态上的模拟预算一致，两种策略在整例运行中可以访问不同状态。[固定评分实现](agent/fixed_posterior_head.py) · [主方法评分与模拟实现](agent/paired_dispatch.py)

**先做工程自检**可运行以下命令。它在原面板取一个主例和一个小例，从公开成绩读入 70 行，实际生成并回放 2 条；输出独立存放在 `result/fixed_head_ablation/published_smoke/`。

```powershell
python scripts/run_fixed_head_ablation.py run --smoke
python scripts/run_fixed_head_ablation.py verify --smoke
```

**在新车间上独立验证评分头的贡献（可选）**。补充消融是在原正式结果公布后提出的。独立面板沿用原主面板的 18 种工况，每种生成 5 个新车间，固定生成域为 `41783062`。同一批 90 例上逐一评估主方法三个已训练种子和固定头，得到 360 条新轨迹。该面板单独报告两个方法的差值。以下命令使用本地原正式运行目录中的三个主模型。

```powershell
python scripts/run_fixed_head_ablation.py plan --panel independent
python scripts/run_fixed_head_ablation.py run --panel independent --model-run result/paired_paper
python scripts/run_fixed_head_ablation.py verify --panel independent --model-run result/paired_paper
```

只有公开仓库时，可先执行 `python scripts/run_paper.py prepare` 和 `python scripts/run_paper.py train-main`，再用上面三行命令评估自行复现的模型。补充协议记录每个模型的张量哈希以及封存记录与正式归档的匹配情况。给独立面板命令加 `--smoke` 可在专用工程生成域 `41783061` 取一个车间检查全流程。

默认输出在 `result/fixed_head_ablation/published/` 和 `result/fixed_head_ablation/independent/`。成功后根目录有 `verified.json`，逐步轨迹在 `evaluations/`。在 `paper_assets/` 查看 `ranking.csv`、`paired_effects.csv`、`case_means.csv`、`conditions.csv`、`seed_scores.csv` 以及 `fixed_head_effect.png` 和 SVG 版。效果图的正值表示主方法履约率较高，单位为百分点。每个面板在 SPT 共同状态上另采集本次运行策略的串行延迟，`latency_samples.csv` 对应的机器和软件版本在 `timing.json`。独立面板适合在同一台机器上比较两个方法的推理成本。中断可重跑相同命令；若改变面板、程序或模型，请用 `--output` 指定新的目录。

Windows 上，若仓库解压在很深的临时目录，写入 `.json.*.tmp` 时可能超过系统路径长度限制。可为 `run` 和 `verify` 同时传入相同的短路径，例如 `--output D:\runs\fixed-head`。

## 只评估的补充实验（E1、E2）

设计见 [预注册配置](configs/prior_shift.json)，于 2026-12-09 提交，当时尚无任何结果。两项实验都只评估已发布的确定性策略（种子 0），不训练、不调参、不选模。冻结的正式研究文件和研究哈希保持不变。

- **E1：偏离先验的测试集。**
  - 车间：48 单，3 个产品，3 个阶段，每阶段 2 台机器。
  - 两个区组：交期因子 1.5 和 2.0。每个区组有 6 个条件，每个条件 10 个车间：
    - 对照：后验假设的泊松到达、均匀产品组合，负载 1.3；
    - 突发到达；
    - 产品组合倾斜（0.6、0.3、0.1）；
    - 负载 2.0；
    - 流中途变速（负载约 0.98，之后约 1.95）；
    - 交期宽裕度 1.1 或 2.6，落在先验网格之外。
  - 同一区组和重复号下，各条件共享其余随机抽样，因此每个偏离车间都与一个对照车间逐例配对。
  - 生成域为 `41783064`。指纹检查确认其订单流与全部开发集、测试集和先验拟合车间都不相交。
  - 方法：`fixed_posterior_head`（论文中的 PPR-AC w/o LC）、PSL、KOR、SPT-CR、SPT、EDD。
- **E2：独立面板补跑。** 在已发布的 90 个独立车间上补跑 PSL、KOR 和三种规则。结果与已发布的主方法和固定头成绩一起排名；运行器断言后两者的已发布行原样不变。

运行前先做可复现性门控 `gate`：在当前机器上重新生成全部已发布车间并逐字节比较，再重放 23 条已发布轨迹并比较决策序列。门控不通过时，`run` 拒绝运行。

**E2。** 本机记录的新增 450 局决策时间合计约 4 CPU 分钟。

```powershell
python scripts/run_prior_shift.py gate
python scripts/run_prior_shift.py prepare --panel independent
python scripts/run_prior_shift.py run --panel independent
python scripts/run_prior_shift.py report --panel independent
python scripts/run_prior_shift.py verify --panel independent
python scripts/run_prior_shift.py publish --panel independent
```

**E1。** 本机记录的 720 局决策时间合计约 0.7 CPU 小时。先用试点确定每个条件的车间数：`run --pilot` 只运行重复号 0（72 局），`decide` 按注册的预算规则选定。

```powershell
python scripts/run_prior_shift.py prepare
python scripts/run_prior_shift.py run --pilot
python scripts/run_prior_shift.py decide
python scripts/run_prior_shift.py run
python scripts/run_prior_shift.py report
python scripts/run_prior_shift.py verify
python scripts/run_prior_shift.py publish
```

运行说明：

- `report` 之前，运行器只输出局数和 CPU 时间，不输出任何履约率。
- `run` 可以中断，重跑同一命令即从断点续跑；每块不超过 25 分钟，可用 `--limit-minutes` 修改。
- 加 `--smoke` 时，在工程生成域 `41783063` 上用 12 单的车间检查全流程，输出单独存放。
- 中间结果在 `result/prior_shift/<面板>/`；`publish` 把通过复核的结果复制到 [E1 结果](docs/paired-paper/prior-shift/) 和 [E2 结果](docs/paired-paper/independent-planners/)。
- 有正式权重时，`run --trained` 会在 E1 上加入主方法和 7 个 DRL 对照。运行前会核对 `models.json` 中的摘要；这部分记录使用单独的令牌，不影响未训练方法的记录。

**证据阶梯与未训练版本的比较（不运行任何局）。** 下面的脚本从已发布的逐例成绩计算以下四类结果，写入 [docs/paired-paper/revision/](docs/paired-paper/revision/)：

- 各面板逐级的证据阶梯：最强规则或 DRL → KOR → PSL → 固定头 → 主方法；
- 固定头对 11 种外部方法的比较；
- 与固定头决策完全相同的主方法运行数；
- 测试运行中的每次决策时间。

加 `--check` 只重算并比较，不写文件。

```powershell
python scripts/paper_decomposition.py
python scripts/paper_decomposition.py --check
```

## 4. 正式数据

```powershell
python scripts/run_paper.py prepare
```

118 个固定车间随仓库逐例交付。主比较 90 例，长订单流 12 例，五／七阶段新布局 8 例，离线参照小车间 8 例。准备阶段检查数据和训练输入，记录源码身份、环境和运行矩阵。评估面板与用于选方法的两轮预实验分开。[算例索引](data/instances/paired_paper/index.csv) · [生成及排重协议](docs/paired-paper/experiment-spec.md)

## 5. 训练主方法

```powershell
python scripts/run_paper.py train-main
```

三个种子各做 750 次训练语料初始化更新，再完成 125 个在线批次。每批有 8 个随机 PPO 回合、1 个分支探索、1 个可行轨迹回放和更新前后各 1 个贪心回合。每个 epoch 对训练算例的全部 24 单完成结算。辅助生成和 18 个校准车间的排程单独记录。保留模型按校准集成绩选择。

## 6. 训练消融与学习对照

```powershell
python scripts/run_paper.py train-ablations
python scripts/run_paper.py train-controls
```

两个消融共 6 个作业。DQN、Double DQN、A2C、PPO、HGNN、双注意力及原完整 HGNN 共 21 个作业。三种规则和两种规划器直接参与评估。比较名单连同主方法共 **15 个完整方法**；每例有 30 个学习策略与 5 个确定性策略的结果。

## 7. 同场评估、离线参照与成本

```powershell
python scripts/run_paper.py evaluate
python scripts/run_paper.py reference
python scripts/run_paper.py timing
```

评估阶段先封存全部正式权重，再按逐例 CSV 执行 **4,130 次在线排程**。负荷、交期、订单数和车间布局的敏感性分析复用这些同场记录。CP-SAT 获知真实未来，输出小规模离线参照、界和排程回放，`OPTIMAL` 表示已证明最优。每个策略在 SPT 轨迹的同一组公开状态上顺序计时，每状态预热 1 次、记录 5 次。正式集群运行允许不同策略的计时作业并发。

## 8. 统计、绘图与复验

```powershell
python scripts/run_paper.py report
python scripts/run_paper.py verify
```

主表等权汇总主面板 90 个车间，每例先对训练种子平均。逐例胜负用精确分数判断。配对区间在同一工况内重抽车间 10,000 次，跨种子标准差单列。正式实验固定主方法，报告完整保留领先、平局和落后结果。复验从模型与原始记录重算排名，并把全部已记录的派工与等待放回环境逐单重走。

## 9. 并发、恢复和 PyCharm

`all` 默认最多 3 个独立作业并发。命令末尾可指定正整数，以下命令以单作业顺序执行完整正式实验。数据准备、共用状态计时、统计与导出串行。作业并发数、单个作业的训练环境数、独立训练种子数和计时重复数各自独立。

```powershell
python scripts/run_paper.py all 1
```

每个训练或评估进程有独立日志和结果目录。Windows 按物理内存和可用提交内存错峰启动。已知内存压力会降低并发再试。其他失败停止发新任务，错误指向对应日志。候选每 12 个完整回合提交恢复状态。中断后重跑原命令即可恢复，数据或源码身份冲突会报告具体阶段。要独立重新运行，可为所有阶段指定同一个新的 `--output` 目录。

预实验中完整模型三个种子合计约 8.57 CPU 小时，单进程峰值工作集约 0.73 GiB。正式 DQN 和 Double DQN 的满经验缓冲历史探针测得单进程峰值 5.91 GiB。本入口在启动这两类作业前要求至少 8 GiB 可用物理内存，Windows 另需 9 GiB 可用提交内存。若日志提示内存不足，释放内存后以原目录和 `all 1` 接续。正式长订单流与新布局的墙钟时间、训练成本及决策延迟由本次运行测得。

PyCharm 选择上述解释器，脚本选择 `scripts/run_paper.py`，工作目录设为仓库根目录，参数填 `smoke`、`all` 或对应阶段名。

正式实验的 22 个逻辑作业全部完成。30 个独立训练作业并行时，训练阶段的墙钟时间约为 3 小时 58 分。每个策略顺序测量同一批公开状态上的决策延迟，计时期间多个策略可以并发。训练作业各自的耗时与逐方法延迟均已发布。[训练成本](docs/paired-paper/formal/paper_assets/training_costs.csv) · [决策延迟](docs/paired-paper/formal/paper_assets/latency.csv)

## 10. 论文产物

以下路径均相对于 `result/paired_paper/`。正式流程成功完成时，根目录有 `verified.json`，报告与图表位于 `paper_assets/`。

| 论文内容 | 生成阶段 | 输出 |
|---|---|---|
| 环境、源码、矩阵 | prepare | `runtime.json`、`freeze.json`、`matrix.csv` |
| 模型、曲线、恢复 | 三个 train 阶段 | `policies/<方法>/s<种子>/` 下的数值权重、配置、逐回合与更新日志；`training/` 与 `controls/runs/` 下的恢复记录 |
| 逐例证据、订单身份 | evaluate | `models.json`、`evaluations/<方法>/s<种子>/` |
| 离线排程与计时原始样本 | reference、timing | `references/`、`timing/` |
| 主比较、消融、配对区间 | report | `REPORT.md`、`ranking.csv`、`paired_effects.csv`、`case_means.csv`、`seed_scores.csv` |
| 泛化、因素敏感性、最优差 | report | `conditions.csv`、各分组排名、`offline_gaps.csv` |
| 收敛、优化与计算成本 | report | `training_epochs.csv`、`optimization.csv`、`training_costs.csv`、`latency_samples.csv`、`latency.csv` |
| 论文图与结论 | report、verify | `ranking`、`training`、`optimization` 的 SVG 和 PNG，`verdict.json`、`manifest.json`、根目录 `verified.json` |

GitHub 版提供全部正式排名、配对统计、4,130 条逐策略逐例成绩、45,000 个训练 epoch、31,500 个计时样本及论文图。以下命令可在新克隆的仓库中校验论文材料并生成独立包。网络权重、恢复检查点和逐步回放包保存在完整运行目录。需要重新训练和回放时使用第 3 节的 `all` 命令。[结果数据字典](docs/paired-paper/data-dictionary.md) · [正式结果与论文结论](docs/claim-verdicts.md) · [训练开始前的工程验收](docs/paired-paper/validation.md)

```powershell
python scripts/publish_paper_results.py --check-tables
python scripts/package_paper.py --output dist/paired-paper-formal.zip
```

## 历史研究

选择当前主方法的 54 例预实验中，平均履约率为 71.721%，六单规划器为 71.258%。旧 HGNN 的 73 作业、6,400 万交互属于另一份实验协议。各阶段的论文数据可从下表查阅。部分历史报告引用本地完整运行生成的权重和轨迹包，公开表格给出相应的成绩、诊断或文件指纹。

| 实验 | 论文结果 |
|---|---|
| 旧版正式实验 | [结果分析](docs/RESULTS_ANALYSIS.md) · [正式结果表](result/formal/paper_assets/) |
| 固定 CS24 收敛 | [原交互预算的曲线与诊断](result/instance/CS24-R1.3-K1.5-r1/paper_assets/) · [每作业 1,500 个完整 epoch 的曲线与诊断](result/instance_epochs/CS24-R1.3-K1.5-r1/paper_assets/) |
| 策略重构和多轮深度强化学习预实验 | [策略重构比较](docs/redesign-pilot/REPORT.md) · [多轮开发和独立确认](docs/drl-epoch-pilot/REPORT.md) |
| 资源价格策略及配对后验回报策略选型 | [资源价格排名](docs/price-comparison/ranking.csv) · [配对后验回报排名](docs/paired-search-comparison/ranking.csv) · [消融与部署复验](docs/paired-search-comparison/verification/README.md) |

历史阶段的命令和预算见[历史运行手册](docs/historical-reproduction.md)。
