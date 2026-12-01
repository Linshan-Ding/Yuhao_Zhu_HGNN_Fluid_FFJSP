"""Render the read-only diagnosis; does not touch any experiment directory."""
from analyze_readonly import *
import html
from result.storage import read_csv

d=json.loads((OUT/'analysis.json').read_text());probes=json.loads((OUT/'probes.json').read_text())
traces=json.loads((OUT/'final_trace_audit.json').read_text())
summary=read_csv(STUDY/'instance_summary.csv')
methods=['full','no_graph','no_scenario','no_demo','hgnn','ppo']
def table(headers,rows):
    return '<table><thead><tr>'+''.join(f'<th>{html.escape(str(v))}</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table>'
rows=[]
for m in methods:
    runs=[r for r in d['runs'] if r['method']==m];ts=[t for t in traces if t['method']==m]
    rows.append([m,' / '.join(str(round(t['eta']*24)) for t in ts),f"{avg([t['eta'] for t in ts])*100:.2f}%",f"{avg([r['last50'] for r in runs])*100:.2f}%",' / '.join(str(r['updates']) for r in runs)])
results_table=table(['方法','各种子最终履约订单数 / 24','最终贪心均值','末50训练回合均值','PPO更新轮数'],rows)
label_table=table(['full种子','完成/失败的查询','可用新标签','接受的偏好优化步','标签抽取总次数','首次可用标签时已完成epoch'],[
    [r['seed'],f"{r['complete_labels']} / {r['failed_labels']}",r['usable_labels'],r['accepted_preference_steps'],r['label_reuses'],probes['runs'][i]['first_usable_label']['actually_completed_epochs']]
    for i,r in enumerate(d['runs'][:3])])
init_table=table(['种子','示范记录 / 不同状态','教师动作平均概率','初始化平均熵'],[
    [r['seed'],f"{r['demonstration_steps']} / {r['unique_demonstration_states']}",f"{100*r['teacher_probability']['mean']:.6f}%",f"{r['entropy']['mean']:.8f}"] for r in d['initialization']])
code=d['source_hash']
body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CS24 full 方法落后原因诊断</title>
<style>body{{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#172638;background:#f4f6f8;margin:0}}main{{max-width:1100px;margin:30px auto;padding:40px;background:white}}h1{{font-size:28px}}h2{{margin-top:34px;font-size:21px;border-bottom:1px solid #d5dfe6;padding-bottom:8px}}p{{margin:14px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}}th,td{{border:1px solid #d5dfe6;padding:9px;text-align:left}}th{{background:#edf3f8}}code{{background:#eef2f5;padding:2px 4px;overflow-wrap:anywhere}}.lead{{padding:20px;background:#eaf2fa;border-left:4px solid #2367a3}}.note{{color:#566879}}img{{width:100%;height:auto}}li{{margin:10px 0}}a{{color:#175ca0}}@media print{{body{{background:white}}main{{margin:0;padding:0}}h2,table{{break-inside:avoid}}}}</style><main>
<h1>CS24-R1.3-K1.5-r1：full 方法落后原因诊断</h1>
<p class="note">只读审查 · 数据采集：{html.escape(d['time'])} · 6方法 × 3种子 × 1,500完整epoch</p>
<div class="lead"><b>结论：</b>full 的落后同时存在于训练末段和最终贪心评测，不能归因于曲线绘制。证据支持“示范初始化高度确定化，叠加额外竞争分支和稀少、反复复用的情景偏好信号，导致不利的学习路径”。但不能把全部差距归因于某个单独机制或一处代码错误。发现明确的 epoch 日志字段错误，以及更新保护和随机数隔离方面的设计缺口；没有发现导致本轮得分无效的计数、终止、梯度断路或检查点错误。</div>
<h2>1. 最终结果与比较边界</h2>
<p>检查时全部18个作业已自然完成。总训练交互1,958,520，完整回合27,000。最终评测、统计和导出完成。本次没有启动、停止或修改训练，没有新增模拟器交互。</p>
{results_table}
<p>full − no_graph 的三个配对差分别是 −2、−1、−2 个订单，即 −8.33、−4.17、−8.33个百分点；均值 −6.94个百分点。full − no_scenario 则为 −1、+2、−3 个订单，方向不一致。full − no_demo 为 −2、0、−2 个订单。因此不能说情景学习在每个种子都造成退化，也不能说 full 被所有对照在所有种子上严格击败。</p>
<p>SPT教师在该例完成14/24（58.33%）；最佳规则完成15/24。CP-SAT全知离线参照为19/24，不能直接当作公开信息在线策略必达的目标。本研究只有一个实例、三个独立训练种子；1,500训练回合不是1,500个独立统计重复，不据此宣称普遍显著性。</p>
<p>当前使用等完整回合停止，<b>不存在“情景分支用掉20%预算，导致full少训练20%回合”</b>的问题。full的PPO更新次数88/91/102，no_graph为91/95/99；full种子3得到更多真实训练步和更新，仍然更差，更新总量不足不是统一解释。</p>
<h2>2. 示范初始化的确定化：证据最强的探索限制</h2>
{init_table}
<p>训练始终使用同一实例，教师SPT也是确定性的。2,000条示范实际上重复约34遍同一条59决策轨迹，再以学习率0.001训练10轮（约80个优化步）。示范得到的状态覆盖很窄，交叉熵却把教师动作推到接近100%的概率。进入PPO时，基础策略学习率降为0.0001，熵系数0.01；存在脱离教师路径缓慢的直接证据。</p>
<p>full种子1首个PPO更新的平均熵为0.000209，教师轨迹上的初始熵仅0.000074。no_demo前200回合日志熵约0.49–0.51，探索明显更充分，最终三个种子都达到17/24。full种子1最终遇到14个允许等待的状态，却从不等待，只完成15/24；no_graph对应种子等待7次，完成17/24。这是行为差异，不意味着“等待越多越好”。</p>
<p><b>不能单独用示范解释full与no_graph的差距。</b>逐参数检查确认：同一种子的full、no_graph、no_scenario初始化后所有公共参数逐位相同；没有教师、初始权重或示范数据接错的问题。示范确定化是共同限制，额外机制决定后续如何离开这一路径。</p>
<p class="note">代码：agent/training.py:158–180；configs/experiment.yaml:134–139；agent/rules.py:12–21。</p>
<h2>3. 情景机制：很少的新信息被重复优化</h2>
{label_table}
<p>full共537次查询：365次完成、172次未完成，只有18条可用标签（完成标签的4.93%）。198/236/388是优化步骤，不是独立成功反事实。标签总抽取次数199/372/1052，平均每条新标签被抽取约99.5/93.0/87.7次；这不是每条都等量使用，且抽取计数也包括尝试后可能回退的步骤。回放保留4个冻结版本，每8192真实步刷新，标签可影响数百个后续回合。</p>
<p>18条中15条只使用2个共享未来就被接受。公式 reliability=|mean|/(|mean|+SE+0.25) 是启发式强度分数，不是置信概率；两个未来都多完成1单即可得到0.8。“可靠性0.8”不能解释为有80%概率是真正改进。平局在最初两个未来都为零时即可提前停止，也限制了发现稀有差异的机会。这些行为符合现有预注册代码，不是新发现的计算符号错误。</p>
<p>情景分支评估的是“合成未来 + 冻结策略延续”，训练优化的是这个确定固定实例的真实完整回合。full的情景每次平均生成约8个未来订单，有些查询发生在真实最后到达之后仍生成未来。这符合公开信息约束，但其动作偏好不一定就是本固定实例的最佳动作；这里指出代理目标差异，没有使用隐藏未来去训练或评测新策略。</p>
<p><b>稀少标签不是full独有原因。</b>no_graph三个种子也总共只有18条可用标签，no_demo只有12条却更好。因此“加标签数量”不能作为已证实修复。full与no_scenario在首次偏好更新前的PPO日志完全一致（分别25、31、6次更新），之后才分化，支持情景学习改变学习路径，但也包含下述随机数消费的变化，不能把差距仅归到梯度方向。</p>
<p class="note">代码：agent/preference.py:108–138；agent/future.py:16–29；agent/learning.py:23–38；agent/training.py:210–222。</p>
<h2>4. 竞争分支：实现连通，但没有形成稳定增益</h2>
<p><code>no_graph</code>并非完全不使用图网络。它保留基础HGNN、候选特征和PPO，仅去掉候选相关的争用者注意力、门控与残差分数修正。full与no_graph差异应解释为“额外竞争分支的条件效果”。</p>
<p>在保存模型的私有副本上，检查争用者、修正MLP、归一化、delta和gate梯度，均非零；抽查单状态与批处理输出最大对数概率误差3.82×10⁻⁶，未发现分支断路或批索引串扰。</p>
<p>最终贪心原始轨迹有60/71/65个决策，full相对自身基础分数的贪心选择只改变1/0/0次。种子2和3在整个已记录轨迹上都不依靠残差改变贪心动作。另在537个历史查询状态上，最终full模型的基础分数与修正分数贪心选择相同。种子1第49步是明确例外：基础分数倾向订单19，修正后选择订单20；没有执行反事实分支，因此不能认定这一步有害。</p>
<p>这排除了“竞争分支完全没工作”，也不支持“推理阶段大量修正把动作改错”的解释。竞争分支反向传播进入共享编码器和候选表示；即便最终贪心动作几乎不变，其训练期间梯度、动作采样和状态访问路径仍会不同。<b>最终full关掉残差不等于从头训练no_graph。</b></p>
<p class="note">代码：configs/experiment.py:79–88；agent/model.py:19,24–30,68–77。</p>
<h2>5. 实现问题与诊断盲区</h2>
<p><b>已确认的日志错误：</b><code>scenario_labels.jsonl.epoch</code>和raw updates的epoch仍写入内部优化更新编号；在新协议下与“完整调度回合epoch”不一致。三个种子的首条可用标签写25/31/6，实际已完成414/520/96回合。分析须用real_steps映射episode_history。这不改变训练、停止条件、epochs.json或主曲线，但会把标签出现时刻误读几十到几百回合。代码位置：agent/training.py:222、254。</p>
<p><b>已确认的更新保护范围缺口：</b>PPO先完成全rollout KL≤0.03检查，再执行最多4次偏好更新；偏好每一步只在少量回放样本上相对该步之前检查KL≤0.01。结束后没有再对本轮真实rollout核验总KL，也没有重算日志kl、entropy、value_loss。故“图上PPO KL均小于0.03”只说明PPO阶段合规，不能证明最终保存策略的整轮变化小于0.03。当前记录不能回溯完整历史后置KL，<b>没有证据证明本轮已经越界</b>。代码位置：agent/ppo.py:50–63；agent/training.py:249–254；agent/learning.py:25–35。</p>
<p>一个明确标记为“额外离线探针”的检查，在三个最终检查点的私有副本上各执行一次现有偏好更新，均接受4步。种子3单步最大KL为0.000282，四步累计在回放池上为0.00303；固定历史查询面板上价值输出最大变化0.02825。种子2面板64个状态中2个贪心动作改变。它说明只监控单步、少量偏好状态会漏掉累计变化及共享编码器对critic的影响；不是历史更新重演，也未超过阈值，不能用它证明训练崩溃。</p>
<p><b>随机数隔离不足：</b>PPO小批量打乱与偏好回放采样共用ur。开启偏好学习会额外消费ur，使随后PPO批次排列变化。因此相同seed并不意味着full/no_scenario使用相同的后续PPO小批量顺序；增加配对比较噪声，不会让独立种子平均比较本身失效。代码位置：agent/training.py:57、249、253；agent/preference.py:137。</p>
<p><b>与正确性错误区分：</b>硬标签CE、重复回放、共享Adam与共享编码器、从2个未来开始停止、示范10轮，均是当前已接受的算法设置。它们有优化风险，但不能仅因full得分低就宣布实现错误。辅助权重0.1也不能理解为仅占参数变化的10%：两种损失分开做Adam更新，并受共享梯度裁剪影响。</p>
<h2>6. 已排除的故障与尚不能识别的原因</h2>
<p>18个完成凭证、检查点和原始资产校验通过；全部1500个epoch；终止正常；无丢失计数；模型/日志数值有限。25个最终学习策略/规则评测轨迹的奖励累加均等于履约率，资产哈希通过。1503条情景查询的配对未来哈希全部一致，1024条完整标签的均值、胜负方向、可靠性重算一致。未发现标签正负写反或给错挑战动作。full三个种子PPO整轮回滚均为0，更新没有因频繁整轮回退而停滞；价值损失下降不能推出策略已经最优。</p>
<p>没有逐次优化前后的完整检查点，也没有保存每次PPO/偏好梯度的夹角，因此不能确认每个退化点是梯度冲突、标签偏差、探索不足还是随机路径共同造成。只有一个实例和三个种子，不足以把某一机制的负效果推广到正式分布。</p>
<h2>7. 下一步建议（本次未执行）</h2>
<ol><li>保留本轮结果，先修正epoch/update字段及增加偏好前后联合KL、熵、价值漂移和唯一标签/重复利用统计；若追加全rollout回退，应作为算法变化重新登记，不能伪装成仅改日志。</li><li>未来独立诊断采用隔离的随机数流，逐步研究示范确定化、偏好回放时效、共享更新之间的影响。每次只改变一个因素并保留对照；不把full必须优于消融作为验收条件。</li><li>不根据本例结果更换教师、挑选最佳训练回合或修改固定测试实例。正式机制主张仍需在预注册的多实例试点上检验。</li></ol>
<h2>8. 证据与复核</h2>
<p>训练源码身份：<code>{code}</code>。诊断前后源码身份与18个原检查点哈希一致。本报告及脚本只写入本目录。</p>
<ul><li><a href="analysis.json">分析数值、初始化测量、18个输入哈希</a></li><li><a href="probes.json">批处理/梯度/私有副本更新探针</a></li><li><a href="final_trace_audit.json">最终轨迹与订单结果核对</a></li><li><a href="label_invariants.json">配对未来及标签公式复核</a></li><li><a href="../../../result/instance_epochs/CS24-R1.3-K1.5-r1/paper_assets/instance_epoch_diagnostics.png">最终优化诊断图</a></li></ul>
<p>复核脚本使用 <code>E:\\anaconda3\\envs\\python3.13\\python.exe -B -X utf8</code>，依次运行本目录的 <code>analyze_readonly.py</code>、<code>probe_readonly.py</code>、<code>audit_final_traces.py</code>。模拟器步数由拒绝计数器限制为0；模型探针仅修改临时内存副本。</p>
<img alt="完整六方法epoch收敛曲线" src="../../../result/instance_epochs/CS24-R1.3-K1.5-r1/paper_assets/instance_convergence_epoch.png">
</main></html>'''
(OUT/'REPORT.html').write_text(body,encoding='utf-8')
atomic_json(OUT/'manifest.json',dict(source_hash=code,inputs=d['inputs'],assets={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}))
print(OUT/'REPORT.html')
