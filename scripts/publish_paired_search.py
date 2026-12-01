"""Publish the paired posterior-return pilot, epoch curves, action evidence, and qualifying weights."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from _bootstrap import ROOT
import numpy as np
import torch

from agent.posterior_release import RELEASE,load_posterior
from audit_paired_search import audit,calibration_reference
from compare_paired_search import cases,inputs,instantiate,report
from configs.experiment import config,environment_config
from data.generator import load_instance_csv
from publish_price_comparison import all_learning_curves,confidence,export_curves,package
from result.paired_methods import check_roster
from result.provenance import runtime_info,training_files
from result.storage import atomic_json,digest,read_csv,run_lock,state_hash
from run_redesign_pilot import episode
from train_drl_epochs import ANCHOR,read,round_path
from train_paired_dispatch import OUT,PLAN

DEST = RELEASE.parent
LABELS = {"paired_ppo":"Paired posterior-return PPO","mean_return_ppo":"Mean-return PPO",
          "no_posterior_ppo":"PPO without extra posterior returns"}


def training_root(m):
    return OUT/"training"/m["id"]


def replay_retained_training_policy(m,seed):
    run = training_root(m)/f"seed{seed}"
    accepted = [r for r in read_csv(run/"updates.csv") if r["accepted"]=="True"]
    last = accepted[-1]
    batch = int(last["batch"])
    row = read(run/f"batches/{batch:04}.json")["rows"][-1]
    expected = [{} if t<0 else {"order":j,"machine":machine} for t,machine,j in row["actions"]]
    actor,_ = instantiate(m,seed)
    outcome,trace = episode(actor,"design",load_instance_csv(ANCHOR),environment_config(config()))
    if (state_hash(actor.state_dict())!=last["retained_sha"] or row["role"]!="greedy_after"
            or outcome["completed"]!=row["completed"] or [v["action"] for v in trace]!=expected):
        raise ValueError(f"The independent online policy differs from the retained trajectory: {m['id']}, seed {seed}")
    return dict(method=m["id"],seed=seed,retained_batch=batch,orders=outcome["orders"],
                completed=outcome["completed"],steps=outcome["steps"],trace_sha=outcome["trace_sha"])


def reproducible_sources(models,selection):
    files = {ROOT/p for m in models for p in read(training_root(m)/"freeze.json")["files"]}
    files.update(ROOT/p for p in selection["program"]["files"])
    files.update(ROOT/p for p in selection["program"]["common"]["files"])
    files.update(training_files())
    files.update(ROOT/p for p in ("configs/experiment.yaml","requirements.txt","scripts/_bootstrap.py",
                 "scripts/audit_paired_search.py","scripts/run_paired_search.py","scripts/verify_price_release.py",
                 "scripts/verify_paired_search.py","scripts/publish_paired_search.py","agent/posterior_release.py",
                 "scripts/publish_price_comparison.py","scripts/plot_drl_training_comparison.py","scripts/plot_paired_progress.py",
                 "scripts/train_price_family.py","scripts/run_price_comparison.py","scripts/dispatch_drl.py","scripts/train_main_drl.py",
                 "docs/drl-epoch-pilot/evidence/engineering/fixed_control_training_curves.zip",
                 "environment/offline_cpsat.py","environment/offline_replay.py","result/offline.py"))
    files.add(ANCHOR)
    entries = [(p,"sources/"+p.relative_to(ROOT).as_posix()) for p in sorted(files)]
    for m in models:
        for seed in (1,2,3):
            path = training_root(m)/f"seed{seed}"/"resource_final.json"
            entries.append((path,path.relative_to(OUT).as_posix()))
    return entries


def weights(m,plan,audits):
    spec = read(training_root(m)/"freeze.json")["spec"]
    with TemporaryDirectory(dir=DEST) as temporary:
        staged = Path(temporary)/"weights"
        staged.mkdir()
        entries = {}
        for s in plan["training_seeds"]:
            actor,_ = instantiate(m,s)
            tensors = actor.state_dict()
            file = staged/f"seed{s}.npz"
            np.savez_compressed(file,**{k:t.detach().cpu().numpy() for k,t in tensors.items()})
            entries[str(s)] = dict(sha256=digest(file),network_sha256=state_hash(tensors),
                    checkpoint_sha256=digest(training_root(m)/f"seed{s}/checkpoint_final.pt"))
        atomic_json(staged/"manifest.json",dict(format=1,method_id=m["id"],round=17,epoch=1500,
                    default_seed=1,plan=digest(PLAN),selection=digest(OUT/"selection.json"),spec=spec,weights=entries))
        shop = load_instance_csv(ANCHOR)
        for s in plan["training_seeds"]:
            result,_ = episode(load_posterior(s,staged),"design",shop,environment_config(config()))
            record = next(a for a in audits if (a["method"],a["seed"])==(m["id"],s))
            if result["completed"]!=record["retained_greedy_orders"]:
                raise ValueError("Deployed weights do not reproduce the selected training policy")
        if RELEASE.exists():
            if ({p.name:digest(p) for p in staged.iterdir()}!={p.name:digest(p) for p in RELEASE.iterdir()}):
                raise ValueError("Another numerical release already occupies the destination")
        else:
            staged.rename(RELEASE)


def write_report(plan,shops,outcome,audits):
    methods = {m["id"]:m for m in plan["methods"]}
    ranks,pairs,raw,epochs = [read_csv(DEST/name) for name in
                             ("ranking.csv","pairs.csv","seed_scores.csv","epochs.csv")]
    selected = outcome["selected"]
    chosen = selected or next(r["method"] for r in ranks if r["role"] in ("main","ablation"))
    best_external = next(r for r in ranks if r["role"] in ("rule","other"))
    comparison = {r["other"]:r for r in pairs if r["candidate"]==chosen}
    comp = comparison[best_external["method"]]
    reference = next(r for r in ranks if r["method"]==chosen)
    name = methods[chosen]["label"]
    ctr = methods[best_external["method"]]["label"]
    ci = 100*confidence(chosen,best_external["method"],shops,destination=DEST)
    verdict = (f"**{name}通过预设晋升条件，选为主方法。**" if selected else "**本轮三个候选均未达到预设晋升条件。**")
    lines = ["# 配对后验回报深度强化学习预实验","",verdict,"",
        f"{name}在 54 个独立固定车间上的平均履约率为 {100*float(reference['mean_eta']):.3f}%，"
        f"外部对照中均值最高的{ctr}为 {100*float(best_external['mean_eta']):.3f}%。差值 "
        f"{100*float(comp['mean_delta']):+.3f} 个百分点，逐例 {comp['wins']} 胜、{comp['ties']} 平、{comp['losses']} 负。"
        f"在 18 个工况内分层重抽算例 10,000 次，差值的 95% 自助区间为 [{ci[0]:+.3f}, {ci[1]:+.3f}] 个百分点，"
        "区间以本次训练出的三个种子策略为条件。","",
        "## 同一批车间上的 15 个独立方法","",
        "履约率先对每例的训练种子平均，再对算例等权。规则和规划器只需确定性运行一次。最后一列从"
        f"{name}的角度计数。第一名按精确分数判定。","",
        "| 方法 | 角色 | 平均履约率 | 单独 / 并列第一例数 | 配对胜 / 平 / 负 |",
        "|---|---|---:|---:|---:|"]
    if selected:
        descriptions = {
            "paired_ppo":"所选策略使用两组模拟未来的终局履约差及组间差异，由状态条件化的信任系数与动作层的分布回报共同决定派工。",
            "mean_return_ppo":"均值消融晋升为主方法。其部署策略使用两组共同未来的平均履约差，并由 PPO 学习动作偏好和对均值估计的信任程度。",
            "no_posterior_ppo":"移除新增后验回报的消融晋升为主方法。其部署策略结合原六单参考、公开产能特征与学得的动作偏好，节省了额外 16 个未来情景的终局模拟。"}
        lines[4:4] = [descriptions[selected],""]
    roles = dict(main="预设主方法",ablation="独立消融",rule="规则",other="其他")
    for r in ranks:
        mid = r["method"]
        pair = comparison.get(mid)
        count = "—" if pair is None else f"{pair['wins']} / {pair['ties']} / {pair['losses']}"
        lines.append(f"| {methods[mid]['label']} | {roles[r['role']]} | {100*float(r['mean_eta']):.3f}% | "
                     f"{r['sole_first']} / {r['tied_first']} | {count} |")
    by_case = {(r["method"],r["case"]):float(r["seed_mean_eta"]) for r in read_csv(DEST/"case_means.csv")}
    lines += ["","[逐例成绩](case_means.csv) · [所有候选的配对计数](pairs.csv) · [三个种子的原始履约数和计时](seed_scores.csv)","",
              f"按订单规模分解，每个规模包含 18 个车间。下表比较{name}与{ctr}。","",
              "| 订单数 | 候选履约率 | 对照履约率 | 差值（百分点） |","|---:|---:|---:|---:|"]
    for size in (24,48,96):
        ids = [r["case"] for r in shops if r["orders"]==size]
        a,b = [100*np.mean([by_case[mid,k] for k in ids]) for mid in (chosen,best_external["method"])]
        lines.append(f"| {size} | {a:.3f}% | {b:.3f}% | {a-b:+.3f} |")
    lines += ["","## 每个 epoch 的训练表现","",
        "每个散点是同一训练 epoch 在三个种子上的平均履约数。每个 epoch 都完成 CS24 上全部 24 单的结算。每 12 个点中有 8 个按 PPO 采样，"
              "其余四个来自分支探索、可行轨迹回放和更新前后的贪心排程。深色线平滑最近 80 次 PPO 采样，红色阶梯线显示实际保留策略在训练算例上的履约数。"
        "采样温度和随机探索概率随训练下降。","",
        "![各候选真实训练回合](training.png)","",
        "| 候选 | 初始化 → 保留策略的履约数，按种子 1、2、3 排列 | 保留权重所在 epoch | 前 / 后 100 个 PPO 回合履约率 | 更改的贪心动作 / 记录的训练状态 |",
        "|---|---|---|---:|---:|"]
    online_replays = read(DEST/"retained_policy_replays.json")
    for m in (m for m in methods.values() if m["role"] in ("main","ablation")):
        runs = sorted((a for a in audits if a["method"]==m["id"]),key=lambda a:a["seed"])
        endpoints,start,end = [],[],[]
        for a in runs:
            series = [r for r in epochs if r["method"]==m["id"] and int(r["seed"])==a["seed"]]
            before = next(int(r["completed"]) for r in series if r["role"]=="greedy_before")
            samples = [float(r["eta"]) for r in series if r["role"]=="on_policy_ppo"]
            endpoints.append(f"{before} → {a['retained_greedy_orders']}")
            start.extend(samples[:100])
            end.extend(samples[-100:])
        moves = sum(a["policy_change"]["changed_from_prefit"] for a in runs)
        size = sum(a["policy_change"]["visited_states"] for a in runs)
        retained_at = [str(r["retained_batch"]*plan["actor"]["episodes_per_batch"]) for r in online_replays if r["method"]==m["id"]]
        lines.append(f"| {m['label']} | {'，'.join(endpoints)} | {'、'.join(retained_at)} | "
                     f"{100*np.mean(start):.2f}% / {100*np.mean(end):.2f}% | {moves:,} / {size:,} |")
    held = [100*a["calibration_eta"] for a in audits if a["method"]==chosen]
    ref_mean = 100*read(DEST/"calibration_reference.json")["mean_eta"]
    updates = read_csv(DEST/"optimization.csv")
    entropy = ["{} {:.3f}".format(m["label"],np.mean([float(u["entropy"]) for u in updates
                if u["method"]==m["id"] and int(u["batch"])>117])) for m in methods.values()
               if m["role"] in ("main","ablation")]
    differing = [f'{a["method"]}/seed{a["seed"]}' for a in audits if not a["exact_calibration"]["same_final_policy"]]
    retention_note = ("按整数分数复核，九个作业的最终保留策略与按精确均值选择的策略一致。" if not differing else
        f"下列作业在数值相等的校准均值处出现浮点取舍：{'、'.join(differing)}。评估按冻结时的实际网络执行，逐例排名采用精确分数。")
    lines += ["","动作变化列在每个种子实际访问的决策状态上，比较预训练结束和最终保留网络的贪心选择。"
              "三个种子的状态集合分别计数。所有训练均在第 1,500 个完整 epoch 截止。九份保留网络都通过独立在线派工入口复现了选取时的整条 CS24 动作序列。"
              "审计另外逐动作回放固定、生成与校准轨迹，核对策略梯度使用的参考回报和每次更新前后的参数哈希。[保留网络回放](retained_policy_replays.json)",
              "",f"末八个更新批次的行为策略平均熵为{'、'.join(entropy)} 纳特。熵越高，随机派工仍越分散。"
              "训练曲线记录实际探索中的订单收益，独立车间排名则计算冻结网络逐步贪心派工的收益。",
              "",f"在选取检查点使用的 18 个校准车间上，{name}的三个保留策略分别达到 "
              f"{'、'.join(f'{v:.3f}%' for v in held)}，六单参考为 {ref_mean:.3f}%。{retention_note}报告开头的排序来自另行生成的 54 个车间。",
              "","[逐 epoch 记录](epochs.csv) · [优化诊断图](optimization.png) · [训练审计](training_audits.json)","",
              "![十种学习方法的三个种子训练曲线](all_learning_curves.png)","",
              "十种学习方法共有 45,000 个完整训练回合。图中使用共同的 100 个回合滑动窗口，阴影表示三个种子的范围。"
              "三个规则和两个规划器的履约表现见固定车间比较表。[全部学习曲线原始值](all_learning_curves.csv)","",
              "## 计算成本与适用范围","",
              "| 方法 | 单次决策平均耗时 | 逐车间 P95 的中位数 |","|---|---:|---:|"]
    for mid in dict.fromkeys((chosen,"six_arrival","legal_rollout","ppo","SPT")):
        data = [r for r in raw if r["method"]==mid]
        mean_ms = 1000*sum(float(r["decision_seconds"]) for r in data)/sum(int(r["steps"]) for r in data)
        p95 = float(np.median([float(r["p95_ms"]) for r in data]))
        lines.append(f"| {methods[mid]['label']} | {mean_ms:.3f} ms | {p95:.3f} ms |")
    lines += ["","推理计时来自本机并行评估时的墙钟时间，包含真实决策路径。下表的环境步是实际排程决策步。CPU 小时取各训练作业封存进程的操作系统计数，内存取三个进程中的最高工作集。","",
              "| 候选 | 固定算例环境步 | 生成与校准环境步 | 三种子 CPU 小时合计 | 单进程峰值 GiB |","|---|---:|---:|---:|---:|"]
    for m in (m for m in methods.values() if m["role"] in ("main","ablation")):
        a = [row for row in audits if row["method"]==m["id"]]
        costs = [read(training_root(m)/f"seed{s}/resource_final.json") for s in plan["training_seeds"]]
        hours = sum(r["cpu_seconds"] for r in costs)/3600
        peak = max(r["peak_working_set_bytes"] for r in costs)/2**30
        lines.append(f"| {m['label']} | {sum(r['steps'] for r in a):,} | {sum(r['auxiliary_steps'] for r in a):,} | {hours:.2f} | {peak:.2f} |")
    lines += ["","三个候选各有三个独立训练种子，"
              "每个作业除 1,500 个固定算例 epoch 外，还有 750 次语料初始化更新、1,000 次在线优化和单列的辅助车间。"
              "完整模型额外计算 16 个后验情景。它与六单规划器的成绩差同时包含模拟预算和神经策略的作用。"
              "完整方法与均值消融具有相同的情景预算，可在同轮内考察组间不确定性项。", "",
              "这一轮使用新的 54 个评估车间和事先冻结的模型。预实验经过多轮开发，晋升也使用这一面板。"
              "本轮证据涵盖平均履约率差、逐例胜负及计算代价。对更大正式面板、不同车间布局和未知到达分布的结论需要新的独立数据。",
              "","[评测协议与复算命令](protocol.md) · [原始算例、评测动作和训练批次](evidence.zip) · [机器可读判定](verdict.json) · [第一轮负结果](../price-comparison/REPORT.md)"]
    xml = DEST/"regression.xml"
    if xml.is_file():
        suite = ElementTree.parse(xml).getroot().find("testsuite")
        if suite is None or int(suite.get("failures","0"))+int(suite.get("errors","0")):
            raise ValueError("The regression suite failed")
        lines += ["",f"全仓回归通过 {suite.get('tests')} 项，耗时 {float(suite.get('time')):.1f} 秒。[测试记录](regression.xml)"]
    if selected:
        lines += ["","","## 使用已选策略","","默认种子为 1。三个种子均可独立部署。[数值权重清单](weights/manifest.json)","",
                  "```powershell",r"$py = 'E:\anaconda3\envs\python3.13\python.exe'",
                  "& $py scripts/dispatch_drl.py data/instances/fixed2/cases/CS24-R1.3-K1.5-r1.csv --seed 1",
                  "& $py scripts/train_main_drl.py --seed 1","& $py scripts/verify_paired_search.py --replay --jobs 3","```"]
    (DEST/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def publish():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outcome = report()
    plan,selection = inputs()
    shops = cases(plan)
    models = [m for m in check_roster(plan) if m["role"] in ("main","ablation")]
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ("ranking.csv","pairs.csv","case_means.csv","seed_scores.csv","verdict.json"):
        shutil.copyfile(OUT/"report"/name,DEST/name)
    shutil.copyfile(round_path(15)/"freeze.json",DEST/"shared_training_inputs.json")
    regression = next((p for p in (OUT/"regression_final.xml",OUT/"regression.xml") if p.is_file()),None)
    if regression is not None:
        shutil.copyfile(regression,DEST/"regression.xml")
    audits = export_curves(models,destination=DEST,labels=LABELS,audit_fn=audit,model_root=training_root)
    atomic_json(DEST/"retained_policy_replays.json",[replay_retained_training_policy(m,s) for m in models
                for s in plan["training_seeds"]])
    atomic_json(DEST/"calibration_reference.json",calibration_reference())
    all_learning_curves(plan,destination=DEST,candidate_labels=LABELS)
    if outcome["selected"]:
        weights(next(m for m in models if m["id"]==outcome["selected"]),plan,audits)
    package(plan,shops,models,study=OUT,destination=DEST,model_root=training_root,
            extra_files=reproducible_sources(models,selection))
    write_report(plan,shops,outcome,audits)
    files = {p.name:digest(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name!="manifest.json"}
    atomic_json(DEST/"manifest.json",dict(outcome=outcome,files=files,runtime=runtime_info(),
                weights=digest(RELEASE/"manifest.json") if outcome["passed"] else None))
    print(json.dumps(outcome,ensure_ascii=False),flush=True)


if __name__=="__main__":
    with run_lock(OUT/"publication"):
        publish()
