"""Publish the paired pilot, physical epoch curves and a numerical release for a qualifying DRL model."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile

from _bootstrap import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from agent.deployment import DEFAULT_RELEASE, load_deployed
from audit_price_training import audit
from compare_price_family import OUT, PLAN, fingerprint, frozen_inputs, instantiate, panel, report, training_root
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from result.paired_methods import check_roster, seeds_for
from result.provenance import runtime_info
from result.storage import atomic_json, digest, read_csv, run_lock, state_hash, write_csv
import run_redesign_pilot as old
from plot_drl_training_comparison import read_controls
from train_drl_epochs import read

DEST = ROOT/"docs/price-comparison"
SHORT = {"capacity_ppo":"状态依赖价格与动作修正","fixed_mix_ppo":"固定价格组合","price_only_ppo":"仅学习产能价格"}
ENGLISH = {"capacity_ppo":"Capacity-price actor–critic","fixed_mix_ppo":"Fixed price mixture","price_only_ppo":"Learned prices only"}
COLORS = ("#186a85","#ba5a26","#63458f")


def export_curves(methods, *, destination=DEST, labels=ENGLISH, audit_fn=audit, model_root=training_root):
    epochs, updates, audits = [], [], []
    for m in methods:
        for seed in (1,2,3):
            audits.append(audit_fn(m,seed))
            run = model_root(m)/f"seed{seed}"
            for file,target in (("epochs.csv",epochs),("updates.csv",updates)):
                target.extend(dict(method=m["id"],seed=seed,**r) for r in read_csv(run/file))
    write_csv(destination/"epochs.csv",epochs)
    write_csv(destination/"optimization.csv",updates)
    atomic_json(destination/"training_audits.json",audits)
    with plt.rc_context({"font.size":10,"axes.spines.top":False,"axes.spines.right":False}):
        fig,axes=plt.subplots(3,1,figsize=(9.1,7.4),sharex=True,sharey=True,layout="constrained")
        diagnostic,diagnostics=plt.subplots(3,1,figsize=(9.1,7.1),sharex=True,layout="constrained")
        for m,ax,col in zip(methods,axes,COLORS,strict=True):
            mid = m["id"]
            series=[[r for r in epochs if r["method"]==mid and r["seed"]==s] for s in (1,2,3)]
            values=np.array([[int(r["completed"]) for r in rr] for rr in series])
            x=np.arange(1,values.shape[1]+1)
            ax.scatter(x,values.mean(0),s=4,alpha=.24,color=col,edgecolors="none",label="Every settled epoch, seed mean")
            sample=np.array([r["role"]=="on_policy_ppo" for r in series[0]])
            window=80
            ax.plot(x[sample][window-1:],np.convolve(values[:,sample].mean(0),np.ones(window)/window,"valid"),
                    lw=1.8,color="#173548",label="80 sampled PPO episodes, moving mean")
            ur=[[r for r in updates if r["method"]==mid and r["seed"]==s] for s in (1,2,3)]
            ux=np.array([int(r["epoch"]) for r in ur[0]])
            greedy=np.array([[int(r["incumbent_orders"]) for r in rr] for rr in ur])
            ax.step(ux,greedy.mean(0),where="post",color="#b74038",lw=1.65,label="Retained greedy policy, seed mean")
            ax.set_title(labels[mid],loc="left",fontsize=11,fontweight="bold")
            ax.set_ylabel("On-time orders (of 24)")
            ax.grid(axis="y",alpha=.17)
            for diag,metric in zip(diagnostics,("entropy","gradient_norm","accepted_policies"),strict=True):
                data=np.array([[float(r[metric]) for r in rr] for rr in ur])
                style="steps-post" if metric=="accepted_policies" else "default"
                diag.plot(ux,data.mean(0),lw=1.4,color=col,label=labels[mid],drawstyle=style)
        axes[0].legend(loc="lower center",ncol=3,fontsize=8,frameon=False,bbox_to_anchor=(.5,1.15))
        axes[-1].set_xlabel("Complete training epoch")
        axes[-1].set_xlim(1,1500)
        axes[-1].set_xticks((1,250,500,750,1000,1250,1500))
        for ax,label in zip(diagnostics,("Policy entropy","Gradient norm","Retained updates"),strict=True):
            ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.17)
        diagnostics[0].legend(loc="lower center",ncol=3,fontsize=8.5,frameon=False,bbox_to_anchor=(.5,1.01))
        diagnostics[-1].set_xlabel("Complete training epoch")
        diagnostics[-1].set_xlim(1,1500)
        diagnostics[-1].set_xticks((1,250,500,750,1000,1250,1500))
        for figure,name in ((fig,"training"),(diagnostic,"optimization")):
            figure.savefig(destination/f"{name}.png",dpi=165)
            figure.savefig(destination/f"{name}.svg")
            plt.close(figure)
    return audits


def confidence(mid,other,cases,*,destination=DEST):
    values={(r["method"],r["case"]):float(r["seed_mean_eta"]) for r in read_csv(destination/"case_means.csv")}
    d=np.array([values[mid,r["case"]]-values[other,r["case"]] for r in cases]).reshape(18,3)
    rng=np.random.default_rng(29112026)
    draws=rng.integers(0,3,(10000,18,3))
    return np.quantile(d[np.arange(18)[None,:,None],draws].mean((1,2)),(.025,.975))


def all_learning_curves(plan,*,destination=DEST,candidate_labels=ENGLISH):
    archive=ROOT/"docs/drl-epoch-pilot/evidence/engineering/fixed_control_training_curves.zip"
    histories,sources=read_controls(archive)
    candidates=read_csv(destination/"epochs.csv")
    methods=[m for m in plan["methods"] if len(seeds_for(m,plan))==3]
    labels=dict(candidate_labels,dqn="DQN",ddqn="Double DQN",a2c="A2C",ppo="PPO",hgnn="HGNN",
                dual_attention="Dual attention",full="Original full HGNN")
    rows=[]
    fig,axes=plt.subplots(5,2,figsize=(10,10.5),sharex=True,sharey=True,layout="constrained")
    for m,ax in zip(methods,axes.flat,strict=True):
        mid=m["id"]
        curves=[]
        for seed in plan["training_seeds"]:
            if m["policy"]=="fixed":
                source=sources[mid,seed]
                trained=fingerprint(m,seed)
                if source["final_checkpoint"]!=trained["checkpoint"] or source["completion_receipt"]!=trained["completion"]:
                    raise ValueError("A control curve belongs to a different trained method")
                values=histories[mid,seed]
            else:
                values=[int(r["completed"]) for r in candidates if r["method"]==mid and int(r["seed"])==seed]
            if len(values)!=1500:
                raise ValueError("Missing settled training epoch")
            rows.extend(dict(method=mid,seed=seed,epoch=i,on_time=value,orders=24)
                        for i,value in enumerate(values,1))
            curves.append(values)
        values=100*np.asarray(curves)/24
        rolling=np.stack([np.convolve(seed,np.ones(100)/100,"valid") for seed in values])
        x=np.arange(1,1501)
        ax.scatter(x,values.mean(0),s=2.6,alpha=.16,color="#475766",edgecolors="none")
        ax.fill_between(x[99:],rolling.min(0),rolling.max(0),alpha=.17,color="#307996")
        ax.plot(x[99:],rolling.mean(0),color="#166781",lw=1.6)
        ax.set_title(labels[mid],loc="left",fontsize=11)
        ax.set_xlim(1,1500)
        ax.set_xticks((1,300,600,900,1200,1500))
        ax.grid(axis="y",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("Complete training epoch")
    fig.supylabel("On-time orders (%)")
    fig.savefig(destination/"all_learning_curves.png",dpi=160)
    fig.savefig(destination/"all_learning_curves.svg")
    plt.close(fig)
    write_csv(destination/"all_learning_curves.csv",rows)


def stage_weights(m,plan,cases,folder):
    folder.mkdir(parents=True,exist_ok=True)
    root=training_root(m)
    spec=read(root/"freeze.json")["spec"]
    weights={}
    for seed in plan["training_seeds"]:
        model,_=instantiate(m,seed)
        tensors=model.state_dict()
        file=folder/f"seed{seed}.npz"
        np.savez_compressed(file,**{k:v.detach().cpu().numpy() for k,v in tensors.items()})
        weights[str(seed)]=dict(sha256=digest(file),network_sha256=state_hash(tensors),
                                checkpoint_sha256=digest(root/f"seed{seed}/checkpoint_final.pt"))
    atomic_json(folder/"manifest.json",dict(format=1,round=15,spec=spec,epoch=1500,default_seed=1,
        method_id=m["id"],weights=weights,selection=digest(OUT/"selection.json"),plan=digest(PLAN)))
    cfg=environment_config(config())
    for seed in (1,2,3):
        model=load_deployed(seed,folder)
        expected={r["case"]:r for r in read(OUT/"eval"/m["id"]/f"seed{seed}/scores.json")}
        for i in (0,27,53):
            row=cases[i]
            shop=load_instance_csv(OUT/"panel"/row["file"],tier="price-confirm",instance_id=row["case"])
            actual,_=old.episode(model,"design",shop,cfg)
            if actual["trace_sha"]!=expected[row["case"]]["trace_sha"]:
                raise ValueError("Released numerical network does not reproduce the sealed actions")


def publish_weights(m,plan,cases):
    with TemporaryDirectory(dir=DEFAULT_RELEASE.parent) as temp:
        staged=Path(temp)/"weights"
        stage_weights(m,plan,cases,staged)
        if DEFAULT_RELEASE.exists():
            previous=read(DEFAULT_RELEASE/"manifest.json")
            current=read(staged/"manifest.json")
            if previous!=current:
                raise ValueError("The deployment directory already contains a different sealed release")
            for s in plan["training_seeds"]:
                load_deployed(s,DEFAULT_RELEASE)
        else:
            os.replace(staged,DEFAULT_RELEASE)
    freeze=ROOT/"docs/drl-epoch-pilot/freezes/r15.json"
    freeze.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/"result/drl_epoch_pilot/rounds/r15/freeze.json",freeze)


def package(plan,cases,models,*,study=OUT,destination=DEST,model_root=training_root,extra_files=()):
    files=[(study/"selection.json","selection.json"),(study/"panel/manifest.json","panel/manifest.json")]
    files.extend(extra_files)
    recovery=study/"logs/verified_resume.json"
    if recovery.is_file():
        files.append((recovery,"recovery/price_only_seed3.json"))
    files.extend((study/"panel"/r["file"],"panel/"+r["file"]) for r in cases)
    for m in plan["methods"]:
        for s in seeds_for(m,plan):
            sub=Path("eval")/m["id"]/f"seed{s}"
            files.extend((study/sub/f,(sub/f).as_posix()) for f in ("complete.json","scores.json","traces.json"))
    for m in models:
        root=model_root(m)
        files.append((root/"freeze.json",f'training/{m["id"]}/freeze.json'))
        for s in (1,2,3):
            run=root/f"seed{s}"
            sub=f'training/{m["id"]}/seed{s}'
            files.extend((run/f,f"{sub}/{f}") for f in ("complete.json","epochs.csv","updates.csv","training_population.json"))
            files.extend((p,f"{sub}/batches/{p.name}") for p in sorted((run/"batches").glob("*.json")))
    with ZipFile(destination/"evidence.zip","w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for file,name in files:
            z.write(file,name)
    with ZipFile(destination/"evidence.zip") as z:
        if len(z.namelist())!=len(files) or z.testzip():
            raise ValueError("Incomplete portable scheduling evidence")


def write_report(plan,cases,outcome,audits):
    methods={m["id"]:m for m in plan["methods"]}
    ranks=read_csv(DEST/"ranking.csv")
    effects=read_csv(DEST/"pairs.csv")
    reference=next(r for r in ranks if r["role"] in ("rule","other"))
    selected=outcome["selected"]
    shown=selected or next(r["method"] for r in ranks if r["role"] in ("main","ablation"))
    pair=next(r for r in effects if r["candidate"]==shown and r["other"]==reference["method"])
    chosen=next(r for r in ranks if r["method"]==shown)
    label=methods[shown]["label"]
    policies=sum(len(seeds_for(m,plan)) for m in methods.values())
    lo,hi=100*confidence(shown,reference["method"],cases)
    line=(f"**本轮选定{label}作为主方法。**" if selected else "**本轮没有候选同时通过所有外部对照。**")
    lines=["# 产能价格深度强化学习预实验","",line,
           f"在共同的 54 个固定车间，{label}的等权平均履约率为 {100*float(chosen['mean_eta']):.3f}%。"
           f"外部均值最高的{methods[reference['method']]['label']}为 {100*float(reference['mean_eta']):.3f}%。"
           f"两者相差 {100*float(pair['mean_delta']):+.3f} 个百分点，逐例 {pair['wins']} 胜、{pair['ties']} 平、{pair['losses']} 负。"
           f"条件于这三个训练种子，在 18 个工况内分别重抽车间 10,000 次，差值的 95% 自助区间为 [{lo:+.3f}, {hi:+.3f}] 个百分点。",
           "","## 15 个独立方法在同一面板的表现","",
           f"共执行 {policies*len(cases):,} 次完整排程，{policies*sum(c['orders'] for c in cases):,} 个订单全部结算。"
           f"统计单元为 {len(cases)} 个不同车间。最右列以{label}为参照。规则和规划器每例运行一次。学习方法先在每例内对三个训练种子取均值。并列以整数履约分数精确判定。",
           "","| 方法 | 角色 | 平均履约率 | 单独 / 并列第一的算例数 | 参照方法的胜 / 平 / 负 |","|---|---|---:|---:|---:|"]
    roles={"main":"原主方法","ablation":"独立消融","rule":"规则","other":"其他方法"}
    for r in ranks:
        mid=r["method"]
        e=next((e for e in effects if e["candidate"]==shown and e["other"]==mid),None)
        wtl=f'{e["wins"]} / {e["ties"]} / {e["losses"]}' if e else "—"
        lines.append(f'| {methods[mid]["label"]} | {roles[r["role"]]} | {100*float(r["mean_eta"]):.3f}% | {r["sole_first"]} / {r["tied_first"]} | {wtl} |')
    interpretation={
        "capacity_ppo":"被选策略同时学习随车间状态变化的产能估值权重和各合法动作的收益修正。",
        "fixed_mix_ppo":"被选策略固定物理前瞻分数的组合权重，再用注意力网络学习各合法动作对整单履约的长期收益修正。",
        "price_only_ppo":"被选策略用深度网络按当前车间状态输出九种可行前瞻估值的混合权重，直接用整单终局收益优化这些权重。策略移除了额外的动作修正分支。"
    }
    lines+=["","[逐例的种子均值](case_means.csv) · [全部候选的逐对比较](pairs.csv) · [原始种子成绩](seed_scores.csv)",
            "","## 学习过程","",
            interpretation[selected] if selected else "三个候选共享合法动作表示、状态价值学习及配对策略梯度。",
            "三种策略都在每次派工前处理可变长度的合法动作集合。训练时在同一生成车间分别执行采样策略和可行参考策略，两次排程的准时履约数之差进入策略梯度。",
            "",
            "三个候选分别从初始化开始训练。每个种子执行 1,500 个完整的 24 单排程，每 12 个 epoch 执行一次在线更新阶段。"
            "每块包含 8 次按 PPO 行为策略采样、1 次分支探索、1 次可行轨迹回放和更新前后各 1 次贪心排程。"
            "图中每个散点对应一个完整 epoch 在三个种子上的平均履约数，深色线给出最近 80 次 PPO 采样的移动均值。"
            "采样温度从 0.85 降至 0.50，均匀探索概率从 6.5% 降至 1.5%，所以采样曲线同时反映参数更新与探索减少。"
            "红色阶梯线给出训练规则实际保留的贪心策略在 CS24 上的成绩。","",
            "![各候选在固定 CS24 的训练曲线](training.png)","",
            "| 候选 | CS24 初始化 → 最终保留履约数，三个种子依次列出 | PPO 采样前 100 → 后 100 回合的平均履约率 | 固定算例环境步 | 生成与校准环境步 |",
            "|---|---|---:|---:|---:|"]
    for m in methods.values():
        if m["role"] in ("main","ablation"):
            rows=sorted((r for r in audits if r["method"]==m["id"]),key=lambda r:r["seed"])
            changes,early,late=[],[],[]
            for r in rows:
                history=read_csv(training_root(m)/f'seed{r["seed"]}/epochs.csv')
                start=next(h for h in history if h["role"]=="greedy_before")
                changes.append(f'{start["completed"]} → {r["retained_greedy_orders"]}')
                observed=[float(h["eta"]) for h in history if h["role"]=="on_policy_ppo"]
                early.extend(observed[:100])
                late.extend(observed[-100:])
            lines.append(f'| {SHORT[m["id"]]} | {"，".join(changes)} | {100*np.mean(early):.2f}% → {100*np.mean(late):.2f}% | {sum(r["steps"] for r in rows):,} | {sum(r["auxiliary_steps"] for r in rows):,} |')
    lines+=["","共逐动作复核 13,500 个固定算例训练回合，324,000 个订单全部结算。"
            "每个种子还有 750 次语料预训练更新与 1,000 次在线优化。辅助训练和推理计算成本因方法而异。"
            "[逐 epoch 原始值](epochs.csv) · [优化诊断图](optimization.png) · [优化日志](optimization.csv)",
            "","十个学习方法合计有 45,000 个真实的训练回合。下图使用相同的 100 个完整回合移动窗口，细点为每个 epoch 的三个种子均值，阴影为三个种子各自移动均值的范围。"
            "训练曲线包含各方法自身的采样或回放，跨车间性能比较使用上表的固定策略评估。三种规则与两种规划器直接派工，成绩列在固定车间对照表中。",
            "","![十种学习方法的训练曲线](all_learning_curves.png)","",
            "[十种学习方法的逐种子训练数据](all_learning_curves.csv)",
            "","## 如何解读","",
            "CS24 曲线衡量同一个训练车间上的策略改进。54 个评估车间衡量跨实例派工能力，涵盖三档订单规模、三档负荷和两档交期。"
            "本报告的排序适用于这套生成分布、这批固定车间及三个训练种子。名单在评估面板生成前固定，候选晋升使用了该面板的结果。"
            "这些结果属于预实验，新方法在更大正式算例集上的表现仍有待检验。",
            "","[比较协议与复算命令](protocol.md) · [算例、逐步动作与训练记录](evidence.zip) · [机器可读判定](verdict.json)"]
    regression=OUT/"regression_final.xml"
    if regression.is_file():
        suite=ElementTree.parse(regression).find(".//testsuite")
        if suite is not None and all(int(suite.get(k,"0"))==0 for k in ("failures","errors","skipped")):
            shutil.copyfile(regression,DEST/"regression.xml")
            lines+=["","## 工程核验","",
                    f"全仓回归 {suite.get('tests')} 项通过，耗时 {float(suite.get('time')):.1f} 秒。"
                    "回归中复现的派发竞态已修复。调度器会在启动工作进程前检查恢复副本配置。[测试记录](regression.xml)"]
    recovery=OUT/"logs/verified_resume.json"
    if recovery.is_file():
        resumed=read(recovery)
        if resumed["end_learner_sha256"]!=resumed["resumed_behavior_sha256"]:
            raise ValueError("Resumed behavior differs from the durable model")
        lines+=["","仅学习产能价格的种子 3 在第 720 个完整回合后保存并退出，新进程从第 721 回合继续。"
                "首个恢复批次使用的策略参数与保存时的学习器参数逐字节一致。恢复前后的计数和权重哈希收录在证据包中。"]
    if selected:
        lines+=["","## 运行已选主方法","",
                "发布保留三个独立种子的数值权重。下例使用预设的种子 1。表格使用三个种子的等权均值。"
                "[部署权重清单](../drl-epoch-pilot/weights/manifest.json)","",
                "```powershell",r"$py = 'E:\anaconda3\envs\python3.13\python.exe'",
                "& $py scripts/dispatch_drl.py data/instances/fixed2/cases/CS24-R1.3-K1.5-r1.csv --seed 1",
                "& $py scripts/train_main_drl.py --seed 1","& $py scripts/verify_price_release.py --replay","```"]
    (DEST/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def publish():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outcome=report()
    plan,_=frozen_inputs()
    cases=panel(plan)
    models=[m for m in check_roster(plan) if m["role"] in ("main","ablation")]
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ("seed_scores.csv","case_means.csv","ranking.csv","pairs.csv","verdict.json"):
        shutil.copyfile(OUT/"report"/name,DEST/name)
    audits=export_curves(models)
    all_learning_curves(plan)
    if outcome["passed"]:
        publish_weights(next(m for m in models if m["id"]==outcome["selected"]),plan,cases)
    package(plan,cases,models)
    write_report(plan,cases,outcome,audits)
    files={p.name:digest(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name!="manifest.json"}
    atomic_json(DEST/"manifest.json",dict(outcome=outcome,files=files,runtime=runtime_info(),
                weights=digest(DEFAULT_RELEASE/"manifest.json") if outcome["passed"] else None))
    print(json.dumps(outcome,ensure_ascii=False),flush=True)


if __name__=="__main__":
    with run_lock(OUT/"publication"):
        publish()
