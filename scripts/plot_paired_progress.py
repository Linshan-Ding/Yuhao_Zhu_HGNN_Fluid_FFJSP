"""Plot the committed prefix of every posterior-return training seed on its true epoch axis."""
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from _bootstrap import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from result.storage import read_csv
from train_drl_epochs import read

STUDY = ROOT/"result/paired_search_comparison"
PANELS = {"paired_ppo":"Paired posterior-return PPO","mean_return_ppo":"Mean-return PPO",
          "no_posterior_ppo":"PPO without extra posterior returns"}
COLORS = ("#176a8a","#ba5427","#70458e")


def committed_rows(run):
    if not (run/"progress.json").is_file():
        return []
    progress = read(run/"progress.json")
    if (run/"complete.json").is_file():
        rows = read_csv(run/"epochs.csv")
        expected = read(run/"complete.json")["epoch"]
    else:
        rows = [r for batch in range(1,progress["batch"]+1)
                for r in read(run/f"batches/{batch:04}.json")["rows"]]
        expected = progress["epoch"]
    if ([int(r["epoch"]) for r in rows]!=list(range(1,len(rows)+1)) or len(rows)!=expected
            or any(int(r["orders"])!=24 or not 0<=int(r["completed"])<=24 for r in rows)):
        raise ValueError(f"Invalid committed epoch series: {run}")
    return rows


def main():
    fig,axes = plt.subplots(3,1,figsize=(9.1,7.2),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("CS24 training progress",x=.06,ha="left",fontweight="bold")
    counts = []
    for (method,label),ax in zip(PANELS.items(),axes,strict=True):
        for seed,color in enumerate(COLORS,1):
            rows = committed_rows(STUDY/"training"/method/f"seed{seed}")
            counts.append(len(rows))
            if not rows:
                continue
            x = np.array([int(r["epoch"]) for r in rows])
            y = np.array([int(r["completed"]) for r in rows])
            ax.scatter(x,y,s=4,alpha=.09,color=color,edgecolors="none")
            sample = np.array([r["role"]=="on_policy_ppo" for r in rows])
            if sample.sum()>=80:
                moving = np.convolve(y[sample],np.full(80,1/80),"valid")
                ax.plot(x[sample][79:],moving,color=color,lw=1.6,label=f"Seed {seed}  ({len(rows):,})")
            else:
                ax.plot([],[],color=color,label=f"Seed {seed}  ({len(rows):,})")
        ax.set_title(label,loc="left",fontweight="bold",fontsize=11)
        ax.set_ylabel("On-time orders / 24")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left",ncol=3,fontsize=8,frameon=False)
    axes[-1].set_xlabel("Complete training epoch")
    axes[-1].set_xlim(1,1500)
    axes[-1].set_xticks([1,250,500,750,1000,1250,1500])
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=155)
    plt.close(fig)
    dest = STUDY/"progress/epochs.png"
    dest.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=dest.parent,delete=False,suffix=".png") as tmp:
        tmp.write(buf.getvalue())
        temp = Path(tmp.name)
    try:
        os.replace(temp,dest)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{sum(counts):,} committed epochs: {dest}",flush=True)


if __name__=="__main__":
    main()
