"""Equal-case inference and paper assets for a fixed, preselected primary policy."""

from collections import defaultdict
from fractions import Fraction
from math import lcm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from paper_study.design import read
from paper_study.evaluation import episode_record, freeze_models, latency, panel_rows, references, shop_for
from paper_study.training import check_model
from replay_paired_trajectories import replay_episode
from configs.experiment import config, environment_config
from result.acceptance import verify_files
from result.storage import atomic_json, digest, read_csv, run_lock, write_csv

TABLES = (
    "ranking",
    "paired_effects",
    "case_means",
    "conditions",
    "seed_scores",
    "training_epochs",
    "optimization",
    "training_costs",
    "latency_samples",
    "latency",
    "offline_gaps",
)
FIGURES = ("ranking", "training", "optimization")


def rank_panel(study, cases, scores, draws, rng_seed):
    """Validate the complete matrix, preserving exact ties between three-seed and deterministic means."""
    by_id = {c["case"]: c for c in cases}
    values = {}
    for row in scores:
        mid, case, seed = row["method"], row["case"], row["seed"]
        key = mid, case, seed
        n, hit = row["orders"], row["completed"]
        if (
            case not in by_id
            or mid not in study.methods
            or seed not in study.policy_seeds(mid)
            or key in values
            or type(hit) is not int
            or n != by_id[case]["orders"]
            or not 0 <= hit <= n
        ):
            raise ValueError(f"Invalid, duplicated or foreign evaluation {key}")
        values[key] = Fraction(hit, n)
    if len(values) != len(cases) * len(study.evaluation_jobs()) or len(by_id) != len(cases):
        raise ValueError("Incomplete or duplicate formal matrix")
    means = {
        (m, c): sum(values[m, c, s] for s in study.policy_seeds(m)) / len(study.policy_seeds(m))
        for m in study.methods
        for c in by_id
    }
    main = study.settings["main"]
    ranking, effects, case_means, conditions = [], [], [], []
    for tier in dict.fromkeys(c["tier"] for c in cases):
        tier_rows = [c for c in cases if c["tier"] == tier]
        ids = [c["case"] for c in tier_rows]
        groups = defaultdict(list)
        for i, c in enumerate(tier_rows):
            groups[c["cell"]].append(i)
        rng = np.random.default_rng(rng_seed)
        indices = np.concatenate([rng.choice(g, size=(draws, len(g))) for g in groups.values()], axis=1)
        ranks = []
        for m in study.methods:
            x = [means[m, c] for c in ids]
            mu = sum(x) / len(x)
            seed_means = [
                float(sum(values[m, c, s] for c in ids) / len(ids)) for s in study.policy_seeds(m)
            ]
            ranks.append(
                dict(
                    tier=tier,
                    method=m,
                    role=study.methods[m]["role"],
                    cases=len(ids),
                    seeds=len(seed_means),
                    exact=str(mu),
                    mean_eta=float(mu),
                    seed_sd=float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else None,
                )
            )
            case_means.extend(
                dict(tier=tier, case=c, method=m, exact=str(means[m, c]), mean_eta=float(means[m, c]))
                for c in ids
            )
            for factor in ("orders", "stages", "rho", "due", "cell"):
                for level in sorted({c[factor] for c in tier_rows}):
                    subset = [means[m, c["case"]] for c in tier_rows if c[factor] == level]
                    conditions.append(
                        dict(
                            tier=tier,
                            method=m,
                            factor=factor,
                            level=level,
                            cases=len(subset),
                            mean_eta=float(sum(subset) / len(subset)),
                        )
                    )
            if m == main:
                continue
            ds = [means[main, c] - means[m, c] for c in ids]
            delta = np.array([float(d) for d in ds])
            ci = np.quantile(delta[indices].mean(1), (0.025, 0.975))
            wins, losses = sum(d > 0 for d in ds), sum(d < 0 for d in ds)
            exact = sum(ds) / len(ds)
            # Rank absolute differences as exact multiples of a common integer unit.
            scale = lcm(*(v.denominator for v in ds))
            p = (
                float(wilcoxon([int(v * scale) for v in ds], method="approx").pvalue)
                if wins + losses
                else 1.0
            )
            effects.append(
                dict(
                    tier=tier,
                    main=main,
                    other=m,
                    cases=len(ds),
                    delta=float(exact),
                    exact=str(exact),
                    ci_low=float(ci[0]),
                    ci_high=float(ci[1]),
                    wins=wins,
                    ties=len(ds) - wins - losses,
                    losses=losses,
                    superior=bool(exact > 0 and wins > losses),
                    wilcoxon_p_unadjusted=p,
                )
            )
        ranking.extend(sorted(ranks, key=lambda r: -Fraction(r["exact"])))
    return ranking, effects, case_means, conditions


def figures(folder, study, ranking, histories, updates):
    primary = [r for r in ranking if r["tier"] == "main"]
    main = study.settings["main"]
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.6, 5.3), layout="constrained")
    for i, r in enumerate(primary):
        colour = "#146776" if r["method"] == main else "#77aab4" if r["role"] == "ablation" else "#9ba4aa"
        ax.barh(i, 100 * r["mean_eta"], color=colour)
        ax.text(100 * r["mean_eta"] + 0.6, i, f"{100 * r['mean_eta']:.2f}", va="center", fontsize=8)
    ax.set(
        yticks=range(len(primary)),
        yticklabels=[r["method"] for r in primary],
        xlim=(0, 106),
        xlabel="Mean on-time orders (%)",
    )
    ax.invert_yaxis()
    save_figure(fig, folder, "ranking")
    learners = [m for m in study.methods if study.policy_seeds(m) != [0]]
    fig, axes = plt.subplots(5, 2, figsize=(9.4, 10), sharex=True, sharey=True, layout="constrained")
    for m, ax in zip(learners, axes.flat, strict=True):
        series = [
            [float(r["eta"]) * 100 for r in histories if (r["method"], r["seed"]) == (m, s)]
            for s in study.seeds
        ]
        data = np.array(series)
        epoch = np.arange(1, study.epochs + 1)
        ax.scatter(epoch, data.mean(0), s=3, alpha=0.20, color="#507e89", edgecolors="none")
        w = min(100, max(1, study.epochs // 3))
        smooth = np.array([np.convolve(y, np.ones(w) / w, mode="valid") for y in data])
        ax.fill_between(epoch[w - 1 :], smooth.min(0), smooth.max(0), alpha=0.20, color="#348295")
        ax.plot(epoch[w - 1 :], smooth.mean(0), color="#146776")
        ax.set_title(m, loc="left")
        ax.set_ylim(0, 102)
    fig.supxlabel("Complete training epoch")
    fig.supylabel("On-time orders (%)")
    save_figure(fig, folder, "training")
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.0), sharex=True, layout="constrained")
    for m in [m for m in learners if study.methods[m]["role"] in {"main", "ablation"}]:
        for ax, (key, label) in zip(
            axes,
            [
                ("entropy", "Policy entropy"),
                ("gradient_norm", "Gradient norm"),
                ("calibration_eta", "Retained calibration rate"),
            ],
            strict=True,
        ):
            points = defaultdict(list)
            for r in updates:
                if r["method"] == m:
                    points[int(r["epoch"])].append(float(r[key]))
            x = sorted(points)
            ax.plot(x, [np.mean(points[i]) for i in x], label=m, marker="." if len(x) < 3 else None)
            ax.set_ylabel(label)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Complete training epoch")
    save_figure(fig, folder, "optimization")


def save_figure(fig, folder, name):
    for ext in ("svg", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=150)
    plt.close(fig)


def collect(study, replay=False):
    snapshot = freeze_models(study, require_existing=True)
    cases = panel_rows(study)
    token = digest(study.root / "models.json")
    scores, histories, updates, resources = [], [], [], []
    shops = {c["case"]: shop_for(study, c) for c in cases} if replay else {}
    settings = environment_config(config())
    for m, s in study.evaluation_jobs():
        if s:
            check_model(study, m, s, snapshot["study"], raw=replay)
            f = study.model_dir(m, s)
            history = read_csv(f / "epochs.csv")
            if [int(r["epoch"]) for r in history] != list(range(1, study.epochs + 1)) or any(
                abs(float(r["eta"]) - int(r["completed"]) / int(r["orders"])) > 1e-12 for r in history
            ):
                raise ValueError(f"Incorrect complete-epoch curve {m}/{s}")
            histories.extend(
                dict(
                    method=m,
                    seed=s,
                    epoch=int(r["epoch"]),
                    role=r["role"],
                    completed=int(r["completed"]),
                    orders=int(r["orders"]),
                    eta=float(r["eta"]),
                )
                for r in history
            )
            updates.extend(dict(**r, method=m, seed=s) for r in read_csv(f / "updates.csv"))
            resources.append(dict(method=m, seed=s, **read(f / "cost.json")))
        for c in cases:
            data = episode_record(study, m, s, c, token)
            score = data["score"]
            if replay:
                replay_episode(shops[c["case"]], settings, data["trace"], score)
            scores.append(
                dict(
                    method=m,
                    seed=s,
                    case=c["case"],
                    tier=c["tier"],
                    cell=c["cell"],
                    **{k: v for k, v in score.items() if k != "fulfilled"},
                )
            )
    return cases, scores, histories, updates, resources


def tables(study, cases, scores):
    draws = study.settings["smoke"]["bootstrap_draws"] if study.smoke else study.settings["bootstrap_draws"]
    return rank_panel(study, cases, scores, draws, study.settings["bootstrap_seed"])


def export(study):
    cases, scores, histories, updates, resources = collect(study)
    ranks, pairs, by_case, conditions = tables(study, cases, scores)
    times = latency(study, False)
    refs = {r["instance_id"]: r for r in references(study, False)}
    gaps = []
    for r in by_case:
        if r["tier"] != "small":
            continue
        ref = refs[r["case"]]
        opt = ref["status"] == "OPTIMAL"
        upper = ref["upper"]
        if upper is not None and ref["status"] in {"OPTIMAL", "FEASIBLE"} and r["mean_eta"] > upper + 1e-10:
            raise ValueError("Online feasible policy exceeds the certified offline bound")
        gaps.append(
            dict(
                case=r["case"],
                method=r["method"],
                status=ref["status"],
                online_eta=r["mean_eta"],
                offline_feasible_eta=ref["eta"],
                solver_upper=upper,
                optimal_difference=ref["eta"] - r["mean_eta"] if opt else None,
            )
        )
    folder = study.root / "paper_assets"
    with run_lock(folder):
        by_method = defaultdict(list)
        for r in times:
            by_method[r["method"]].append(r["milliseconds"])
        timings = [
            dict(
                method=m,
                samples=len(v),
                mean_ms=float(np.mean(v)),
                median_ms=float(np.median(v)),
                p95_ms=float(np.quantile(v, 0.95)),
            )
            for m, v in by_method.items()
        ]
        outputs = {
            "ranking": ranks,
            "paired_effects": pairs,
            "case_means": by_case,
            "conditions": conditions,
            "seed_scores": scores,
            "training_epochs": histories,
            "optimization": updates,
            "training_costs": resources,
            "latency_samples": times,
            "latency": timings,
            "offline_gaps": gaps,
        }
        for name, rows in outputs.items():
            write_csv(folder / (name + ".csv"), rows)
        figures(folder, study, ranks, histories, updates)
        external = [
            r
            for r in pairs
            if r["tier"] == "main" and study.methods[r["other"]]["role"] in {"rule", "other"}
        ]
        verdict = dict(
            main=study.settings["main"],
            mode="engineering" if study.smoke else "formal",
            cases=len(cases),
            methods=len(study.methods),
            training_jobs=len(study.training_jobs()),
            epochs=len(histories),
            episodes=len(scores),
            externals_met=sum(r["superior"] for r in external),
            externals=len(external),
            meets_aggregate_criterion=all(r["superior"] for r in external),
        )
        atomic_json(folder / "verdict.json", verdict)
        primary = next(r for r in ranks if r["method"] == verdict["main"] and r["tier"] == "main")
        title = "工程冒烟结果" if study.smoke else "配对后验回报 PPO 正式实验结果"
        lines = [
            f"# {title}",
            "",
            f"预先确定的主方法为 `{verdict['main']}`。主面板含 {primary['cases']} 个固定车间，"
            f"平均履约率为 {100 * primary['mean_eta']:.3f}%。对 {len(external)} 个外部对照，"
            f"其中 {verdict['externals_met']} 个同时取得更高均值和更多逐例胜数。",
            "",
            "| 对照 | 履约率差（百分点） | 分层 95% 区间 | 胜 / 平 / 负 |",
            "|---|---:|---:|---:|",
        ]
        for r in (r for r in pairs if r["tier"] == "main"):
            lines.append(
                f"| {r['other']} | {100 * r['delta']:+.3f} | [{100 * r['ci_low']:+.3f}, {100 * r['ci_high']:+.3f}] | {r['wins']} / {r['ties']} / {r['losses']} |"
            )
        lines += [
            "",
            "区间按同一工况的固定车间分层重采样，以本轮训练种子为条件。长订单流和新车间布局分别汇总。离线最优差仅在 CP-SAT 给出最优证明时计算。",
            "",
            "[各组排名](ranking.csv) · [消融与配对效应](paired_effects.csv) · [工况与参数格](conditions.csv) · [最优性间隙](offline_gaps.csv)",
            "",
            "[逐 epoch 曲线](training.svg) · [优化诊断](optimization.svg) · [同状态延迟](latency.csv) · [训练成本](training_costs.csv)",
        ]
        (folder / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        names = [n + ".csv" for n in TABLES] + [n + "." + ext for n in FIGURES for ext in ("png", "svg")]
        atomic_json(
            folder / "manifest.json",
            dict(
                models=digest(study.root / "models.json"),
                files={n: digest(folder / n) for n in [*names, "REPORT.md", "verdict.json"]},
            ),
        )
    return verdict


def verify(study):
    folder = study.root / "paper_assets"
    manifest = read(folder / "manifest.json")
    expected = {
        "REPORT.md",
        "verdict.json",
        *(f"{n}.csv" for n in TABLES),
        *(f"{n}.{ext}" for n in FIGURES for ext in ("png", "svg")),
    }
    if set(manifest["files"]) != expected:
        raise ValueError("Incomplete report artifact manifest")
    verify_files(folder, manifest["files"])
    cases, scores, histories, _, _ = collect(study, replay=True)
    ranks, pairs, _, _ = tables(study, cases, scores)
    if (
        manifest["models"] != digest(study.root / "models.json")
        or [(r["tier"], r["method"], r["exact"]) for r in ranks]
        != [(r["tier"], r["method"], r["exact"]) for r in read_csv(folder / "ranking.csv")]
        or [(r["tier"], r["other"], r["exact"], r["wins"], r["ties"], r["losses"]) for r in pairs]
        != [
            (r["tier"], r["other"], r["exact"], int(r["wins"]), int(r["ties"]), int(r["losses"]))
            for r in read_csv(folder / "paired_effects.csv")
        ]
    ):
        raise ValueError("Recomputed paired results differ from the published tables")
    timing = latency(study, False)
    offline = references(study, False, replay=True)
    verdict = read(folder / "verdict.json")
    external = [
        r for r in pairs if r["tier"] == "main" and study.methods[r["other"]]["role"] in {"rule", "other"}
    ]
    if (
        verdict["main"] != study.settings["main"]
        or verdict["episodes"] != len(scores)
        or verdict["epochs"] != len(histories)
        or verdict["mode"] != ("engineering" if study.smoke else "formal")
        or verdict["cases"] != len(cases)
        or verdict["methods"] != len(study.methods)
        or verdict["training_jobs"] != len(study.training_jobs())
        or verdict["externals"] != len(external)
        or verdict["externals_met"] != sum(r["superior"] for r in external)
        or verdict["meets_aggregate_criterion"] != all(r["superior"] for r in external)
    ):
        raise ValueError("Scientific verdict differs from the raw observations")
    result = dict(
        mode=verdict["mode"],
        methods=len(study.methods),
        cases=len(cases),
        training_epochs=len(histories),
        replayed_episodes=len(scores),
        replayed_decisions=sum(r["steps"] for r in scores),
        settled_orders=sum(r["orders"] for r in scores),
        timing_samples=len(timing),
        offline_cases=len(offline),
        assets=digest(folder / "manifest.json"),
    )
    atomic_json(study.root / "verified.json", result)
    return result
