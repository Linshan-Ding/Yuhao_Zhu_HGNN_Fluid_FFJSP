"""Evaluation-only supplements registered in configs/prior_shift.json.

E1 draws a new panel whose order streams depart from the fitted prior in one factor at a time and
pairs every departure with a control case drawn from the prior's own model. E2 adds the planners and
rules to the published independent panel. Nothing in the published study imports this module, so the
study's source identity and the fixed-head protocols are unchanged.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from _bootstrap import ROOT
from fixed_head_design import CONTROL, MAIN, Supplement
from paper_study.design import Study, excluded_streams, prepare_panel, read, stream_hash
from publish_paper_results import check_publication

from data.generator import (
    Instance,
    capacity_unit_load,
    deadlines,
    load_instance_csv,
    load_metrics,
    route_minimum,
    sample_arrivals,
    save_instance_csv,
)
from result.acceptance import verify_files
from result.storage import atomic_json, digest, object_hash, read_csv, run_lock, write_csv

CONFIG = ROOT / "configs/prior_shift.json"
DESIGN = read(CONFIG)
SHIFT = DESIGN["shift"]
INDEPENDENT = DESIGN["independent"]
GATE = DESIGN["gate"]
FORMAL = ROOT / "docs/paired-paper/formal"
FIXED_HEAD = ROOT / INDEPENDENT["publication"]
SOURCES = (
    CONFIG,
    Path(__file__),
    ROOT / "agent/fixed_posterior_head.py",
    ROOT / "configs/fixed_head_ablation.json",
    ROOT / "scripts/fixed_head_design.py",
    ROOT / "scripts/publish_paper_results.py",
)


def catalog(rng, products, stages, machines, proc_time_range, eligibility):
    """Processing times and eligibility, drawn exactly as data.generator.build_instance draws them."""
    lo, hi = int(proc_time_range[0]), int(proc_time_range[1])
    proc = np.zeros((products * stages, stages * machines), dtype=np.float32)
    for r in range(products):
        for j in range(stages):
            row = rng.integers(lo, hi + 1, size=machines).astype(np.float32)
            if eligibility < 1.0 and machines > 1:
                keep = rng.random(machines) < eligibility
                if not keep.any():
                    keep[rng.integers(0, machines)] = True
                row = np.where(keep, row, 0.0).astype(np.float32)
            proc[r * stages + j, j * machines : (j + 1) * machines] = row
    return proc


def shift_rows(smoke=False):
    """Every case of the registered design, before the replicate rule selects its subset."""
    shop = SHIFT["shop"]
    orders = SHIFT["smoke"]["orders"] if smoke else shop["orders"]
    replicates = SHIFT["smoke"]["replicates"] if smoke else SHIFT["replicates"]["maximum"]
    prefix = "engineering-shift" if smoke else "shift"
    rows = []
    for c, condition in enumerate(SHIFT["conditions"]):
        for b, block in enumerate(SHIFT["blocks"]):
            for r in range(replicates):
                rows.append(
                    dict(
                        case=f"{prefix}-{condition}-b{b}-r{r + 1}",
                        tier="control" if condition == "control" else "departure",
                        cell=2 * c + b,
                        condition=condition,
                        block=b,
                        replicate=r,
                        orders=orders,
                        stages=shop["stages"],
                        products=shop["products"],
                        machines=shop["machines"],
                        rho=SHIFT["load_rho"] if condition == "load" else shop["rho"],
                        due=block["allowance"] if condition == "allowance" else block["due"],
                    )
                )
    return rows


def product_shares(row, domain):
    shares = np.full(row["products"], 1.0 / row["products"])
    if row["condition"] == "skew":
        order = _stream(domain, row, "skew_order").permutation(row["products"])
        shares[order] = SHIFT["skew_shares"]
    return shares


def _stream(domain, row, name):
    key = [domain, row["block"], row["replicate"], SHIFT["streams"][name]]
    return np.random.default_rng(np.random.SeedSequence(key))


def shift_instance(row, domain):
    """One case. A departure differs from its paired control in its own factor only."""
    shop = SHIFT["shop"]
    products, stages, n = row["products"], row["stages"], row["orders"]
    proc = catalog(
        _stream(domain, row, "catalog"),
        products,
        stages,
        row["machines"],
        shop["proc_time_range"],
        shop["eligibility"],
    )
    route = route_minimum(proc, products, stages)
    shares = product_shares(row, domain)
    uniform = _stream(domain, row, "products").random(n)
    mix = np.minimum(np.searchsorted(np.cumsum(shares), uniform, side="right"), products - 1)
    gap = capacity_unit_load(proc, products, stages, shares) / row["rho"]
    if row["condition"] == "burst":
        process, arrivals = "mmpp", sample_arrivals(_stream(domain, row, "burst"), n, gap, "mmpp")
    elif row["condition"] == "drift":
        process = "poisson-drift"
        gaps = _stream(domain, row, "gaps").exponential(gap, size=n)
        first, second = SHIFT["drift_rates"]
        gaps[: n // 2] /= first
        gaps[n // 2 :] /= second
        arrivals = np.cumsum(np.maximum(gaps, 1e-9))
    else:
        process, arrivals = "poisson", sample_arrivals(_stream(domain, row, "gaps"), n, gap, "poisson")
    jitter = _stream(domain, row, "jitter").uniform(*shop["jitter"], size=n)
    instance = Instance(
        instance_id=row["case"],
        tier=row["tier"],
        product_count=products,
        stage_count=stages,
        machines_per_stage=(row["machines"],) * stages,
        proc_times=proc,
        order_product=mix.astype(np.int64),
        arrival_times=arrivals,
        due_dates=deadlines(arrivals, route, mix, row["due"], jitter),
        # The public state reads DDT only, as the shortest-route mean of the published panels.
        meta=dict(
            DDT=float(route.mean()),
            mean_interarrival=float(gap),
            arrival_process=process,
            ddt_spread_lo=float(shop["jitter"][0]),
            ddt_spread_hi=float(shop["jitter"][1]),
            due_factor=float(row["due"]),
            rho_target=float(row["rho"]),
            top_share=float(shares.max()),
            condition=row["condition"],
            block=row["block"],
            replicate=row["replicate"],
            schema_version="schedule-data-1",
        ),
    )
    instance.meta.update(load_metrics(instance))
    return instance


def diagnostics(row, shop, domain):
    """Realized departure of one case. Design facts only: no scheduling outcome."""
    n = shop.order_count
    arrivals = np.asarray(shop.arrival_times)
    gaps = np.diff(np.r_[0.0, arrivals])
    shares = product_shares(row, domain)
    unit = capacity_unit_load(shop.proc_times, shop.product_count, shop.stage_count, shares)
    counts = np.histogram(arrivals, bins=8, range=(0.0, float(arrivals[-1])))[0]
    half = n // 2
    route = route_minimum(shop.proc_times, shop.product_count, shop.stage_count)
    return dict(
        case=row["case"],
        condition=row["condition"],
        block=row["block"],
        replicate=row["replicate"],
        realized_load=float(unit * n / arrivals[-1]),
        gap_scv=float(gaps.var() / gaps.mean() ** 2),
        count_dispersion=float(counts.var() / counts.mean()),
        top_share=float(np.bincount(shop.order_product, minlength=shop.product_count).max() / n),
        rate_ratio=float(arrivals[half - 1] / (arrivals[-1] - arrivals[half - 1]) * (n - half) / half),
        allowance=float(np.mean((shop.due_dates - arrivals) / route[shop.order_product])),
    )


def registered_streams():
    """Order streams of every development, prior-fitting and published test shop."""
    base = Study(FORMAL)
    streams = set(excluded_streams(base))
    streams.update(r["stream"] for r in read(base.panel / "manifest.json")["cases"])
    streams.update(r["stream"] for r in read(FIXED_HEAD / "independent/panel/manifest.json")["cases"])
    return streams


@dataclass(frozen=True)
class ShiftPanel:
    """E1 cases and sealed episode records under one output directory."""

    root: Path
    smoke: bool = False

    @property
    def panel(self):
        return self.root / "panel"

    @property
    def domain(self):
        return SHIFT["smoke_domain"] if self.smoke else SHIFT["panel_domain"]

    @property
    def design(self):
        return object_hash([DESIGN["version"], self.domain, self.smoke, SHIFT, shift_rows(self.smoke)])

    def plan(self):
        rows = shift_rows(self.smoke)
        return dict(
            panel="shift",
            mode="engineering" if self.smoke else "supplement",
            conditions=SHIFT["conditions"],
            blocks=len(SHIFT["blocks"]),
            maximum_replicates=len({r["replicate"] for r in rows}),
            cases=len(rows),
            methods=SHIFT["methods"],
            new_training_jobs=0,
            maximum_episodes=len(rows) * len(SHIFT["methods"]),
        )


def prepare_shift_panel(panel, produce=True):
    folder = panel.panel
    with run_lock(folder):
        index = folder / "manifest.json"
        if index.exists():
            saved = read(index)
            if (
                saved["design"] != panel.design
                or digest(folder / "index.csv") != saved["index_sha256"]
                or digest(folder / "diagnostics.csv") != saved["diagnostics_sha256"]
            ):
                raise ValueError("Prior-departure design or index changed")
            for base, row in zip(shift_rows(panel.smoke), saved["cases"], strict=True):
                if (
                    any(row[k] != v for k, v in base.items())
                    or row["file"] != base["case"] + ".csv"
                    or digest(folder / row["file"]) != row["sha256"]
                    or stream_hash(load_instance_csv(folder / row["file"])) != row["stream"]
                    or stream_hash(shift_instance(base, panel.domain)) != row["stream"]
                ):
                    raise ValueError(f"Changed prior-departure case {base['case']}")
            return saved["cases"]
        if not produce:
            raise FileNotFoundError(f"Missing prior-departure panel: {index}")
        excluded = registered_streams()
        seen = set(excluded)
        rows, checks = [], []
        for base in shift_rows(panel.smoke):
            shop = shift_instance(base, panel.domain)
            stream = stream_hash(shop)
            if stream in seen:
                raise ValueError(f"Order stream already used for development or testing: {base['case']}")
            seen.add(stream)
            path = save_instance_csv(shop, folder / (base["case"] + ".csv"))
            if stream_hash(load_instance_csv(path)) != stream:
                raise ValueError(f"Case file does not reproduce its order stream: {path.name}")
            rows.append(dict(**base, file=path.name, sha256=digest(path), stream=stream))
            checks.append(diagnostics(base, shop, panel.domain))
        write_csv(folder / "index.csv", rows)
        write_csv(folder / "diagnostics.csv", checks)
        atomic_json(
            index,
            dict(
                design=panel.design,
                excluded_streams=len(excluded),
                excluded_hash=object_hash(sorted(excluded)),
                index_sha256=digest(folder / "index.csv"),
                diagnostics_sha256=digest(folder / "diagnostics.csv"),
                cases=rows,
            ),
        )
        return rows


def replicate_decision(costs):
    """The registered replicate rule; costs maps each condition to its pilot decision seconds."""
    rule = SHIFT["replicates"]
    budget = 3600 * rule["budget_cpu_hours"]
    drop = rule["drop_if_over_budget"]
    if set(costs) != set(SHIFT["conditions"]) or min(costs.values()) < 0:
        raise ValueError("The pilot must cover every registered condition")
    for dropped in ([], [drop]):
        kept = [c for c in SHIFT["conditions"] if c not in dropped]
        cost = sum(costs[c] for c in kept)
        for r in rule["options"]:
            if r * cost <= budget:
                return dict(
                    replicates=r,
                    conditions=kept,
                    dropped=dropped,
                    pilot_cpu_seconds=cost,
                    projected_cpu_hours=r * cost / 3600,
                    within_budget=True,
                )
    kept = [c for c in SHIFT["conditions"] if c != drop]
    r = min(rule["options"])
    cost = sum(costs[c] for c in kept)
    return dict(
        replicates=r,
        conditions=kept,
        dropped=[drop],
        pilot_cpu_seconds=cost,
        projected_cpu_hours=r * cost / 3600,
        within_budget=False,
    )


def selected_rows(rows, decision):
    return [
        r for r in rows if r["replicate"] < decision["replicates"] and r["condition"] in decision["conditions"]
    ]


@dataclass(frozen=True)
class Roster:
    """The part of a study that paper_study.reporting.rank_panel reads."""

    methods: dict
    seeds: dict
    main: str

    @property
    def settings(self):
        return {"main": self.main}

    def policy_seeds(self, method):
        return self.seeds[method]

    def evaluation_jobs(self):
        return [(m, s) for m in self.methods for s in self.seeds[m]]


def method_records():
    """Published method registrations, including the fixed-head arm of the published supplement."""
    base = Study(FORMAL)
    return {**base.methods, CONTROL: read(ROOT / "configs/fixed_head_ablation.json")["method"]}


def roster(methods, main):
    base, records = Study(FORMAL), method_records()
    seeds = {m: [0] if m == CONTROL else base.policy_seeds(m) for m in methods}
    return Roster({m: records[m] for m in methods}, seeds, main)


@dataclass(frozen=True)
class IndependentPlanners(Supplement):
    """E2: the five deterministic comparison arms on the published independent panel."""

    panel_name: str = "independent"

    def __post_init__(self):
        super().__post_init__()
        if self.panel_name != "independent":
            raise ValueError("E2 uses the independent panel only")

    @cached_property
    def methods(self):
        published = Study(FORMAL).methods
        current = super().methods
        if set(INDEPENDENT["imported"]) != set(current) or set(INDEPENDENT["methods"]) & set(current):
            raise ValueError("E2 conflicts with the published independent registration")
        return {**current, **{m: published[m] for m in INDEPENDENT["methods"]}}

    def new_jobs(self):
        return [(m, 0) for m in INDEPENDENT["methods"]]


def independent_cases(study, produce):
    """Regenerate the independent panel and require it to equal the published one, file by file."""
    if not produce and not (study.panel / "manifest.json").is_file():
        raise FileNotFoundError("Missing independent panel manifest")
    rows = prepare_panel(study)
    if not study.sample:
        published = FIXED_HEAD / "independent/panel"
        if (
            digest(study.panel / "manifest.json") != digest(published / "manifest.json")
            or digest(study.panel / "index.csv") != digest(published / "index.csv")
            or any(digest(study.panel / r["file"]) != digest(published / r["file"]) for r in rows)
        ):
            raise ValueError("Regenerated independent panel differs from the published panel")
    return rows


def fixed_head_publication():
    publication = read(FIXED_HEAD / "publication.json")
    verify_files(FIXED_HEAD, publication["files"])
    return publication


def imported_scores(cases):
    """The 360 published independent-panel rows of paired_ppo and fixed_posterior_head, unchanged."""
    path = FIXED_HEAD / "independent/paper_assets/seed_scores.csv"
    if digest(path) != fixed_head_publication()["files"]["independent/paper_assets/seed_scores.csv"]:
        raise ValueError("Published independent scores changed")
    selected = {r["case"]: r for r in cases}
    scores = []
    for row in read_csv(path):
        case = selected[row["case"]]
        for key in ("seed", "cell", "orders", "completed", "steps", "waits"):
            row[key] = int(row[key])
        for key in ("eta", "decision_seconds", "p95_ms"):
            row[key] = float(row[key])
        if (row["tier"], row["cell"], row["orders"]) != (case["tier"], case["cell"], case["orders"]):
            raise ValueError(f"Published case metadata differs for {row['case']}")
        scores.append(row)
    keys = {(r["method"], r["seed"], r["case"]) for r in scores}
    expected = {
        (m, s, c)
        for m in INDEPENDENT["imported"]
        for s in ([0] if m == CONTROL else Study(FORMAL).seeds)
        for c in selected
    }
    if keys != expected or len(scores) != len(expected):
        raise ValueError("Published independent scores are incomplete or foreign")
    return scores


def protocol(kind, plan):
    """Static registration: any change to it seals new records under a different token."""
    publication = check_publication(FORMAL, include_evidence=False)
    fixed_head = fixed_head_publication()
    return dict(
        version=DESIGN["version"],
        panel=kind,
        plan=plan,
        study=publication["study"],
        publication_sha256=digest(FORMAL / "publication.json"),
        fixed_head_publication_sha256=digest(FIXED_HEAD / "publication.json"),
        fixed_head_study=fixed_head["study"],
        main=MAIN,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in SOURCES},
    )
