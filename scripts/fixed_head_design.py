"""Add a deterministic policy to the published study without changing its frozen inputs."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from _bootstrap import ROOT
from paper_study.design import Study, checked_freeze, prepare_panel, read
from paper_study.training import check_model
from publish_paper_results import check_publication

from result.storage import digest, read_csv

PUBLICATION = ROOT / "docs/paired-paper/formal"
CONFIG = ROOT / "configs/fixed_head_ablation.json"
DESIGN = read(CONFIG)
CONTROL = DESIGN["method"]["id"]
MAIN = DESIGN["main"]


@dataclass(frozen=True)
class Supplement(Study):
    panel_name: str = "published"
    sample: bool = False

    def __post_init__(self):
        if self.smoke or self.panel_name not in {"published", "independent"}:
            raise ValueError(
                "The supplement uses the registered formal policy seeds on either panel"
            )

    @property
    def panel(self):
        return self.root / "panel"

    @cached_property
    def settings(self):
        settings = dict(super().settings)
        if self.panel_name == "independent":
            key = (
                "independent_smoke_domain"
                if self.sample
                else "independent_panel_domain"
            )
            settings["panel_domain"] = DESIGN[key]
        return settings

    @cached_property
    def methods(self):
        published = super().methods
        if CONTROL in published or MAIN != self.settings["main"]:
            raise ValueError(
                "Supplement conflicts with the published method registration"
            )
        base = published if self.panel_name == "published" else {MAIN: published[MAIN]}
        return {**base, CONTROL: DESIGN["method"]}

    def policy_seeds(self, method):
        return [0] if method == CONTROL else super().policy_seeds(method)

    def cells(self):
        sampled = DESIGN[self.panel_name + "_smoke_cases"]
        for row in super().cells():
            if self.sample and row["case"] not in sampled:
                continue
            if self.panel_name == "independent":
                if row["tier"] != "main":
                    continue
                prefix = "engineering-" if self.sample else "independent-"
                row = dict(row, case=prefix + row["case"])
            yield row

    def new_jobs(self):
        return (
            [(CONTROL, 0)] if self.panel_name == "published" else self.evaluation_jobs()
        )

    def plan(self):
        cases = len(list(self.cells()))
        new = len(self.new_jobs()) * cases
        total = len(self.evaluation_jobs()) * cases
        return {
            "panel": self.panel_name,
            "mode": "engineering" if self.sample else "supplement",
            "methods": list(self.methods),
            "method_count": len(self.methods),
            "policies_per_case": len(self.evaluation_jobs()),
            "cases": cases,
            "new_training_jobs": 0,
            "archived_scores": total - new,
            "new_episodes": new,
            "total_scores": total,
        }


def protocol(study, model_study):
    pub = check_publication(PUBLICATION, include_evidence=False)
    sources = [
        CONFIG,
        Path(__file__),
        ROOT / "agent/fixed_posterior_head.py",
        ROOT / "scripts/run_fixed_head_ablation.py",
        ROOT / "scripts/publish_paper_results.py",
    ]
    record = {
        "version": DESIGN["version"],
        "plan": study.plan(),
        "panel_domain": study.settings["panel_domain"],
        "publication_sha256": digest(PUBLICATION / "publication.json"),
        "study": pub["study"],
        "files": {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
    }
    if study.panel_name == "independent":
        if checked_freeze(model_study) != pub["study"]:
            raise ValueError("Main policies must come from the original formal design")
        published_seals = read(PUBLICATION / "models.json")["policies"]
        local_selection = model_study.root / "models.json"
        selection = read(local_selection) if local_selection.exists() else None
        models = {}
        for seed in model_study.seeds:
            seal = check_model(model_study, MAIN, seed, pub["study"])
            key = f"{MAIN}/s{seed}"
            fingerprint = digest(model_study.model_dir(MAIN, seed) / "complete.json")
            if selection is not None and (
                selection["study"] != pub["study"]
                or selection["policies"][key] != fingerprint
            ):
                raise ValueError(f"Main policy differs from its selection: {key}")
            models[key] = {
                "seal": fingerprint,
                "network": seal["network"],
                "published_seal": fingerprint == published_seals[key],
            }
        record["main_models"] = models
    return record


def checked_cases(study, produce):
    if not produce and not (study.panel / "manifest.json").is_file():
        raise FileNotFoundError("Missing supplement panel manifest")
    rows = prepare_panel(study)
    original = Study(PUBLICATION).panel
    archived = {r["case"]: r for r in read(original / "manifest.json")["cases"]}
    if study.panel_name == "published":
        for row in rows:
            if (
                row != archived[row["case"]]
                or digest(original / row["file"]) != row["sha256"]
            ):
                raise ValueError(f"Supplement and archived case differ: {row['case']}")
    elif {r["stream"] for r in rows} & {r["stream"] for r in archived.values()}:
        raise ValueError("Independent cases overlap the published panel")
    return rows


def archived_scores(cases):
    selected = {r["case"]: r for r in cases}
    scores = []
    for row in read_csv(PUBLICATION / "paper_assets/seed_scores.csv"):
        case = selected.get(row["case"])
        if case is None:
            continue
        for key in ("seed", "cell", "orders", "completed", "steps", "waits"):
            row[key] = int(row[key])
        for key in ("eta", "decision_seconds", "p95_ms"):
            row[key] = float(row[key])
        if (row["tier"], row["cell"], row["orders"]) != (
            case["tier"],
            case["cell"],
            case["orders"],
        ):
            raise ValueError(f"Published case metadata differs for {row['case']}")
        scores.append(row)
    return scores
