"""Study identities, the fixed experiment matrix and independently generated case files."""

import ast
from dataclasses import dataclass
from functools import cached_property
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from _bootstrap import ROOT
from configs.experiment import config, matrix
from data.generator import build_instance, load_instance_csv, route_minimum, save_instance_csv
from result.provenance import training_files
from result.storage import atomic_json, digest, object_hash, run_lock, write_csv

CONFIG = ROOT / "configs/paired_paper.json"
FIXED = ROOT / "data/instances/fixed2"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_files():
    """Collect repository imports used by the paper entry points, including local native kernels."""
    paths = set()
    pending = [
        *training_files(),
        *Path(__file__).parent.glob("*.py"),
        ROOT / "scripts/run_paper.py",
        ROOT / "scripts/paper_worker.py",
    ]
    while pending:
        path = pending.pop()
        if path in paths:
            continue
        paths.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [node.module + "." + a.name for a in node.names]
            else:
                continue
            for name in names:
                relative = Path(*name.split("."))
                for parent in (ROOT, ROOT / "scripts"):
                    file = parent / relative.with_suffix(".py")
                    if file.is_file() and file not in paths:
                        pending.append(file)
    paths.update((ROOT / "agent").glob("*.cpp"))
    paths.update(p.parent / "__init__.py" for p in list(paths) if (p.parent / "__init__.py").exists())
    return paths


def stream_hash(shop):
    return object_hash([shop.proc_times, shop.order_product, shop.arrival_times, shop.due_dates])


@dataclass(frozen=True)
class Study:
    root: Path
    smoke: bool = False

    @cached_property
    def settings(self):
        return read(CONFIG)

    @cached_property
    def recipe(self):
        return read(ROOT / self.settings["methods_config"])

    @cached_property
    def methods(self):
        from result.paired_methods import check_roster

        methods = check_roster(self.recipe)
        if len(methods) != 15 or [m["id"] for m in methods if m["role"] == "main"] != [
            self.settings["main"]
        ]:
            raise ValueError("Formal roster differs from the selected main method and its controls")
        return {m["id"]: m for m in methods}

    @cached_property
    def seeds(self):
        seeds = self.settings["smoke"]["seeds"] if self.smoke else self.settings["training_seeds"]
        if (
            len(set(seeds)) != len(seeds)
            or set(seeds) & set(self.recipe["training_seeds"])
            or min(seeds) <= 0
        ):
            raise ValueError("Formal seeds must be independent of model selection")
        return seeds

    @property
    def epochs(self):
        return self.settings["smoke"]["epochs"] if self.smoke else self.settings["epochs"]

    @property
    def anchor(self):
        return FIXED / "cases" / (self.settings["training_case"] + ".csv")

    @property
    def panel(self):
        return self.root / "panel" if self.smoke else ROOT / "data/instances/paired_paper"

    def spec(self, method):
        arm = self.methods[method]
        spec = dict(self.recipe["actor"], policy=arm["policy"], name=arm["label"], epochs=self.epochs)
        if self.smoke:
            for key in ("prefit_steps", "update_steps", "calibration_shops"):
                spec[key] = self.settings["smoke"][key]
        return spec

    def policy_seeds(self, method):
        return [0] if self.methods[method]["policy"] in {"rule", "planner", "native_six"} else self.seeds

    @cached_property
    def controls(self):
        # Keep the frozen training shop and benchmark. The smoke profile reduces optimizer work only.
        c = config(self.smoke)
        c["data"], c["benchmark"] = config()["data"], config()["benchmark"]
        c["purpose"] = "paired-paper-smoke" if self.smoke else "paired-paper"
        c["teacher"] = read(FIXED / "teacher.json")["rule"]
        if c["teacher"] != "SPT":
            raise ValueError("The registered demonstration teacher changed")
        c["instance_study"].update(
            methods=[m for m, v in self.methods.items() if v["policy"] == "fixed"],
            seeds=self.seeds,
            epochs=self.epochs,
        )
        return {(s.method, s.seed): s for s in matrix(c, "instance", [self.settings["training_case"]])}

    def model_dir(self, method, seed):
        return self.root / "policies" / method / f"s{seed}"

    def training_jobs(self):
        return [(m, s) for m in self.methods for s in self.policy_seeds(m) if s]

    def evaluation_jobs(self):
        return [(m, s) for m in self.methods for s in self.policy_seeds(m)]

    def cells(self):
        for group, tier in enumerate(self.settings["tiers"]):
            factors = product(tier["orders"], tier["stages"], tier["rho"], tier["due"])
            for cell, (orders, stages, rho, due) in enumerate(factors):
                smoke_cell = len(tier["stages"]) - 1 if tier["name"] == "layout" else 0
                if self.smoke and (cell != (smoke_cell * len(tier["rho"]) * len(tier["due"]))):
                    continue
                for rep in range(1 if self.smoke else tier["replicates"]):
                    n = self.settings["smoke"]["orders"] if self.smoke else orders
                    yield dict(
                        case=f"{tier['name']}-{cell:02}-r{rep + 1}",
                        tier=tier["name"],
                        group=group,
                        cell=cell,
                        replicate=rep,
                        orders=n,
                        stages=stages,
                        products=tier["products"],
                        machines=tier["machines"],
                        rho=rho,
                        due=due,
                    )

    @property
    def identity(self):
        inputs = read(ROOT / "configs/paired_paper_inputs.json")
        if inputs["selected"] != self.settings["main"] or any(
            digest(ROOT / k) != h for k, h in inputs["assets"].items()
        ):
            raise ValueError("A selected method, fitted prior or initialization corpus changed")
        paths = source_files() | {ROOT / k for k in inputs["assets"]}
        paths.update(
            (
                CONFIG,
                ROOT / self.settings["methods_config"],
                self.anchor,
                FIXED / "teacher.json",
                ROOT / "configs/experiment.yaml",
                ROOT / "requirements.txt",
                ROOT / "scripts/run_paper.py",
            )
        )
        paths.add(ROOT / "configs/paired_paper_inputs.json")
        return dict(
            version=self.settings["version"],
            mode="smoke" if self.smoke else "formal",
            main=self.settings["main"],
            seeds=self.seeds,
            epochs=self.epochs,
            files={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)},
        )


def case_instance(study, row):
    domain = study.settings["smoke"]["panel_domain"] if study.smoke else study.settings["panel_domain"]
    rng = np.random.default_rng(
        np.random.SeedSequence([domain, row["group"], row["cell"], row["replicate"]])
    )
    shop = build_instance(
        rng,
        instance_id=row["case"],
        tier=row["tier"],
        product_count=row["products"],
        stage_count=row["stages"],
        machines_per_stage=(row["machines"],) * row["stages"],
        order_count=row["orders"],
        proc_time_range=(4, 30),
        eligibility_prob=0.8,
        ddt=1.0,
        mean_interarrival=1.0,
        ddt_spread=(0.9, 1.1),
        target_rho=row["rho"],
        due_factor=row["due"],
    )
    shop.meta["DDT"] = float(route_minimum(shop.proc_times, row["products"], row["stages"]).mean())
    return shop


def excluded_streams(study):
    from build_tree_corpus import population_shop

    corpus = read(ROOT / "configs/drl_rounds/assets/price_returns.json")
    streams = {r["stream"] for r in corpus["shops"]}
    streams.update(stream_hash(load_instance_csv(p)) for p in (FIXED / "cases").glob("*.csv"))
    spec = study.recipe["actor"]
    streams.update(
        stream_hash(population_shop(spec["calibration_domain"], i))
        for i in range(spec["calibration_shops"])
    )
    for seed in set(study.seeds + study.recipe["training_seeds"]):
        streams.update(
            stream_hash(population_shop(spec["generated_domain"] + 101 * seed, i)) for i in range(125)
        )
    for panel in read(ROOT / "configs/paired_paper_inputs.json")["selection_panels"].values():
        streams.update(panel["streams"])
    return streams


def prepare_panel(study):
    folder = study.panel
    with run_lock(folder):
        expected = list(study.cells())
        index = folder / "manifest.json"
        if index.exists():
            saved = read(index)
            if (
                saved["design"] != object_hash([study.settings["panel_domain"], study.smoke, expected])
                or digest(folder / "index.csv") != saved["index_sha256"]
            ):
                raise ValueError("Formal panel design or index changed")
            if len(saved["cases"]) != len(expected):
                raise ValueError("Incomplete formal panel")
            for base, row in zip(expected, saved["cases"], strict=True):
                if (
                    any(row[k] != v for k, v in base.items())
                    or row["file"] != base["case"] + ".csv"
                    or digest(folder / row["file"]) != row["sha256"]
                ):
                    raise ValueError(f"Changed benchmark case {base['case']}")
                if (
                    stream_hash(case_instance(study, base)) != row["stream"]
                    or stream_hash(load_instance_csv(folder / row["file"])) != row["stream"]
                ):
                    raise ValueError(
                        f"Benchmark order stream differs from its generator for {base['case']}"
                    )
            return saved["cases"]
        excluded = excluded_streams(study)
        seen = set(excluded)
        rows = []
        for definition in expected:
            shop = case_instance(study, definition)
            path = folder / (shop.instance_id + ".csv")
            stream = stream_hash(shop)
            if stream in seen:
                raise ValueError(f"Duplicate train/test stream {shop.instance_id}")
            seen.add(stream)
            if path.exists():
                with TemporaryDirectory() as tmp:
                    check = save_instance_csv(shop, Path(tmp) / path.name)
                    if digest(path) != digest(check):
                        raise ValueError(f"Conflicting unsealed benchmark case {path.name}")
            else:
                save_instance_csv(shop, path)
            rows.append(dict(**definition, file=path.name, sha256=digest(path), stream=stream))
        write_csv(folder / "index.csv", rows)
        atomic_json(
            index,
            dict(
                design=object_hash([study.settings["panel_domain"], study.smoke, expected]),
                excluded_streams=len(excluded),
                excluded_hash=object_hash(sorted(excluded)),
                index_sha256=digest(folder / "index.csv"),
                cases=rows,
            ),
        )
        return rows


def prepare(study):
    rows = prepare_panel(study)
    freeze = dict(**study.identity, panel=digest(study.panel / "manifest.json"))
    path = study.root / "freeze.json"
    with run_lock(study.root / "preparation"):
        if path.exists() and read(path) != freeze:
            raise ValueError(
                "Study source, inputs or design changed since preparation. Use a separate output root."
            )
        atomic_json(path, freeze)
        write_csv(
            study.root / "matrix.csv",
            [
                dict(
                    method=m,
                    seed=s,
                    role=study.methods[m]["role"],
                    training_epochs=study.epochs if s else 0,
                    evaluation_cases=len(rows),
                )
                for m, s in study.evaluation_jobs()
            ],
        )
    return rows


def checked_freeze(study):
    freeze = read(study.root / "freeze.json")
    if freeze != dict(**study.identity, panel=digest(study.panel / "manifest.json")):
        raise ValueError("Prepared study differs from the running code or panel")
    return object_hash(freeze)
