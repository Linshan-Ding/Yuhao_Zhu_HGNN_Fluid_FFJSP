"""Compare a full numerical update of the formal trainer with the portable selected pilot evidence."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from _bootstrap import ROOT
import numpy as np
import torch

from agent.paired_dispatch import PairedDispatchActor, base_frame
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from experience_graph_learning import step
from paper_study.design import Study
from paper_study.training import run_batch
from resource_price_learning import PriceReturns
from result.storage import atomic_json, digest, object_hash, state_hash
from train_paired_dispatch import PosteriorGraph, Reference


def audit():
    study = Study(ROOT / "result/paired_paper_parity")
    spec = study.spec("paired_ppo")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = 1
    torch.manual_seed(seed + 157279)
    rng = np.random.default_rng(np.random.SeedSequence([63613279, seed]))
    corpus = PriceReturns()
    corpus.frames = [base_frame(f) for f in corpus.frames]
    actor = PairedDispatchActor(spec)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=spec["learning_rate"], weight_decay=0.005)
    pre = torch.optim.AdamW(actor.parameters(), lr=spec["prefit_learning_rate"], weight_decay=0.005)
    for _ in range(spec["prefit_steps"]):
        step(actor, pre, corpus.loss(actor, rng, 96))
    before = state_hash(actor.state_dict())
    rows = run_batch(
        actor,
        optimizer,
        corpus,
        spec,
        load_instance_csv(study.anchor),
        environment_config(config()),
        PosteriorGraph(spec),
        Reference(),
        rng,
        seed,
        0,
    )
    fixture = ROOT / "docs/paired-paper/validation/pilot-batch.json"
    if digest(fixture) != "d894548b335d4f6439cbd1d50042fb7c176c36a1d94a642db01661f23f3a4310":
        raise ValueError("The first-batch parity fixture differs from the published pilot")
    original = json.loads(fixture.read_text(encoding="utf-8"))
    path = ROOT / "docs/paired-search-comparison/evidence.zip"
    if path.is_file():
        with ZipFile(path) as archive:
            if json.loads(archive.read("training/paired_ppo/seed1/batches/0001.json")) != original:
                raise ValueError("The bundled reference batch differs from its source archive")
    actual = state_hash(actor.state_dict())
    if (
        before != original["update"]["behavior_sha"]
        or actual != original["update"]["updated_sha"]
        or object_hash(rows["rows"]) != object_hash(original["rows"])
        or object_hash(rows["generated"]) != object_hash(original["generated"])
    ):
        raise ValueError("The formal PPO update differs from the selected pilot")
    return dict(
        seed=seed,
        fixed_epochs=len(rows["rows"]),
        generated_episodes=len(rows["generated"]),
        prefit_updates=spec["prefit_steps"],
        ppo_updates=spec["update_steps"],
        initial=before,
        updated=actual,
        reference_batch=digest(fixture),
        trajectories_identical=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    result = audit()
    if args.receipt:
        atomic_json(args.receipt, result)
    print(json.dumps(result, indent=2))
