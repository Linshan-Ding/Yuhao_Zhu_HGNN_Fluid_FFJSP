"""Regression checks for the fixed formal method, independent seeds and exact paired analysis."""

from fractions import Fraction
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paper_study.design import Study
from paper_study.evaluation import checked_record, write_record
from paper_study.reporting import rank_panel


def test_new_seeds_and_full_method_budget(tmp_path):
    study = Study(tmp_path)
    assert study.seeds == [11, 12, 13]
    assert set(study.seeds).isdisjoint(study.recipe["training_seeds"])
    assert len(study.methods) == 15 and len(study.training_jobs()) == 30
    cells = list(study.cells())
    assert len({r["case"] for r in cells}) == 118
    assert len(study.evaluation_jobs()) * len(cells) == 4130
    assert all(spec.epochs == 1500 for spec in study.controls.values())
    assert max(c["stages"] for c in Study(tmp_path, True).cells()) == 7


def example(study):
    cases = [
        dict(case=f"c{i}", tier="main", cell=i // 2, orders=24, stages=3, rho=1.0, due=1.5)
        for i in range(4)
    ]
    scores = []
    for m, s in study.evaluation_jobs():
        for i, c in enumerate(cases):
            hit = 12
            if m == "paired_ppo":
                hit += [1, 0, 0, -1][i] if s == 11 else [1, 0, 0, 0][i]
            scores.append(dict(method=m, seed=s, case=c["case"], orders=24, completed=hit))
    return cases, scores


def test_seed_means_exact_ties_and_stratification(tmp_path):
    s = Study(tmp_path)
    cases, scores = example(s)
    ranks, pairs, _, _ = rank_panel(s, cases, scores, 200, 11)
    r = next(x for x in pairs if x["other"] == "six_arrival")
    assert Fraction(r["exact"]) == Fraction(1, 144)
    assert (r["wins"], r["ties"], r["losses"], r["superior"]) == (1, 2, 1, False)
    assert r["ci_low"] <= r["delta"] <= r["ci_high"]
    assert ranks[0]["method"] == "paired_ppo"
    flat = [dict(row, completed=12) for row in scores]
    _, pairs, _, _ = rank_panel(s, cases, flat, 100, 11)
    assert all(
        (x["ties"], x["ci_low"], x["ci_high"], x["wilcoxon_p_unadjusted"]) == (4, 0, 0, 1) for x in pairs
    )


@pytest.mark.parametrize("variant", ["missing", "duplicate", "pilot_seed", "wrong_orders"])
def test_reject_incomplete_or_foreign_units(tmp_path, variant):
    s = Study(tmp_path)
    cases, scores = example(s)
    if variant == "missing":
        scores.pop()
    elif variant == "duplicate":
        scores.append(scores[0])
    elif variant == "pilot_seed":
        scores[0] = dict(scores[0], seed=1)
    else:
        scores[0] = dict(scores[0], orders=48)
    with pytest.raises(ValueError):
        rank_panel(s, cases, scores, 100, 11)


def test_damaged_cache_is_refused(tmp_path):
    import json

    p = tmp_path / "result.json"
    identity = {"model": "a", "case": "b"}
    write_record(p, identity, {"orders": 24})
    assert checked_record(p, identity) == {"orders": 24}
    with pytest.raises(ValueError):
        checked_record(p, dict(identity, case="other"))
    contents = json.loads(p.read_text())
    contents["data"]["orders"] = 23
    p.write_text(json.dumps(contents))
    with pytest.raises(ValueError):
        checked_record(p, identity)


@pytest.mark.parametrize(("tier", "orders", "stages"), [("long", 192, 3), ("layout", 48, 7)])
def test_selected_policy_on_late_large_shop_decision(tmp_path, tier, orders, stages):
    import torch
    from agent.paired_dispatch import PairedDispatchActor
    from configs.experiment import config, environment_config
    from environment.public import SchedulingEnv
    from paper_study.design import case_instance

    study = Study(tmp_path)
    row = next(c for c in study.cells() if (c["tier"], c["orders"], c["stages"]) == (tier, orders, stages))
    # Use the formal shapes with a separate engineering stream.
    probe = dict(row, group=100 + row["group"], case="engineering-shape-probe")
    env = SchedulingEnv(case_instance(study, probe), environment_config(config()))
    while not env.done:
        state = env.public_state()
        if len(state.status) >= orders // 2 and len(state.raw_actions) > 1:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(71)
                action = PairedDispatchActor(study.spec("paired_ppo")).eval().act_public(state)
            before = env.step_count
            env.step(action)
            assert env.step_count == before + 1
            return
        env.step(env.candidate_actions()[0])
    pytest.fail("The engineering shop never exposed a contested late decision")
