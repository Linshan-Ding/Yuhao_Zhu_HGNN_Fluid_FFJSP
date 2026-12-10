"""Paired prior departures, unchanged published evidence and a sealed, resumable evaluation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prior_shift_design as design
import run_prior_shift as runner
from fixed_head_design import CONTROL
from paper_study.design import Study, read, stream_hash
from paper_study.reporting import rank_panel
from prior_shift_design import (
    FORMAL,
    SHIFT,
    IndependentPlanners,
    ShiftPanel,
    catalog,
    diagnostics,
    imported_scores,
    product_shares,
    registered_streams,
    replicate_decision,
    shift_instance,
    shift_rows,
)

from configs.experiment import config, environment_config
from data.generator import build_instance, capacity_unit_load, route_minimum
from environment.public import SchedulingEnv

DOMAIN = SHIFT["panel_domain"]


def family(rows, block, replicate):
    return {
        r["condition"]: (r, shift_instance(r, DOMAIN))
        for r in rows
        if (r["block"], r["replicate"]) == (block, replicate)
    }


def test_catalog_is_the_published_generator_draw():
    for seed in range(5):
        new = catalog(np.random.default_rng(seed), 3, 3, 2, (4, 30), 0.8)
        old = build_instance(
            np.random.default_rng(seed),
            instance_id="x",
            tier="x",
            product_count=3,
            stage_count=3,
            machines_per_stage=(2, 2, 2),
            order_count=48,
            proc_time_range=(4, 30),
            eligibility_prob=0.8,
            ddt=1.0,
            mean_interarrival=1.0,
            ddt_spread=(0.9, 1.1),
            target_rho=1.3,
            due_factor=1.5,
        ).proc_times
        np.testing.assert_array_equal(new, old)


def test_each_departure_changes_its_own_factor_only():
    rows = shift_rows()
    assert len(rows) == 120 and len({r["case"] for r in rows}) == 120
    for block, replicate in ((0, 0), (1, 7)):
        cases = family(rows, block, replicate)
        assert list(cases) == SHIFT["conditions"]
        control_row, control = cases["control"]
        route = route_minimum(control.proc_times, 3, 3)

        def jitter(row, shop):
            return (shop.due_dates - shop.arrival_times) / (route[shop.order_product] * row["due"])

        for condition, (row, shop) in cases.items():
            np.testing.assert_array_equal(shop.proc_times, control.proc_times)
            np.testing.assert_allclose(jitter(row, shop), jitter(control_row, control), rtol=1e-12)
            same_mix = np.array_equal(shop.order_product, control.order_product)
            assert same_mix == (condition != "skew")
            ratio = shop.arrival_times / control.arrival_times
            if condition in ("control", "allowance", "load", "skew"):
                np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
            if condition == "load":
                assert ratio[0] == pytest.approx(1.3 / 2.0, rel=1e-12)
            if condition == "allowance":
                assert row["due"] == SHIFT["blocks"][block]["allowance"]
            if condition == "drift":
                gaps = np.diff(np.r_[0.0, shop.arrival_times]) / np.diff(np.r_[0.0, control.arrival_times])
                np.testing.assert_allclose(gaps[:24], 1 / 0.75, rtol=1e-9)
                np.testing.assert_allclose(gaps[24:], 1 / 1.5, rtol=1e-9)


def test_skew_keeps_the_true_load_and_draws_the_registered_shares():
    tops = []
    for row in shift_rows():
        if row["condition"] != "skew":
            continue
        shop = shift_instance(row, DOMAIN)
        shares = product_shares(row, DOMAIN)
        assert sorted(shares) == sorted(SHIFT["skew_shares"])
        unit = capacity_unit_load(shop.proc_times, 3, 3, shares)
        assert unit / shop.meta["mean_interarrival"] == pytest.approx(1.3, rel=1e-12)
        tops.append(np.bincount(shop.order_product, minlength=3)[np.argmax(shares)] / 48)
    assert 0.55 < np.mean(tops) < 0.65


def test_realized_departures_match_the_registration():
    rows = shift_rows()
    stats = {}
    for row in rows:
        d = diagnostics(row, shift_instance(row, DOMAIN), DOMAIN)
        stats.setdefault(row["condition"], []).append(d)

    def mean(condition, key):
        return np.mean([d[key] for d in stats[condition]])

    assert mean("burst", "count_dispersion") > 1.5 * mean("control", "count_dispersion")
    assert mean("burst", "gap_scv") > 1.5 * mean("control", "gap_scv")
    assert 1.6 < mean("drift", "rate_ratio") < 2.6 and 0.7 < mean("control", "rate_ratio") < 1.4
    assert 0.55 < mean("skew", "top_share") < 0.65
    assert 1.8 < mean("load", "realized_load") < 2.3 and 1.15 < mean("control", "realized_load") < 1.5
    for block, values in enumerate(SHIFT["blocks"]):
        allowance = [d["allowance"] for d in stats["allowance"] if d["block"] == block]
        control = [d["allowance"] for d in stats["control"] if d["block"] == block]
        assert np.mean(allowance) == pytest.approx(values["allowance"], rel=0.02)
        assert np.mean(control) == pytest.approx(values["due"], rel=0.02)


def test_public_state_sees_neither_the_condition_nor_the_due_factor():
    cases = family(shift_rows(), 1, 3)
    seen = set()
    for row, shop in cases.values():
        env = SchedulingEnv(shop, environment_config(config()))
        while env.public_state().instance.order_count < 2:
            env.step(env.candidate_actions()[0])
        public = env.public_state()
        assert public.instance.meta == {"DDT": env.t_ref, "schema_version": "schedule-data-1"}
        seen.add(env.t_ref)
    assert len(seen) == 1


def test_new_domains_and_streams_are_unused():
    base = Study(FORMAL)
    spec = base.recipe["actor"]
    used = {
        base.settings["panel_domain"],
        base.settings["smoke"]["panel_domain"],
        read(ROOT / "configs/fixed_head_ablation.json")["independent_panel_domain"],
        read(ROOT / "configs/fixed_head_ablation.json")["independent_smoke_domain"],
        spec["calibration_domain"],
        *(spec["generated_domain"] + 101 * s for s in set(base.seeds + base.recipe["training_seeds"])),
    }
    domains = {SHIFT["panel_domain"], SHIFT["smoke_domain"]}
    assert len(domains) == 2 and not domains & used
    streams = [stream_hash(shift_instance(r, DOMAIN)) for r in shift_rows()]
    streams += [stream_hash(shift_instance(r, SHIFT["smoke_domain"])) for r in shift_rows(True)]
    assert len(set(streams)) == len(streams) == 132
    assert not set(streams) & registered_streams()


def test_replicate_rule_reads_cost_only():
    hour = 3600.0
    even = dict.fromkeys(SHIFT["conditions"], 0.0)
    assert replicate_decision(even)["replicates"] == 10
    per = dict.fromkeys(SHIFT["conditions"], 0.45 * hour / 6)
    assert (replicate_decision(per)["replicates"], replicate_decision(per)["dropped"]) == (8, [])
    per = dict.fromkeys(SHIFT["conditions"], 0.6 * hour / 6)
    assert replicate_decision(per)["replicates"] == 6
    per = dict(dict.fromkeys(SHIFT["conditions"], 0.6 * hour / 5), drift=0.2 * hour)
    choice = replicate_decision(per)
    assert (choice["replicates"], choice["dropped"], choice["within_budget"]) == (6, ["drift"], True)
    assert "drift" not in choice["conditions"] and len(choice["conditions"]) == 5
    per = dict(dict.fromkeys(SHIFT["conditions"], 0.9 * hour / 5), drift=0.1 * hour)
    choice = replicate_decision(per)
    assert (choice["replicates"], choice["dropped"], choice["within_budget"]) == (6, ["drift"], False)
    with pytest.raises(ValueError):
        replicate_decision({"control": 1.0})


def test_independent_roster_reproduces_the_published_comparison(tmp_path):
    study = IndependentPlanners(tmp_path)
    assert list(study.methods)[:2] == ["paired_ppo", CONTROL] and len(study.methods) == 7
    assert len(study.evaluation_jobs()) == 9
    plan = study.plan()
    assert (plan["new_episodes"], plan["archived_scores"], plan["total_scores"]) == (450, 360, 810)
    cases = read(design.FIXED_HEAD / "independent/panel/manifest.json")["cases"]
    scores = imported_scores(cases)
    assert len(scores) == 360
    # Stand-ins for the new arms: copies of the fixed head, so their effects are known exactly.
    scores += [
        dict(r, method=m) for m in design.INDEPENDENT["methods"] for r in scores if r["method"] == CONTROL
    ]
    seed, draws = design.DESIGN["statistics"]["bootstrap_seed"], design.DESIGN["statistics"]["bootstrap_draws"]
    ranks, effects, _, _ = rank_panel(study, cases, scores, draws, seed)
    runner.same_published_comparison(ranks, effects)
    untrained = rank_panel(design.roster(list(study.methods), CONTROL), cases, scores, draws, seed)[1]
    assert {e["other"] for e in untrained if e["delta"] == 0} == set(design.INDEPENDENT["methods"])
    with pytest.raises(ValueError):
        runner.same_published_comparison(ranks, [dict(e, wins=e["wins"] + 1) for e in effects])


def test_outputs_stay_out_of_published_and_frozen_folders(tmp_path):
    for folder in ("docs/paired-paper/prior-shift", "data/instances/x", "result/paired_paper/x", ".git/x"):
        with pytest.raises(ValueError):
            runner.check_output(ROOT / folder)
    runner.check_output(tmp_path / "supplement")


def test_smoke_pipeline_is_sealed_resumable_and_verified(tmp_path):
    root = tmp_path / "shift"
    root.mkdir()
    study = ShiftPanel(root, smoke=True)
    methods = ["SPT", "EDD"]
    manifest = runner.register("shift", study, produce=True)
    rows = runner.cases("shift", study, produce=True)
    assert len(rows) == 12 and runner.cases("shift", study, produce=False) == rows
    token = runner.object_hash([manifest, runner.digest(study.panel / "manifest.json")])
    jobs = [(m, 0, row, token) for m in methods for row in rows]
    first = runner.evaluate("shift", study, True, jobs[:5], 1, 30, None)
    assert (first["done"], first["remaining"]) == (5, 0)
    second = runner.evaluate("shift", study, True, jobs, 1, 30, None)
    assert second["done"] == len(jobs) - 5
    result, tables = runner.report("shift", study, root, methods=methods)
    assert result["replayed_episodes"] == 24 and len(tables["seed_scores"]) == 24
    assert {e["tier"] for e in tables["condition_effects"]} == set(SHIFT["conditions"])
    assert runner.report("shift", study, root, verify_only=True, methods=methods)[0] == result
    record = root / "evaluations/EDD/s0" / (rows[0]["case"] + ".json")
    data = json.loads(record.read_text())
    data["data"]["score"]["completed"] += 1
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runner.report("shift", study, root, verify_only=True, methods=methods)
    with pytest.raises(ValueError):
        runner.register("shift", ShiftPanel(root, smoke=False), produce=True)
