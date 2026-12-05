"""Isolation of the learned head, exact pairing, and reuse of the published study."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fixed_head_design import CONTROL, MAIN, PUBLICATION, Supplement, archived_scores
from paper_study.design import Study, case_instance, read, stream_hash
from paper_study.reporting import rank_panel
from run_fixed_head_ablation import execute

from agent import fixed_posterior_head, paired_dispatch
from agent.experience_graph import pack
from agent.fixed_posterior_head import FixedPosteriorHead
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.interfaces import Dispatch, Wait
from environment.public import SchedulingEnv
from result.storage import read_csv


def contested_state():
    base = Study(PUBLICATION)
    env = SchedulingEnv(load_instance_csv(base.anchor), environment_config(config()))
    while len(env.candidate_actions()) < 2:
        env.step(env.candidate_actions()[0])
    return env.public_state()


def test_fixed_head_matches_neutral_network_and_identical_posterior_work(monkeypatch):
    spec = Study(PUBLICATION).spec(MAIN)
    main = paired_dispatch.PairedDispatchActor(spec).eval()
    actor = FixedPosteriorHead(spec)
    with torch.no_grad():
        for parameter in main.parameters():
            parameter.zero_()
    state = contested_state()
    evidence = []
    real_frame = paired_dispatch.evidence_frame

    def capture(public, settings):
        result = real_frame(public, settings)
        evidence.append(result)
        return result

    monkeypatch.setattr(paired_dispatch, "evidence_frame", capture)
    monkeypatch.setattr(fixed_posterior_head, "evidence_frame", capture)
    assert actor.act_public(state) == main.act_public(state)
    (physical, work), (other, main_work) = evidence
    np.testing.assert_array_equal(physical, other)
    assert work == main_work > 0
    random = np.random.default_rng(7).normal(size=(19, 37)).astype(np.float32)
    random[:, 36] = 0
    random[0, 36] = 1
    random[:, 35] = random[:, 34] - abs(random[:, 35])
    with torch.no_grad():
        for frame in (physical, random):
            logits = main.outputs(*pack([frame]))[0][0].numpy()
            np.testing.assert_allclose(actor.scores(frame), logits, atol=1e-6)
    with pytest.raises(ValueError):
        FixedPosteriorHead(dict(spec, policy="mean_return"))


def test_all_legal_actions_wait_ties_and_public_order_ids(monkeypatch):
    actor = FixedPosteriorHead(Study(PUBLICATION).spec(MAIN))
    state = replace(
        contested_state(),
        original_ids=np.array([47, 83]),
        raw_actions=((0, 3, 1), (-1, -1, -1), (0, 2, 0)),
    )
    frame = np.zeros((3, 37), dtype=np.float32)
    monkeypatch.setattr(fixed_posterior_head, "evidence_frame", lambda *_: (frame, 0))
    assert actor.act_public(state) == Dispatch(83, 3)
    frame[1, 34:36] = 1
    assert actor.act_public(state) == Wait()
    frame[2, 34:36] = 2
    assert actor.act_public(state) == Dispatch(47, 2)
    monkeypatch.setattr(
        fixed_posterior_head, "evidence_frame", lambda *_: pytest.fail("forced action")
    )
    assert actor.act_public(replace(state, raw_actions=((-1, -1, -1),))) == Wait()
    with pytest.raises(ValueError):
        actor.act_public(replace(state, raw_actions=()))
    with pytest.raises(ValueError):
        actor.act_public(state.instance)


def test_complete_roster_preserves_all_published_units_and_effects(tmp_path):
    study = Supplement(tmp_path)
    original = Study(PUBLICATION)
    assert study.methods == {**original.methods, CONTROL: study.methods[CONTROL]}
    assert (
        len(study.methods) == 16
        and sum(a["role"] == "ablation" for a in study.methods.values()) == 3
    )
    assert (
        study.training_jobs() == original.training_jobs()
        and len(study.training_jobs()) == 30
    )
    assert study.new_jobs() == [(CONTROL, 0)] and len(study.evaluation_jobs()) == 36
    assert (study.plan()["new_episodes"], study.plan()["total_scores"]) == (118, 4248)
    cases = list(study.cells())
    scores = archived_scores(cases)
    # Add a known equal-to-SPT control to independently check the seed and pairing convention.
    scores += [dict(r, method=CONTROL) for r in scores if r["method"] == "SPT"]
    ranks, pairs, _, _ = rank_panel(
        study, cases, scores, 20, study.settings["bootstrap_seed"]
    )
    old = {
        (r["tier"], r["method"]): r["exact"]
        for r in read_csv(PUBLICATION / "paper_assets/ranking.csv")
    }
    assert {
        (r["tier"], r["method"]): r["exact"] for r in ranks if r["method"] != CONTROL
    } == old
    for row in (r for r in pairs if r["other"] == CONTROL):
        assert dict(row, other="SPT") == next(
            r for r in pairs if r["other"] == "SPT" and r["tier"] == row["tier"]
        )


def test_independent_confirmation_uses_distinct_cases_and_original_training_seeds(
    tmp_path,
):
    study = Supplement(tmp_path, panel_name="independent")
    cases = list(study.cells())
    assert len(cases) == 90 and study.plan()["new_episodes"] == 360
    assert study.evaluation_jobs() == [(MAIN, s) for s in (11, 12, 13)] + [(CONTROL, 0)]
    original = read(Study(PUBLICATION).panel / "manifest.json")["cases"]
    new_streams = {stream_hash(case_instance(study, row)) for row in cases}
    assert len(new_streams) == 90 and new_streams.isdisjoint(
        r["stream"] for r in original
    )
    assert {r["tier"] for r in cases} == {"main"}
    smoke = Supplement(tmp_path, panel_name="independent", sample=True)
    assert new_streams.isdisjoint(
        stream_hash(case_instance(smoke, r)) for r in smoke.cells()
    )


def test_published_smoke_needs_no_weights_replays_and_refuses_corruption(
    tmp_path, monkeypatch
):
    study = Supplement(tmp_path / "supplement", sample=True)
    missing_weights = Study(tmp_path / "absent_model_run")
    result = execute(study, missing_weights)
    assert (
        result["imported"],
        result["replayed_episodes"],
        result["total_scores"],
    ) == (70, 2, 72)
    assert result["timing_samples"] == 10 and not missing_weights.root.exists()
    monkeypatch.setattr(
        FixedPosteriorHead, "act_public", lambda *_: pytest.fail("recomputed policy")
    )
    assert (
        execute(study, missing_weights)
        == execute(study, missing_weights, verify_only=True)
        == result
    )
    score_path = study.root / "paper_assets/seed_scores.csv"
    original = score_path.read_bytes()
    score_path.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        execute(study, missing_weights, verify_only=True)
    score_path.write_bytes(original)
    trace = next((study.root / "evaluations" / CONTROL / "s0").glob("*.json"))
    trace.unlink()
    with pytest.raises(FileNotFoundError):
        execute(study, missing_weights, verify_only=True)
