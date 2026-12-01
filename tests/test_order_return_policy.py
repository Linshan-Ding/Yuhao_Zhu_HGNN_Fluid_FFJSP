import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from order_return_ppo import CreditedRollout, training_targets

from agent.query_dispatch import ADVISER
from agent.return_advantage import DispatchAdvantageActor, reference_indices
from agent.return_advantage_features import WIDTH, pack
from agent.tree_baseline import conservative_choice
from agent.tree_dispatch import ERROR, LOW, MASK, MEAN


def spec():
    return json.loads((ROOT / "configs/drl_rounds/r13.json").read_text(encoding="utf-8"))


def test_learned_order_heads_respect_the_reference_and_mask():
    torch.manual_seed(31)
    model = DispatchAdvantageActor(spec()).eval()
    frames = [np.random.default_rng(k).normal(size=(k, WIDTH)).astype("float32") for k in (2, 5, 3)]
    for f in frames:
        f[:, [ADVISER, MASK, MEAN, ERROR, LOW]] = 0
        f[0, ADVISER] = 1
    frames[1][2:4, [MASK, MEAN, ERROR, LOW]] = [1, 0.75, 0.125, 0.25]
    frames[1][2:4, 106] = [0.125, 0.5]
    frames[2][1, [MASK, MEAN, ERROR, LOW]] = [1, 0.25, 0, 0.25]
    x, mask = pack(frames)
    expected = [conservative_choice(f) for f in frames]
    assert expected == [0, 3, 1]
    with torch.no_grad():
        assert reference_indices(x, mask).tolist() == expected
        assert model(x, mask)[0].argmax(1).tolist() == expected
        model.order_gain.weight.normal_(std=0.2)
        model.actor.weight.normal_(std=0.2)
        model.projection.weight.normal_(std=0.1)
        scores = {}
        for view in ("deep", "cohort_only", "actor_only", "prior_only"):
            model.view = view
            logits, _, _, _, gains = model.outputs(x, mask)
            assert torch.all(logits[~mask] < -1e8)
            assert torch.all(gains[torch.arange(len(frames)), expected] == 0)
            scores[view] = logits[mask]
        torch.testing.assert_close(
            scores["deep"] - scores["actor_only"], scores["cohort_only"] - scores["prior_only"]
        )
        assert not torch.allclose(scores["deep"], scores["actor_only"])
        assert not torch.allclose(scores["deep"], scores["cohort_only"])


def test_returns_keep_future_orders_and_use_each_stream_order_count():
    frame = np.zeros((2, WIDTH), dtype="float32")
    rows = []
    for group, orders in (("fixed", 24), ("generated", 96)):
        for sign in (1, -1):
            trace = [[frame, 0, -0.3, 0.0, 0.0], [frame, 1, -0.8, 0.0, 0.0]]
            credit = SimpleNamespace(
                completed=12 + sign,
                reference_completed=12,
                contested_choices=[(0, 0), (2, 1)],
                gains=[0, 0, sign],
                decisions=[{"step": 2, "arrived_gain": -sign, "future_gain": 2 * sign}],
            )
            rows.append(CreditedRollout(group, orders, trace, credit))
    data = training_targets(rows, spec())
    np.testing.assert_allclose(data["value"].numpy(), np.repeat([0.25, -0.25, 0.0625, -0.0625], 2))
    np.testing.assert_array_equal(data["cohort"].numpy()[1::2], [[-1, 2], [1, -2], [-1, 2], [1, -2]])
    rows[0].credit.decisions[0]["future_gain"] = 0
    with pytest.raises(ValueError, match="do not balance"):
        training_targets(rows, spec())
