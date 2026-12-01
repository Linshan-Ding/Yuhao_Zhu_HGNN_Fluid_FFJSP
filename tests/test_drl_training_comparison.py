"""Every compared curve point needs three independent, fully settled training outcomes."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from plot_drl_training_comparison import aligned_means, order_count


def test_unequal_lengths_use_three_seeds_at_each_trailing_endpoint():
    means, trailing = aligned_means({1: [12, 6, 24, 20], 2: [18, 12, 6], 3: [6, 18]}, window=2)
    np.testing.assert_allclose(means, [50, 50])
    np.testing.assert_allclose(trailing, [50])
    with pytest.raises(ValueError, match='three'):
        aligned_means({1: [12, 6], 2: [4, 8]}, window=2)
    with pytest.raises(ValueError, match='Insufficient'):
        aligned_means({1: [12], 2: [4, 8], 3: [4, 8]}, window=2)


def test_terminal_counts_reject_missing_orders_nan_and_invalid_longer_series():
    for i in range(25):
        assert order_count(i/24) == i
    for bad in (float('nan'), float('inf'), .55, -1/24, 25/24):
        with pytest.raises(ValueError):
            order_count(bad)
    with pytest.raises(ValueError, match='integer'):
        aligned_means({1: [12, 6, float('nan')], 2: [4, 8], 3: [4, 8]}, window=2)


def test_weight_and_exploration_contrasts_keep_the_same_random_draw_paired():
    from audit_drl_exploration import CONDITIONS, REPEATS, factorial
    rows=[dict(replicate=i,conditions={k:{'completed':v+i%2} for k,v in
          zip(CONDITIONS,(10,12,13,16),strict=True)}) for i in range(REPEATS)]
    means,effects=factorial(rows)
    assert means['initial_early']['mean_orders']==10.5
    for key,expected in (('weights_at_early_noise',3),('weights_at_late_noise',4),('annealing_initial_weights',2),
                         ('annealing_learned_weights',3),('interaction',1)):
        assert effects[key]['mean_orders']==expected
        assert effects[key]['lo']==pytest.approx(expected/24) and effects[key]['hi']==pytest.approx(expected/24)
    with pytest.raises(ValueError,match='duplicate'):
        factorial([rows[0],*rows[:-1]])
