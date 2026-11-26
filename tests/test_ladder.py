import numpy as np
import pytest

from epibench import ladder
from epibench import sidarthe as sd


@pytest.fixture(scope="module")
def reference():
    return ladder.sidarthe_reference()


def test_six_rungs_from_three_to_eight_compartments():
    assert sorted(ladder.RUNGS) == [3, 4, 5, 6, 7, 8]
    for size, rung in ladder.RUNGS.items():
        assert len(rung.compartments) == size


def test_every_rung_partitions_sidarthe():
    for rung in ladder.RUNGS.values():
        members = sorted(c for group in rung.groups.values() for c in group)
        assert members == sorted(sd.COMPARTMENTS)


def test_each_rung_splits_exactly_one_compartment_of_the_rung_below():
    for size in range(4, 9):
        coarse = {frozenset(g) for g in ladder.RUNGS[size - 1].groups.values()}
        fine = {frozenset(g) for g in ladder.RUNGS[size].groups.values()}
        split = coarse - fine
        assert len(split) == 1
        assert sum(1 for g in fine - coarse if g <= next(iter(split))) == 2


def test_icu_does_not_transmit():
    assert "ICU" not in ladder.RUNGS[7].infectious
    assert "T" not in ladder.RUNGS[8].infectious


def test_rung_rhs_conserves_population():
    rng = np.random.default_rng(0)
    for rung in ladder.RUNGS.values():
        x = rng.dirichlet(np.ones(rung.size))
        k = rng.uniform(0, 0.5, len(rung.channels))
        assert abs(sum(rung.rhs(x, k))) < 1e-15


def test_sidarthe_rung_reproduces_the_sidarthe_equations():
    """With the identity grouping, the rung machinery must give the model itself."""
    rng = np.random.default_rng(1)
    y, r = rng.dirichlet(np.ones(8)), rng.uniform(0, 0.5, 17)
    rung = ladder.RUNGS[8]
    k = rung.effective_rates(y[None, :], r[None, :])[0]
    np.testing.assert_allclose(rung.rhs(y, k), sd.rhs(y, r), rtol=1e-12, atol=1e-16)


def test_rate_table_is_exact_at_jumps_and_right_continuous(reference):
    rung = ladder.RUNGS[8]
    table = ladder.rate_table(rung, reference)
    jump = table.jumps[0]
    before, at = table(jump - 1e-9), table(jump)
    assert not np.allclose(before, at)                          # a real jump, not smeared
    np.testing.assert_allclose(table(jump + 1e-9), at, rtol=1e-12)
    assert table(np.array([0.0, jump])).shape == (2, len(rung.channels))


def test_effective_rates_are_finite_and_nonnegative(reference):
    for rung in ladder.RUNGS.values():
        values = ladder.rate_table(rung, reference).values
        assert np.isfinite(values).all() and values.min() >= 0


def test_every_rung_reproduces_the_merged_sidarthe_trajectory(reference):
    """Exact merging: each rung's own ODE gives the merged SIDARTHE sums."""
    t = np.arange(0.0, ladder.T_END + 1)
    at_t = np.searchsorted(reference[0], t, side="right") - 1
    for rung in ladder.RUNGS.values():
        truth = ladder.ground_truth(rung, t, reference)
        merged = rung.merge(reference[1][at_t])
        error = np.abs(truth.states - merged) / merged.max(axis=0)
        assert error.max() < 1e-5, rung.label


def test_ground_truth_conserves_population(reference):
    t = np.arange(0.0, ladder.T_END + 1)
    for rung in ladder.RUNGS.values():
        states = ladder.ground_truth(rung, t, reference).states
        assert np.abs(states.sum(axis=1) - 1).max() < 1e-9
        assert states.min() > -1e-12
