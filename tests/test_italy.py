import numpy as np

from epibench import italy


def test_covers_every_day_from_first_to_last_publication(italy_data):
    assert str(italy_data.dates[0]) == "2020-02-24"
    assert str(italy_data.dates[-1]) == "2025-01-08"
    assert len(italy_data.dates) == 1781


def test_first_day_values(italy_data):
    first = {name: values[0] for name, values in italy_data.counts.items()}
    assert first == {"home": 94, "ward": 101, "icu": 26, "recovered": 1, "deaths": 7}


def test_fractions_divide_by_population(italy_data):
    np.testing.assert_allclose(italy_data.fractions("icu"), italy_data.counts["icu"] / 6e7)


def test_cumulative_series_are_counts_not_rates(italy_data):
    """Deaths are cumulative: revised down at times, but far above their start at the end."""
    deaths = italy_data.counts["deaths"]
    assert deaths[-1] > 100 * deaths[0]
    assert np.sum(np.diff(deaths) < 0) <= 10
