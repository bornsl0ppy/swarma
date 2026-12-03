import pandas as pd
import pytest

from swarms.trading.execution import MarketData, run
from swarms.trading.references import reference_returns
from swarms.trading.window_manifest import WindowDefinition
from tests.test_execution import market, signals
from tests.test_window_manifest import definition_data


@pytest.mark.parametrize("timestamp_bounds", [False, True])
@pytest.mark.parametrize("consumer", ["execution", "references"])
def test_manifest_utc_bounds_match_existing_date_bounds(consumer, timestamp_bounds):
    definition = WindowDefinition.model_validate(definition_data() | {
        "holdout_start": "2024-01-03T00:00:00Z", "cutoff": "2025-01-03T00:00:00Z",
    })
    fixture = market(symbols=tuple(f"C{coin:02d}" for coin in range(9)))
    data = MarketData(**{name: fixture[name] for name in
                        ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    start, end = definition.search_start, definition.holdout_start
    if timestamp_bounds:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
    if consumer == "execution":
        entries = signals(("C00", "2024-01-01T01:00Z", 1))
        baseline = run(data, entries, start=start.date(), end=end.date(), horizon=2, settings=definition.settings)
        measured = run(data, entries, start=start, end=end, horizon=2, settings=definition.settings)
        assert measured == baseline
    else:
        baseline = reference_returns(data, start=start.date(), end=end.date(), settings=definition.settings)
        measured = reference_returns(data, start=start, end=end, settings=definition.settings)
        pd.testing.assert_frame_equal(measured, baseline)
