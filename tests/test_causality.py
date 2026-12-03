import numpy as np
import pandas as pd
import pytest

from swarms.trading.causality import align_available, assert_causal
from tests.legacy_signals import SIGNAL_FN


def test_causal_harness_rejects_a_signal_that_reads_the_next_close():
    prices = pd.DataFrame({"close": np.arange(20.) + 100},
                          index=pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC"))
    with pytest.raises(AssertionError):
        assert_causal(lambda inputs: inputs["prices"]["close"].shift(-1), {"prices": prices})


@pytest.mark.parametrize("strategy", SIGNAL_FN)
def test_legacy_signals_pass_perturbation_and_truncation(strategy):
    close = 100 * np.exp(np.random.default_rng(71).normal(0, .005, 120).cumsum())
    prices = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * .99, "close": close},
                          index=pd.date_range("2024-01-01", periods=120, freq="h", tz="UTC"))
    assert_causal(lambda inputs: SIGNAL_FN[strategy](inputs["prices"], 10), {"prices": prices})


def test_harness_actually_changes_future_cross_coin_rankings():
    prices = pd.DataFrame(np.tile([1., 2., 3.], (20, 1)), columns=["a", "b", "c"],
                          index=pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC"))
    seen = []

    def ranks(inputs):
        result = inputs["prices"].rank(axis=1)
        if len(result) == len(prices):
            seen.append(result)
        return result

    assert_causal(ranks, {"prices": prices}, checkpoints=3)
    assert any(not ranks.equals(seen[0]) for ranks in seen[1:])


def test_asof_inputs_respect_publication_delay_and_symbol():
    observations = pd.DataFrame({
        "symbol": ["A", "A", "B"],
        "available_at": pd.to_datetime(["2024-01-01T00:05Z", "2024-01-01T01:05Z", "2024-01-01T00:05Z"]),
        "open_interest": [10, 99, 20],
    })
    decisions = pd.DataFrame({
        "symbol": ["A", "B", "A", "A"],
        "decision_time": pd.to_datetime(["2024-01-01T01:00Z", "2024-01-01T01:00Z",
                                         "2024-01-01T00:00Z", "2024-01-01T01:05Z"]),
    })
    aligned = align_available(observations, decisions, ["open_interest"])
    assert aligned["open_interest"].iloc[:2].tolist() == [10, 20]
    assert pd.isna(aligned["open_interest"].iloc[2])
    assert aligned["open_interest"].iloc[3] == 99


def test_known_funding_interval_never_uses_a_later_settlement():
    funding = pd.DataFrame({
        "symbol": ["A", "A"],
        "settlement_time": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T04:00Z"]),
        "available_at": pd.to_datetime(["2024-01-01T00:01Z", "2024-01-01T04:01Z"]),
        "interval_hours": [8, 4],
    })
    decisions = pd.DataFrame({"symbol": ["A", "A"],
                              "decision_time": pd.to_datetime(["2024-01-01T04:00Z", "2024-01-01T05:00Z"])})
    known = align_available(funding, decisions, ["settlement_time", "interval_hours"])
    predicted = known["settlement_time"] + pd.to_timedelta(known["interval_hours"], unit="h")
    assert predicted.eq(pd.Timestamp("2024-01-01T08:00Z")).all()
    funding.loc[1, "interval_hours"] = 1
    changed = align_available(funding, decisions, ["settlement_time", "interval_hours"])
    assert changed["interval_hours"].tolist() == [8, 1]


def positive_closes():
    return pd.DataFrame(100 * np.exp(np.random.default_rng(1).normal(0, .01, (200, 3)).cumsum(axis=0)),
                        index=pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC"), columns=list("ABC"))


@pytest.mark.parametrize("seed", range(4))
def test_harness_rejects_a_rank_that_reads_the_next_boolean_membership(seed):
    close = positive_closes()
    membership = close.notna()
    membership.loc[membership.index >= membership.index[120], "C"] = False

    def leaky(inputs):
        tomorrow = inputs["membership"].shift(-1).fillna(inputs["membership"]).astype(bool)
        return inputs["close"].where(tomorrow).rank(axis=1, pct=True)

    with pytest.raises(AssertionError):
        assert_causal(leaky, {"close": close, "membership": membership}, seed=seed)


@pytest.mark.parametrize("seed", range(4))
def test_harness_rejects_signals_that_read_only_the_sign_or_absence_of_the_next_value(seed):
    close = positive_closes()
    with pytest.raises(AssertionError):
        assert_causal(lambda inputs: inputs["close"].shift(-1).fillna(1).gt(0), {"close": close}, seed=seed)
    flows = close * 0
    with pytest.raises(AssertionError):
        assert_causal(lambda inputs: inputs["flows"].shift(-1).fillna(0).eq(0), {"flows": flows}, seed=seed)
    with pytest.raises(AssertionError):
        assert_causal(lambda inputs: inputs["close"].shift(-1).isna() & inputs["close"].notna(), {"close": close}, seed=seed)


@pytest.mark.parametrize("seed", range(4))
def test_harness_rejects_a_leak_that_starts_only_after_a_long_warmup(seed):
    close = positive_closes()
    with pytest.raises(AssertionError):
        assert_causal(lambda inputs: inputs["close"].A.shift(-1).where(inputs["close"].index >= close.index[185]),
                      {"close": close}, seed=seed)


def published_observations():
    observed = pd.date_range("2024-01-01", periods=120, freq="h", tz="UTC")
    return pd.DataFrame({"available_at": observed + pd.Timedelta(minutes=30), "value": np.arange(120.) + 1}, index=observed)


def as_of(observations):
    decisions = pd.DataFrame({"symbol": "A", "decision_time": observations.index})
    aligned = align_available(observations.assign(symbol="A"), decisions, ["value"])
    return pd.Series(aligned.value.to_numpy(), index=observations.index)


@pytest.mark.parametrize("seed", range(4))
def test_harness_rejects_values_read_before_their_publication_clock(seed):
    observations = published_observations()
    assert_causal(lambda inputs: as_of(inputs["metrics"]), {"metrics": observations}, seed=seed)
    observations["available_at"] += pd.Timedelta(hours=2)
    with pytest.raises(AssertionError):
        assert_causal(lambda inputs: as_of(inputs["metrics"].assign(available_at=inputs["metrics"].index)),
                      {"metrics": observations}, seed=seed)


@pytest.mark.parametrize("seed", range(4))
def test_harness_rejects_a_feature_built_from_a_later_publication_clock(seed):
    observations = published_observations()

    def delay_of_next(inputs):
        frame = inputs["metrics"]
        return ((frame.available_at.shift(-1) - frame.index.to_series()) / pd.Timedelta(hours=1)).fillna(1.5)

    with pytest.raises(AssertionError):
        assert_causal(delay_of_next, {"metrics": observations}, seed=seed)
