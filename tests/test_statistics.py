from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

import numpy as np
from itertools import combinations
import pandas as pd
import pytest
from scipy.stats import norm

from swarms.trading.statistics import BacktestOverfitting, fit_alpha, fit_alpha_many, frozen_alpha, probability_of_backtest_overfitting, sharpe_lower_bound, sharpe_statistics, sharpe_statistics_many


def test_alpha_removes_exposure_and_preserves_the_planted_mean():
    days = pd.date_range("2020-01-01", periods=120, tz="UTC")
    factor = np.tile([-0.02, -0.01, 0.01, 0.02], 30)
    edge = np.tile([0.002, -0.002, -0.002, 0.002], 30) + 0.001
    factors = pd.DataFrame({"B": factor}, index=days)
    returns = pd.Series(1.7 * factor + edge, index=days)
    fitted = fit_alpha(returns, factors, settings=SETTINGS)
    np.testing.assert_allclose(fitted.alpha, edge, atol=1e-14)
    assert fitted.exposures.to_dict() == pytest.approx({"B": 1.7})
    assert fitted.alpha.mean() == pytest.approx(0.001)


def test_serialized_fixture_alpha_recovers_the_planted_daily_log_return():
    from tests.fixture_window import load_fixture_window

    window = load_fixture_window()
    symbol = window.metadata["cases"]["planted_edge"]
    specification = window.metadata["planted_edge"]
    bars = window.tables["klines"].query("symbol == @symbol").set_index("close_time")
    premium = window.tables["premium_index"].query("symbol == @symbol").set_index("close_time")
    signal = np.sign(premium.close.shift(specification["signal_lag_bars"]))
    scored = bars.open_time.ge(pd.Timestamp(window.metadata["scoring_start"]))
    signal = signal.loc[scored]
    days = bars.loc[scored, "open_time"].dt.floor("D")
    returns = (signal * np.log(bars.loc[scored, "close"] / bars.loc[scored, "open"])).groupby(days).sum()
    truth_factors = window.tables["factors"].set_index("close_time")
    factors = truth_factors.loc[scored, ["market_log_return", "momentum_log_return"]]
    daily_factors = factors.mul(signal, axis=0).groupby(days).sum()

    fitted = fit_alpha(returns, daily_factors, settings=SETTINGS)

    loadings = window.metadata["symbols"][symbol]
    assert len(fitted.alpha) == 60
    assert fitted.exposures.to_dict() == pytest.approx({
        "market_log_return": loadings["market_loading"],
        "momentum_log_return": loadings["momentum_loading"],
    }, rel=0, abs=1e-6)
    np.testing.assert_allclose(fitted.alpha, 24 * specification["alpha_log_return"], rtol=0, atol=24 * 2e-9)


def test_factor_drops_are_recorded_and_forward_exposures_stay_frozen():
    days = pd.date_range("2020-01-01", periods=120, tz="UTC")
    market = np.tile([-2, -1, 1, 2], 30) * 0.01
    momentum = np.tile([1, -1, -1, 1], 30) * 0.01
    factors = pd.DataFrame({"B": market, "M_LS": momentum,
                            "M_LO": market + momentum, "flat": 0.0}, index=days)
    returns = pd.Series(0.001 + 2 * market + 3 * momentum, index=days)
    fitted = fit_alpha(returns, factors, settings=SETTINGS)
    assert set(fitted.dropped_factors) == {"M_LO", "flat"}
    assert fitted.exposures.to_dict() == pytest.approx({"B": 2, "M_LS": 3})
    forward = factors + 0.01
    observed = pd.Series(0.007 + 2 * forward.B + 3 * forward.M_LS, index=days)
    np.testing.assert_allclose(frozen_alpha(observed, forward, fitted.exposures), 0.007)


@pytest.mark.parametrize("bad", ["shifted", "missing", "duplicate", "nonfinite", "collinear"])
def test_alpha_rejects_ambiguous_or_unusable_reference_observations(bad):
    days = pd.date_range("2020-01-01", periods=10, tz="UTC")
    returns = pd.Series(np.arange(10) / 100, index=days)
    factors = pd.DataFrame({"B": returns}, index=days)
    if bad == "shifted":
        factors.index += pd.Timedelta(days=1)
    elif bad == "missing":
        factors = factors.iloc[:-1]
    elif bad == "duplicate":
        factors = pd.concat([factors, factors], axis=1)
    elif bad == "nonfinite":
        factors.iloc[2, 0] = np.inf
    else:
        factors["M_LS"] = factors.B * 2
    with pytest.raises(ValueError):
        fit_alpha(returns, factors, settings=SETTINGS)


def prewhitened_effective_sample(values, persistence):
    centered = values - values.mean()
    residuals = centered[1:] - persistence * centered[:-1]
    lags = int(4 * (len(values) / 100) ** (2 / 9))
    products = residuals @ residuals + 2 * sum((1 - lag / (lags + 1)) * residuals[lag:] @ residuals[:-lag]
                                               for lag in range(1, lags + 1))
    return (1 - persistence) ** 2 * (centered @ centered) / (products / len(residuals))


def test_daily_sharpe_prewhitened_newey_west_and_deflation_match_a_hand_computed_fixture():
    alpha = pd.Series(np.array([1, 3, 2, 4, 3, 5, 4, 6]) * 0.01)
    centered = np.array([-2.5, -0.5, -1.5, 0.5, -0.5, 1.5, 0.5, 2.5]) * 0.01
    persistence = 2.25 / 11.75
    residuals = centered[1:] - persistence * centered[:-1]
    residual_variance = (residuals @ residuals + 2 * (2 / 3 * residuals[1:] @ residuals[:-1]
                                                      + 1 / 3 * residuals[2:] @ residuals[:-2])) / 7
    effective_sample = (1 - persistence) ** 2 * 18e-4 / residual_variance
    expected_sharpe = 0.035 / np.sqrt(18e-4 / 7)
    luck = ((1 - 0.5772) * norm.ppf(1 - 1 / 25)
            + 0.5772 * norm.ppf(1 - 1 / (25 * np.e))) / np.sqrt(effective_sample)
    kurtosis = np.mean(centered**4) / np.mean(centered**2) ** 2
    standard_error = np.sqrt((1 + (kurtosis - 1) / 4 * expected_sharpe**2) / (effective_sample - 1))
    measured = sharpe_statistics(alpha, trial_count=25, settings=SETTINGS)
    assert effective_sample == pytest.approx(prewhitened_effective_sample(alpha.to_numpy(), persistence))
    assert 6.3 < effective_sample < 6.4
    assert measured.daily_sharpe == pytest.approx(expected_sharpe)
    assert measured.annual_sharpe == pytest.approx(expected_sharpe * np.sqrt(365))
    assert measured.effective_sample == pytest.approx(effective_sample)
    assert measured.luck_sharpe == pytest.approx(luck)
    assert measured.standard_error == pytest.approx(standard_error)
    assert measured.dsr == pytest.approx(norm.cdf((expected_sharpe - luck) / standard_error))


def test_prewhitened_effective_sample_recovers_ar1_variance_inflation():
    from scipy.signal import lfilter

    innovations = np.random.default_rng(80).standard_normal(20500)
    persistent = lfilter([1], [1, -0.8], innovations)[500:]
    measured = sharpe_statistics(pd.Series(persistent * 0.01 + 0.0001), settings=SETTINGS)
    assert len(persistent) / measured.effective_sample == pytest.approx((1 + 0.8) / (1 - 0.8), rel=0.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_prewhitening_caps_the_fitted_persistence(sign):
    walk = np.cumsum(np.random.default_rng(97).standard_normal(400))
    values = walk * sign ** np.arange(400) * 0.001
    centered = values - values.mean()
    fitted = centered[1:] @ centered[:-1] / (centered[:-1] @ centered[:-1])
    assert sign * fitted > 0.97
    measured = sharpe_statistics(pd.Series(values), settings=SETTINGS)
    assert measured.effective_sample == pytest.approx(prewhitened_effective_sample(values, sign * 0.97))
    assert measured.effective_sample != pytest.approx(prewhitened_effective_sample(values, fitted))


def test_one_trial_has_zero_luck_bar_and_forward_bound_annualizes_once():
    alpha = pd.Series(np.random.default_rng(14).normal(0.0001, 0.01, 400))
    statistics = sharpe_statistics(alpha, settings=SETTINGS)
    assert statistics.luck_sharpe == 0
    assert 0 < statistics.dsr < 1
    expected = (statistics.daily_sharpe - norm.ppf(0.95) * statistics.standard_error) * np.sqrt(365)
    assert sharpe_lower_bound(alpha, confidence=.95, settings=SETTINGS) == pytest.approx(expected)
    assert sharpe_lower_bound(alpha, confidence=0.99, settings=SETTINGS) < expected


@pytest.mark.parametrize("values", [[], [1, 2], [0] * 20, [0.01] * 20,
                                   [0, 1, np.nan], [0, 1, np.inf]])
def test_invalid_samples_fail_closed_instead_of_reporting_confidence(values):
    with pytest.raises(ValueError):
        sharpe_statistics(pd.Series(values, dtype=float), settings=SETTINGS)
    assert sharpe_lower_bound(pd.Series(values, dtype=float), confidence=.95, settings=SETTINGS) == -np.inf


@pytest.mark.parametrize("trial_count", [0, -1, 1.5, True])
def test_trial_counts_are_positive_whole_declarations(trial_count):
    with pytest.raises(ValueError):
        sharpe_statistics(pd.Series([-1, 0, 2]), trial_count=trial_count, settings=SETTINGS)


@pytest.mark.parametrize("confidence", [0, 0.5, 1, np.nan])
def test_invalid_forward_confidence_is_rejected(confidence):
    with pytest.raises(ValueError):
        sharpe_lower_bound(pd.Series([-1, 0, 2]), confidence=confidence, settings=SETTINGS)


def test_pbo_selects_a_stable_edge_and_treats_uninformative_ties_as_failure():
    days = pd.date_range("2020-01-01", periods=203, tz="UTC")
    noise = np.tile([-0.01, 0.01], 102)[:len(days)]
    returns = pd.DataFrame({"edge": noise + 0.003, "noise": noise}, index=days)
    factors = pd.DataFrame(index=days)
    assert probability_of_backtest_overfitting(returns, factors, settings=SETTINGS).probability == 0
    returns["edge"] = returns.noise
    assert probability_of_backtest_overfitting(returns, factors, settings=SETTINGS).probability == 1
    assert probability_of_backtest_overfitting(returns.iloc[:9], factors.iloc[:9], settings=SETTINGS).probability is None
    assert probability_of_backtest_overfitting(returns[["edge"]], factors, settings=SETTINGS).probability is None


def test_pbo_matches_explicit_split_fits_with_frozen_validation_exposures():
    rng = np.random.default_rng(162)
    days = pd.date_range("2020-01-01", periods=203, tz="UTC")
    factor = rng.normal(0.002, 0.01, len(days))
    noise = rng.normal(0, 0.01, (len(days), 6))
    betas = np.r_[np.ones((101, 6)), np.full((102, 6), -2)]
    raw = noise + factor[:, None] * betas * np.arange(1, 7) + np.arange(6) * 0.0001
    factors = pd.DataFrame({"B": factor}, index=days)
    returns = pd.DataFrame(raw, index=days, columns=list("abcdef"))
    failures = 0
    blocks = np.array_split(np.arange(len(days)), 10)
    for selected_blocks in combinations(range(10), 5):
        selected = np.concatenate([blocks[block] for block in selected_blocks])
        other = np.setdiff1d(np.arange(len(days)), selected)
        design = np.column_stack((np.ones(len(selected)), factor[selected]))
        coefficients = np.linalg.lstsq(design, raw[selected], rcond=None)[0][1:]
        train = raw[selected] - factor[selected, None] @ coefficients
        validation = raw[other] - factor[other, None] @ coefficients
        winner = np.argmax(train.mean(axis=0) / train.std(axis=0, ddof=1))
        scores = validation.mean(axis=0) / validation.std(axis=0, ddof=1)
        failures += (np.count_nonzero(scores < scores[winner]) + 1) / 7 <= 0.5
    expected = failures / 252
    assert 0 < expected < 1
    assert probability_of_backtest_overfitting(returns, factors, settings=SETTINGS).probability == pytest.approx(expected)
    assert probability_of_backtest_overfitting(returns, factors.assign(constant=0.001), settings=SETTINGS).probability == pytest.approx(expected)
    whole_alpha = pd.DataFrame({name: fit_alpha(returns[name], factors, settings=SETTINGS).alpha for name in returns})
    assert probability_of_backtest_overfitting(whole_alpha, pd.DataFrame(index=days), settings=SETTINGS).probability != expected


def test_pbo_ranks_a_half_with_constant_returns_as_zero_edge():
    rng = np.random.default_rng(31)
    days = pd.date_range("2020-01-01", periods=200, tz="UTC")
    raw = rng.normal(0, 0.01, (200, 5)) + np.array([0.002, 0.001, 0, -0.001, -0.002])
    raw[:120, 4] = 0
    blocks = np.array_split(np.arange(len(days)), 10)

    def sharpes(rows):
        part = raw[rows]
        flat = np.ptp(part, axis=0) == 0
        return np.where(flat, 0, part.mean(axis=0) / np.where(flat, 1, part.std(axis=0, ddof=1)))

    failures = 0
    for selected_blocks in combinations(range(10), 5):
        selected = np.concatenate([blocks[block] for block in selected_blocks])
        train, validation = sharpes(selected), sharpes(np.setdiff1d(np.arange(len(days)), selected))
        winner = np.flatnonzero(np.isclose(train, train.max(), atol=1e-12, rtol=0))[0]
        failures += (np.count_nonzero(validation < validation[winner] - 1e-12) + 1) / 6 <= 0.5
    measured = probability_of_backtest_overfitting(pd.DataFrame(raw, index=days, columns=list("abcde")),
                                                   pd.DataFrame(index=days), settings=SETTINGS)
    assert measured.probability == pytest.approx(failures / 252)
    assert measured.degenerate == ("e",)


@pytest.mark.parametrize("change", ["never_trades", "flat_until_late"])
def test_one_degenerate_trial_cannot_turn_a_stable_campaign_into_an_overfit_one(change):
    rng = np.random.default_rng(7)
    days = pd.date_range("2020-01-01", periods=2100, tz="UTC")
    factors = pd.DataFrame(rng.normal(0, 0.02, (len(days), 3)), index=days, columns=["B", "M_LS", "M_LO"])
    trials = pd.DataFrame(rng.normal(0, 0.01, (len(days), 20)), index=days, columns=[f"t{i:02d}" for i in range(20)])
    trials.iloc[:, :3] += 0.0015
    assert probability_of_backtest_overfitting(trials, factors, settings=SETTINGS) == BacktestOverfitting(0.0, ())
    trials["t19"] = 0.0
    if change == "flat_until_late":
        late = days[int(0.7 * len(days)):]
        trials.loc[late, "t19"] = rng.normal(0, 0.01, len(late))
    assert probability_of_backtest_overfitting(trials, factors, settings=SETTINGS) == BacktestOverfitting(0.0, ("t19",))


def test_batched_g1_is_identical_to_individual_g1_including_invalid_trials():
    rng = np.random.default_rng(9)
    days = pd.date_range("2020-01-01", periods=2100, tz="UTC")
    factors = pd.DataFrame(rng.normal(0.0001, 0.01, (len(days), 2)), index=days, columns=["B", "M_LS"])
    factors["M_LO"] = factors.B + factors.M_LS
    raw = pd.DataFrame(rng.standard_t(3, (len(days), 5)) * 0.01 + 0.002, index=days)
    raw = raw.add(factors.B, axis=0)
    raw["invalid"] = 0
    alpha, exposures, dropped = fit_alpha_many(raw, factors, settings=SETTINGS)
    measured = sharpe_statistics_many(alpha, trial_count=200, settings=SETTINGS)
    assert dropped == ("M_LO",)
    assert measured.loc["invalid", "dsr"] == 0
    for name in raw.columns[:-1]:
        fitted = fit_alpha(raw[name], factors, settings=SETTINGS)
        np.testing.assert_allclose(alpha[name], fitted.alpha, atol=1e-14)
        np.testing.assert_allclose(exposures[name], fitted.exposures, atol=1e-14)
        individual = sharpe_statistics(fitted.alpha, trial_count=200, settings=SETTINGS)
        for field, expected in vars(individual).items():
            assert measured.loc[name, field] == pytest.approx(expected, abs=1e-12)


def test_constant_nonzero_factors_are_dropped_and_exactly_explained_alpha_is_degenerate():
    days = pd.date_range("2020-01-01", periods=2100, tz="UTC")
    market = np.random.default_rng(28).normal(0, 0.03, len(days))
    factors = pd.DataFrame({"B": market, "M_LS": 0.001}, index=days)
    fitted = fit_alpha(pd.Series(8 * market + 0.001, index=days), factors, settings=SETTINGS)
    assert fitted.dropped_factors == ("M_LS",)
    with pytest.raises(ValueError):
        sharpe_statistics(fitted.alpha, settings=SETTINGS)


@pytest.mark.parametrize("seed", [1, 7, 11, 26])
def test_pbo_drops_constant_and_collinear_factors_inside_each_selection_half(seed):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-01", periods=2100, tz="UTC")
    factors = pd.DataFrame(rng.normal(0, 0.01, (len(days), 2)), index=days, columns=["B", "M_LS"])
    noise = rng.normal(0, 0.01, len(days))
    raw = pd.DataFrame({"edge": noise + 0.01 + factors.B, "noise": noise + factors.B}, index=days)
    expected = probability_of_backtest_overfitting(raw, factors, settings=SETTINGS).probability
    factors["M_LO"] = factors.B + factors.M_LS
    factors["flat"] = 0.001
    assert expected == 0
    assert probability_of_backtest_overfitting(raw, factors, settings=SETTINGS).probability == expected


def test_effective_sample_discounts_persistent_heavy_tailed_alpha_and_is_scale_invariant():
    innovations = np.random.default_rng(42).standard_t(2.5, 12000)
    dependent = np.empty_like(innovations)
    dependent[0] = innovations[0]
    for index in range(1, len(dependent)):
        dependent[index] = 0.9 * dependent[index - 1] + innovations[index]
    alpha = pd.Series(dependent * 0.001 + 0.0001)
    measured = sharpe_statistics(alpha, trial_count=200, settings=SETTINGS)
    assert 1 < measured.effective_sample < len(alpha) / 5
    assert 0 <= measured.dsr <= 1
    scaled = sharpe_statistics(alpha * 37, trial_count=200, settings=SETTINGS)
    assert vars(scaled) == pytest.approx(vars(measured))


@pytest.mark.parametrize("fault", ["missing_day", "reversed", "naive"])
def test_pbo_without_the_complete_common_daily_span_is_not_computable_instead_of_overfit(fault):
    days = pd.date_range("2020-01-01", periods=200, tz="UTC")
    noise = np.tile([-0.01, 0.01], 100)
    returns = pd.DataFrame({"edge": noise + 0.003, "noise": noise}, index=days)
    if fault == "missing_day":
        returns = returns.drop(days[20])
    elif fault == "reversed":
        returns = returns.iloc[::-1]
    else:
        returns.index = returns.index.tz_localize(None)
    assert probability_of_backtest_overfitting(returns, pd.DataFrame(index=returns.index), settings=SETTINGS).probability is None


def test_pbo_breaks_a_selection_tie_by_the_lexically_first_run_whatever_the_column_order():
    days = pd.date_range("2020-01-01", periods=200, tz="UTC")
    wiggle = np.tile([-0.01, 0.01], 100)
    first_half = np.arange(200) < 100
    strong = wiggle + np.where(first_half, .002, .004)
    weak = wiggle + np.where(first_half, .002, -.004)
    flat = wiggle.copy()
    factors = pd.DataFrame(index=days)

    def pbo(frame):
        return probability_of_backtest_overfitting(frame, factors, settings=SETTINGS).probability

    strong_first = pd.DataFrame({"a": strong, "b": weak, "c": flat}, index=days)
    weak_first = pd.DataFrame({"a": weak, "b": strong, "c": flat}, index=days)
    assert pbo(weak_first) - pbo(strong_first) == pytest.approx(1 / 252)
    assert pbo(strong_first[["c", "b", "a"]]) == pbo(strong_first)


@pytest.mark.parametrize("exposure", [np.nan, np.inf])
def test_frozen_exposures_must_be_finite(exposure):
    days = pd.date_range("2020-01-01", periods=10, tz="UTC")
    factors = pd.DataFrame({"B": np.linspace(-.01, .01, 10)}, index=days)
    with pytest.raises(ValueError, match="finite"):
        frozen_alpha(pd.Series(.001, index=days), factors, pd.Series({"B": exposure}))
