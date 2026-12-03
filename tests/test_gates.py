from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swarms.trading.gates import (Admission, Candidate, GateInput, GateResult, admit, dated_alpha, evaluate_gates,
                                  evaluate_holdout, gate_input, near_copy, passes_drawdown, plateau_fraction,
                                  select_candidates, stored_alpha)
from swarms.trading.results import RunResult


def dated(values, start="2020-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), tz="UTC"), dtype=float)


def alpha(seed, days=400, start="2020-01-01"):
    return dated(np.random.default_rng(seed).normal(0, 0.01, days), start)


def settings(**changes):
    return ProtocolSettings.model_validate(SETTINGS.model_dump() | changes)


@pytest.fixture
def distributed_edge():
    days = pd.date_range("2020-01-01", "2023-01-01", inclusive="left", tz="UTC")
    returns = pd.Series(np.random.default_rng(321).normal(0.003, 0.01, len(days)), index=days)
    return GateInput(
        daily_returns=returns, stressed_returns=returns - 0.0001,
        entry_days=tuple(days[::7]), trade_pnl=tuple(returns.resample("7D").sum()),
        coin_pnl={"A": returns.sum() * 0.4, "B": returns.sum() * 0.3, "C": returns.sum() * 0.3},
    )


def test_distributed_strong_rule_passes_every_search_gate(distributed_edge):
    factors = pd.DataFrame(index=distributed_edge.daily_returns.index)
    returns = distributed_edge.daily_returns
    verdict = evaluate_gates(distributed_edge, factors, trial_count=200,
                             batch=[returns, returns * 2, -returns, -returns * 2], settings=SETTINGS)
    assert verdict.passed
    assert verdict.checks == {f"G{number}": True for number in range(1, 10)}
    assert verdict.dsr >= 0.8


@pytest.mark.parametrize("fault", ["flat_alpha", "collinear_factors", "missing_day", "nonfinite", "shifted_stress"])
def test_unusable_statistical_inputs_fail_closed(distributed_edge, fault):
    inputs = distributed_edge
    factors = pd.DataFrame(index=inputs.daily_returns.index)
    if fault == "flat_alpha":
        inputs = replace(inputs, daily_returns=inputs.daily_returns * 0 + 0.001)
    elif fault == "collinear_factors":
        factors["B"] = np.arange(len(factors))
        factors["M_LS"] = factors.B * 2
    elif fault == "missing_day":
        inputs = replace(inputs, daily_returns=inputs.daily_returns.drop(inputs.daily_returns.index[20]))
        factors = factors.drop(factors.index[20])
    elif fault == "nonfinite":
        inputs = replace(inputs, daily_returns=inputs.daily_returns.copy())
        inputs.daily_returns.iloc[1] = np.nan
    else:
        stress = inputs.stressed_returns.copy()
        stress.index += pd.Timedelta(days=1)
        inputs = replace(inputs, stressed_returns=stress)
    verdict = evaluate_gates(inputs, factors, trial_count=200, batch=[inputs.daily_returns], settings=SETTINGS)
    assert not verdict.passed
    assert not verdict.checks["G1"]


def test_drawdown_counts_the_initial_loss_and_accepts_a_flat_record():
    values = pd.Series([-1.0] + [0.0] * 3000)
    assert not passes_drawdown(values, settings=SETTINGS)
    assert passes_drawdown(pd.Series([0.0] * 100), settings=SETTINGS)


@pytest.mark.parametrize("gate,change,batch", [
    ("G2", lambda row: replace(row, stressed_returns=row.stressed_returns * 0), lambda run: [run]),
    ("G6", lambda row: replace(row, entry_days=(row.entry_days[0],) * 100), lambda run: [run]),
    ("G8", lambda row: row, lambda run: [run, run * 0, -run]),
    ("G9", lambda row: replace(row, coin_pnl={"A": row.daily_returns.sum()}), lambda run: [run]),
])
def test_search_gates_reject_their_profit_count_and_plateau_boundaries(distributed_edge, gate, change, batch):
    inputs = change(distributed_edge)
    verdict = evaluate_gates(inputs, pd.DataFrame(index=inputs.daily_returns.index), 200, batch(inputs.daily_returns),
                             settings=SETTINGS)
    assert not verdict.checks[gate]
    assert not verdict.passed


def test_recent_era_requires_two_complete_calendar_years(distributed_edge):
    returns = distributed_edge.daily_returns.loc["2021-01-01":]
    inputs = replace(distributed_edge, daily_returns=returns,
                     stressed_returns=distributed_edge.stressed_returns.loc[returns.index])
    factors = pd.DataFrame(index=returns.index)
    assert evaluate_gates(inputs, factors, 200, [inputs.daily_returns], settings=SETTINGS).checks["G4"]
    inputs = replace(inputs, daily_returns=returns.iloc[1:], stressed_returns=inputs.stressed_returns.iloc[1:])
    assert not evaluate_gates(inputs, factors.iloc[1:], 200, [inputs.daily_returns], settings=SETTINGS).checks["G4"]


def test_result_adapter_preserves_cost_stress_coin_and_trade_attribution():
    result = RunResult.from_json((Path(__file__).parent / "fixtures" / "run_result.json").read_text())
    inputs = gate_input(result, settings=SETTINGS)
    pd.testing.assert_series_equal(inputs.daily_returns, result.daily_returns(0.0005))
    pd.testing.assert_series_equal(inputs.stressed_returns, result.daily_returns(0.001))
    assert sum(inputs.coin_pnl.values()) == pytest.approx(inputs.daily_returns.sum())
    assert sum(inputs.trade_pnl) == pytest.approx(inputs.daily_returns.sum())
    assert len(inputs.entry_days) == sum(trade.entry_time.date() >= result.start for trade in result.trades)


def test_candidate_selection_has_fixed_ties_one_per_hypothesis_and_a_campaign_kill_switch():
    passing = {f"G{number}": True for number in range(1, 10)}
    candidates = [Candidate(run_id, hypothesis, GateResult(passing, score), alpha(seed))
                  for seed, (run_id, hypothesis, score) in enumerate([
                      ("b", "first", 0.97), ("a", "first", 0.97), ("c", "second", 0.96),
                      ("d", "third", 0.95), ("e", "fourth", 0.94),
                  ])]
    candidates.append(Candidate("bad", "bad", GateResult({**passing, "G9": False}, 0.99), alpha(9)))
    assert [row.run_id for row in select_candidates(candidates, pbo=0.49, settings=SETTINGS)] == ["a", "c", "d"]
    assert select_candidates(candidates, pbo=0.5, settings=SETTINGS) == ()
    assert select_candidates(candidates, pbo=np.nan, settings=SETTINGS) == ()


def test_holdout_applies_only_the_four_declared_kill_switch_checks(distributed_edge):
    inputs = replace(distributed_edge, entry_days=(),
                     daily_returns=distributed_edge.daily_returns.iloc[:365],
                     stressed_returns=distributed_edge.stressed_returns.iloc[:365],
                     coin_pnl={"A": 0.1, "B": 0.1, "C": 0.1})
    passed = evaluate_holdout(inputs, settings=SETTINGS)
    assert passed.passed
    assert passed.checks == {"G2": True, "G5": True, "G7": True, "G9": True}
    failed = evaluate_holdout(replace(inputs, stressed_returns=inputs.stressed_returns * 0), settings=SETTINGS)
    assert not failed.passed


def test_distinct_entry_days_use_utc_and_failed_variations_still_count(distributed_edge):
    days = tuple(distributed_edge.daily_returns.index[:49])
    same_utc_day = (days[-1] + pd.Timedelta(hours=23)).tz_convert("Etc/GMT-2")
    inputs = replace(distributed_edge, entry_days=days + (same_utc_day,))
    run = inputs.daily_returns
    verdict = evaluate_gates(inputs, pd.DataFrame(index=run.index), 200, [run, None, -run], settings=SETTINGS)
    assert not verdict.checks["G6"]
    assert not verdict.checks["G8"]


def test_holdout_rejects_incomplete_or_misaligned_daily_accounting(distributed_edge):
    stress = distributed_edge.stressed_returns.copy()
    stress.index += pd.Timedelta(days=1)
    assert not evaluate_holdout(replace(distributed_edge, stressed_returns=stress), settings=SETTINGS).passed


def test_consistency_accepts_exactly_eleven_of_twenty_half_years(distributed_edge):
    days = pd.date_range("2010-01-01", "2020-01-01", inclusive="left", tz="UTC")
    half_year = (days.year - 2010) * 2 + (days.month - 1) // 6
    returns = pd.Series(np.where(half_year < 11, 0.001, -0.001), index=days)
    factors = pd.DataFrame(index=days)
    inputs = replace(distributed_edge, daily_returns=returns, stressed_returns=returns)
    assert evaluate_gates(inputs, factors, 200, [returns], settings=SETTINGS).checks["G3"]
    returns = returns.copy()
    returns.loc[half_year == 10] = 0
    inputs = replace(inputs, daily_returns=returns, stressed_returns=returns)
    assert not evaluate_gates(inputs, factors, 200, [returns], settings=SETTINGS).checks["G3"]


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("count,passes", [(49, False), (50, True)])
def test_trade_count_accepts_exactly_fifty_distributed_entries(distributed_edge, pooled, count, passes):
    inputs = replace(distributed_edge, pooled=pooled, entry_days=tuple(distributed_edge.daily_returns.index[:count]),
                     trade_pnl=tuple([0.01] * count))
    assert evaluate_gates(inputs, pd.DataFrame(index=inputs.daily_returns.index), 200, [inputs.daily_returns],
                          settings=SETTINGS).checks["G6"] is passes


@pytest.mark.parametrize("concentration", ["five_days", "one_month", "distributed"])
def test_pooled_concentration_removes_whole_days_and_calendar_months(distributed_edge, concentration):
    returns = distributed_edge.daily_returns * 0
    if concentration == "five_days":
        returns.iloc[:5] = 0.1
    elif concentration == "one_month":
        returns.iloc[:31] = 0.01
    else:
        returns.iloc[[0, 31, 60, 91, 121, 152]] = 0.1
    inputs = replace(distributed_edge, daily_returns=returns, stressed_returns=returns)
    verdict = evaluate_gates(inputs, pd.DataFrame(index=returns.index), 200, [returns], settings=SETTINGS)
    assert verdict.checks["G7"] is (concentration == "distributed")


@pytest.mark.parametrize("winning_trades,passes", [(5, False), (6, True)])
def test_single_coin_concentration_removes_its_five_best_net_trades(distributed_edge, winning_trades, passes):
    trades = (0.1,) * winning_trades + (0.0,) * (50 - winning_trades)
    inputs = replace(distributed_edge, pooled=False, trade_pnl=trades)
    verdict = evaluate_gates(inputs, pd.DataFrame(index=inputs.daily_returns.index), 200, [inputs.daily_returns],
                             settings=SETTINGS)
    assert verdict.checks["G7"] is passes


def test_drawdown_accepts_exactly_its_volatility_limit():
    count = 3650
    recovery = np.sqrt(count) / (2.5 * np.sqrt(365)) - 1
    returns = pd.Series([-1.0] + [recovery] * (count - 1))
    assert passes_drawdown(returns, settings=SETTINGS)
    returns.iloc[0] -= 1e-8
    assert not passes_drawdown(returns, settings=SETTINGS)


def test_best_coin_removal_preserves_funding_and_fill_costs_with_skipped_entries_and_flags():
    trades = []
    pieces = []
    legs = []
    for symbol, hour, funding in [("A", 1, 0.03), ("B", 3, -0.0095)]:
        entry = f"2024-01-01T0{hour}:00:00Z"
        exit_time = f"2024-01-01T0{hour + 1}:00:00Z"
        trades.append({"id": symbol, "symbol": symbol, "side": 1, "stake": 1,
                       "entry_time": entry, "exit_time": exit_time, "entry_price": 100,
                       "exit_price": 101, "exit_reason": "signal"})
        pieces.append({"trade_id": symbol, "day": "2024-01-01", "gross_pnl": 0.01, "funding_pnl": funding})
        legs.extend([{"trade_id": symbol, "kind": "entry", "time": entry, "notional": 1},
                     {"trade_id": symbol, "kind": "exit", "time": exit_time, "notional": 1.01}])
    result = RunResult.model_validate({
        "start": "2024-01-01", "end": "2024-01-04", "eligible_coin_counts": [20, 20, 20],
        "trades": trades, "daily_pnl": pieces, "cost_legs": legs,
        "skipped_entries": [{"symbol": "C", "time": "2024-01-01T01:00:00Z", "reason": "insufficient_budget"}],
        "flags": ["delisting_fallback"],
    })
    inputs = gate_input(result, settings=SETTINGS)
    assert inputs.coin_pnl == pytest.approx({"A": 0.038995, "B": -0.000505})
    assert inputs.daily_returns.sum() > 0
    assert len(inputs.entry_days) == 2
    assert len(inputs.trade_pnl) == 2
    assert not evaluate_holdout(inputs, settings=SETTINGS).checks["G9"]


@pytest.mark.parametrize("first,last", [("2021-12-01", "2025-09-30"), ("2021-12-31", "2025-07-01"), ("2022-01-01", "2025-06-30")])
@pytest.mark.parametrize("profitable_full,partial_sign,passes", [(4, -1, True), (3, 1, False)])
def test_consistency_counts_only_full_calendar_half_years_inside_the_span(distributed_edge, first, last, profitable_full, partial_sign, passes):
    days = pd.date_range(first, last, tz="UTC")
    half_year = (days.year - 2022) * 2 + (days.month - 1) // 6
    full = (half_year >= 0) & (half_year <= 6)
    returns = pd.Series(np.where(full, np.where(half_year < profitable_full, .001, -.001), partial_sign * .001), index=days)
    inputs = replace(distributed_edge, daily_returns=returns, stressed_returns=returns)
    assert evaluate_gates(inputs, pd.DataFrame(index=days), 200, [returns], settings=SETTINGS).checks["G3"] is passes


def test_g1_matches_its_equations_on_skewed_alpha_through_the_gate(distributed_edge):
    from scipy.stats import norm
    from tests.test_statistics import prewhitened_effective_sample

    days = distributed_edge.daily_returns.index
    random = np.random.default_rng(5)
    alpha = np.where(random.random(len(days)) < .04, -.06, .004) + random.normal(0, .004, len(days))
    inputs = replace(distributed_edge, daily_returns=pd.Series(alpha, index=days),
                     stressed_returns=pd.Series(alpha, index=days))
    verdict = evaluate_gates(inputs, pd.DataFrame(index=days), 200, [inputs.daily_returns], settings=SETTINGS)
    centered = alpha - alpha.mean()
    standardized = centered / np.sqrt(centered @ centered / len(alpha))
    skewness, kurtosis = np.mean(standardized**3), np.mean(standardized**4)
    persistence = np.clip(centered[1:] @ centered[:-1] / (centered[:-1] @ centered[:-1]), -.97, .97)
    effective_sample = prewhitened_effective_sample(alpha, persistence)
    sharpe = alpha.mean() / alpha.std(ddof=1)
    luck = ((1 - .5772) * norm.ppf(1 - 1 / 200) + .5772 * norm.ppf(1 - 1 / (200 * np.e))) / np.sqrt(effective_sample)
    dsr = norm.cdf((sharpe - luck) * np.sqrt(effective_sample - 1)
                   / np.sqrt(1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe**2))
    assert skewness < -3
    assert verdict.dsr == pytest.approx(dsr, rel=1e-9)
    assert verdict.checks["G1"] is bool(dsr >= .8)


def test_selection_requires_all_nine_search_checks():
    partial = Candidate("partial", "h1", GateResult({"G1": True, "G2": True}, .99), alpha(1))
    complete = Candidate("complete", "h2", GateResult({f"G{number}": True for number in range(1, 10)}, .9), alpha(2))
    assert select_candidates([partial, complete], pbo=0, settings=SETTINGS) == (complete,)


def test_the_result_adapter_keeps_the_single_coin_declaration():
    result = RunResult.from_json(Path("tests/fixtures/run_result.json").read_text())
    assert gate_input(result, pooled=False, settings=SETTINGS).pooled is False


def test_a_recent_era_that_only_breaks_even_fails(distributed_edge):
    returns = distributed_edge.daily_returns.copy()
    returns.loc["2021-01-01":] = 0.
    inputs = replace(distributed_edge, daily_returns=returns, stressed_returns=returns - .0001)
    factors = pd.DataFrame(index=returns.index)
    assert not evaluate_gates(inputs, factors, trial_count=1, batch=[returns], settings=SETTINGS).checks["G4"]


def test_a_variation_with_an_unbounded_profit_does_not_count_toward_the_plateau(distributed_edge):
    run = distributed_edge.daily_returns
    unbounded, undefined = run.copy(), run.copy()
    unbounded.iloc[0], undefined.iloc[0] = np.inf, np.nan
    verdict = evaluate_gates(distributed_edge, pd.DataFrame(index=run.index), trial_count=200,
                             batch=[run, unbounded, -run, undefined], settings=SETTINGS)
    assert not verdict.checks["G8"]


@pytest.mark.parametrize("fault", ["local_midnights", "one_hour_past_midnight", "missing_value"])
def test_gates_fail_closed_unless_returns_are_finite_utc_days(distributed_edge, fault):
    returns = distributed_edge.daily_returns.copy()
    if fault == "local_midnights":
        returns.index = returns.index.tz_localize(None).tz_localize("Europe/Prague")
    elif fault == "one_hour_past_midnight":
        returns.index += pd.Timedelta(hours=1)
    else:
        returns.iloc[5] = np.nan
    inputs = replace(distributed_edge, daily_returns=returns, stressed_returns=returns - .0001)
    factors = pd.DataFrame(index=returns.index)
    assert not any(evaluate_gates(inputs, factors, trial_count=200, batch=[returns], settings=SETTINGS).checks.values())
    assert not any(evaluate_holdout(inputs, settings=SETTINGS).checks.values())


def test_a_correlation_of_exactly_the_limit_is_allowed_and_anything_above_it_is_a_near_copy():
    run = dated(np.r_[1, -1, 2, -2, np.zeros(361)] * 2.**-10)
    other = dated(np.r_[1, 0, 2, -1, -2, np.zeros(360)] * 2.**-10)
    assert SETTINGS.candidate_correlation_limit == 0.7
    assert not near_copy(run, other, settings=SETTINGS)
    assert near_copy(run, other, settings=settings(candidate_correlation_limit=float(np.nextafter(0.7, 0))))
    assert near_copy(run, run * 3 + 0.01, settings=SETTINGS)
    assert not near_copy(run, -run, settings=SETTINGS)


@pytest.mark.parametrize("shared,copied", [(364, True), (365, False)])
def test_a_correlation_over_fewer_shared_days_than_the_minimum_is_unavailable_and_counts_as_a_near_copy(shared, copied):
    first = alpha(11, days=500)
    second = alpha(12, days=500, start=first.index[500 - shared])
    assert len(first.index.intersection(second.index)) == shared
    assert near_copy(first, second, settings=SETTINGS) is copied
    assert near_copy(second, first, settings=SETTINGS) is copied


@pytest.mark.parametrize("fault", ["constant", "constant_on_the_shared_days", "missing_value", "infinite_value",
                                   "missing_value_outside_the_shared_days"])
def test_a_constant_or_non_finite_series_leaves_the_correlation_unavailable_which_counts_as_a_near_copy(fault):
    first, second = alpha(13, days=800), alpha(14, days=800)
    assert not near_copy(first, second, settings=SETTINGS)
    if fault == "constant":
        second = dated(np.full(800, 0.001))
    elif fault == "constant_on_the_shared_days":
        second = dated(np.r_[np.full(400, 0.001), alpha(14).to_numpy()], start=first.index[400])
    elif fault == "missing_value":
        second.iloc[10] = np.nan
    elif fault == "infinite_value":
        first.iloc[3] = np.inf
    else:
        second = alpha(14, days=900)
        second.iloc[-1] = np.nan
    assert near_copy(first, second, settings=SETTINGS)
    assert near_copy(second, first, settings=SETTINGS)


def test_correlation_pairs_values_by_their_utc_day_in_any_order_and_refuses_a_repeated_or_local_day():
    first = alpha(15)
    assert near_copy(first, first.sample(frac=1, random_state=3), settings=SETTINGS)
    next_day = pd.Series(first.to_numpy(), index=first.index + pd.Timedelta(days=1))
    assert not near_copy(first, next_day, settings=SETTINGS)
    assert not near_copy(first.iloc[::-1], next_day.sample(frac=1, random_state=4), settings=SETTINGS)
    for malformed in (pd.concat([first, first.iloc[:1]]), first.tz_localize(None),
                      first.set_axis(first.index.tz_convert("Europe/Prague")),
                      first.set_axis(first.index + pd.Timedelta(hours=1))):
        with pytest.raises(ValueError, match="one value per UTC day"):
            near_copy(malformed, next_day, settings=SETTINGS)


def test_selection_skips_a_near_copy_of_a_selected_candidate_and_keeps_a_distinct_one():
    passing = {f"G{number}": True for number in range(1, 10)}
    best = alpha(16)
    copy = best + alpha(17) * 0.2
    candidates = [Candidate("best", "h1", GateResult(passing, 0.99), best),
                  Candidate("copy", "h2", GateResult(passing, 0.98), copy),
                  Candidate("distinct", "h3", GateResult(passing, 0.97), alpha(18)),
                  Candidate("another", "h2", GateResult(passing, 0.96), alpha(19)),
                  Candidate("fourth", "h4", GateResult(passing, 0.95), alpha(20))]
    assert near_copy(best, copy, settings=SETTINGS)
    assert [row.run_id for row in select_candidates(candidates, pbo=0.1, settings=SETTINGS)] == [
        "best", "distinct", "another"]
    assert [row.run_id for row in select_candidates(candidates[1:], pbo=0.1, settings=SETTINGS)] == [
        "copy", "distinct", "fourth"]


def test_the_plateau_counts_the_run_but_no_other_trial_whose_returns_are_identical_to_its_own(distributed_edge):
    run = distributed_edge.daily_returns
    copies = [run, *(run.copy() for _ in range(4))]
    assert plateau_fraction(run, copies) == 1 / 5
    verdict = evaluate_gates(distributed_edge, pd.DataFrame(index=run.index), 200, copies, settings=SETTINGS)
    assert not verdict.checks["G8"]


def test_the_plateau_passes_with_three_distinct_profitable_trials_of_five_including_the_run(distributed_edge):
    run = distributed_edge.daily_returns
    batch = [run, run * 2, run + 0.0001, -run, -run * 2]
    assert plateau_fraction(run, batch) == 3 / 5
    verdict = evaluate_gates(distributed_edge, pd.DataFrame(index=run.index), 200, batch, settings=SETTINGS)
    assert verdict.checks["G8"] and verdict.passed


def test_the_plateau_counts_a_failed_trial_as_an_unprofitable_one(distributed_edge):
    run = distributed_edge.daily_returns
    assert plateau_fraction(run, [run, run * 2, None, -run, -run * 2]) == 2 / 5
    assert plateau_fraction(run, [run, run * 2, run * 3, -run, -run * 2]) == 3 / 5
    assert plateau_fraction(run, [run, run * 2, -run, -run * 2]) == 2 / 4
    factors = pd.DataFrame(index=run.index)
    assert not evaluate_gates(distributed_edge, factors, 200, [run, run * 2, None, -run, -run * 2],
                              settings=SETTINGS).checks["G8"]


def test_the_plateau_needs_the_runs_own_returns_in_its_batch(distributed_edge):
    run = distributed_edge.daily_returns
    with pytest.raises(ValueError, match="own daily returns"):
        plateau_fraction(run, [run * 2, None])


def test_admission_takes_the_next_slot_position_after_every_consumed_one_including_lost_reads():
    holders = {"first": alpha(21), "second": alpha(22)}
    candidate = alpha(23)
    assert admit(candidate, {}, [], settings=SETTINGS) == Admission("slot", position=1)
    assert admit(candidate, holders, [1, 2], settings=SETTINGS) == Admission("slot", position=3)
    assert admit(candidate, holders, [1, 2, 3], settings=SETTINGS) == Admission("slot", position=4)
    assert admit(candidate, holders, (3, 1, 2), settings=SETTINGS) == Admission("slot", position=4)


def test_admission_overflows_once_the_windows_slot_positions_are_consumed():
    holders = {f"holder{index}": alpha(30 + index) for index in range(3)}
    candidate = alpha(29)
    assert SETTINGS.forward_slots == 5
    assert admit(candidate, holders, [1, 2, 3, 4], settings=SETTINGS) == Admission("slot", position=5)
    assert admit(candidate, holders, [1, 2, 3, 4, 5], settings=SETTINGS) == Admission("overflow")
    assert admit(candidate, holders, [1, 2], settings=settings(forward_slots=2)) == Admission("overflow")


def test_admission_refuses_a_near_copy_of_a_slot_holder_and_names_the_first_holder_it_copies():
    common = alpha(40)
    holders = {"first": alpha(41), "second": common + alpha(42) * 0.8, "third": common + alpha(43) * 0.8}
    assert not near_copy(holders["second"], holders["third"], settings=SETTINGS)
    copy = holders["third"] + alpha(44) * 0.2
    assert admit(copy, holders, [1, 2, 3], settings=SETTINGS) == Admission("near_copy", holder="third")
    assert admit(copy, holders, [1, 2, 3, 4, 5], settings=SETTINGS) == Admission("near_copy", holder="third")
    both = holders["second"] + holders["third"]
    assert admit(both, holders, [1, 2, 3], settings=SETTINGS) == Admission("near_copy", holder="second")
    late = alpha(45, start=holders["first"].index[-100])
    assert admit(late, holders, [1, 2, 3], settings=SETTINGS) == Admission("near_copy", holder="first")


def test_a_candidate_rows_stored_alpha_reads_back_as_its_dated_series():
    import json

    series = alpha(50)
    stored = stored_alpha(series)
    assert list(stored)[:2] == ["2020-01-01", "2020-01-02"] and len(stored) == 400
    restored = dated_alpha(json.loads(json.dumps(stored)))
    assert restored.index.equals(series.index) and restored.tolist() == series.tolist()
    assert not near_copy(restored, alpha(51), settings=SETTINGS) and near_copy(restored, series, settings=SETTINGS)
