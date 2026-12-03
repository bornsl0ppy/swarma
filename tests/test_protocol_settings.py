from pathlib import Path

import pytest
from pydantic import ValidationError

from swarms.trading.protocol_settings import ProtocolSettings


def test_protocol_declaration_is_complete_immutable_and_ignores_environment(monkeypatch):
    monkeypatch.setenv("SCHWARMA_FEE", "0.9")
    settings = ProtocolSettings.load(Path("plans/protocol-settings.json"))
    assert settings.base_fee_per_side == 0.0005
    assert (settings.allocation_enabled, settings.forward_confidence) == (True, .95)
    assert (settings.forward_retirement_days, settings.forward_trailing_days, settings.forward_drop_days) == (1095, 730, 365)
    with pytest.raises(ValidationError):
        settings.base_fee_per_side = 0.9
    declaration = settings.model_dump()
    declaration.pop("base_fee_per_side")
    with pytest.raises(ValidationError, match="base_fee_per_side"):
        ProtocolSettings.model_validate(declaration)


@pytest.mark.parametrize("changes", [
    {"funding_delay_minutes": 4}, {"metrics_delay_seconds": 299},
    {"base_fee_per_side": float("nan")}, {"listing_age_days": True},
    {"pbo_blocks": 3}, {"reference_tail_fraction": .6},
    {"reference_min_coins": 2}, {"consistency_period_months": 5},
    {"stress_fee_per_side": .0001}, {"search_start": "yesterday"},
    {"allocation_enabled": False}, {"forward_confidence": None}, {"forward_confidence": .5},
    {"forward_retirement_days": 0}, {"forward_trailing_days": 0}, {"forward_drop_days": 0},
    {"candidate_correlation_limit": 1.}, {"candidate_correlation_limit": -.1}, {"candidate_correlation_min_days": 0},
])
def test_protocol_rejects_invalid_or_unapproved_declarations(changes):
    declaration = ProtocolSettings.load("plans/protocol-settings.json").model_dump()
    with pytest.raises(ValidationError):
        ProtocolSettings.model_validate(declaration | changes)


def test_allocation_is_declared_at_a_forward_bound_or_not_at_all():
    declaration = ProtocolSettings.load("plans/protocol-settings.json").model_dump()
    assert ProtocolSettings.model_validate(declaration | {"forward_confidence": .99}).forward_confidence == .99
    switched_off = ProtocolSettings.model_validate(declaration | {"allocation_enabled": False, "forward_confidence": None})
    assert (switched_off.allocation_enabled, switched_off.forward_confidence) == (False, None)
    with pytest.raises(ValidationError, match="exactly when a forward bound is declared"):
        ProtocolSettings.model_validate(declaration | {"allocation_enabled": False})


def test_execution_uses_the_declared_notional_budget():
    from swarms.trading.execution import MarketData, run
    from tests.test_execution import market, signals

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    settings = ProtocolSettings.model_validate(settings.model_dump() | {"concurrent_notional_budget": .4})
    data = market()
    result = run(MarketData(**{name: data[name] for name in
                 ("klines", "mark_prices", "funding", "eligibility", "metadata")}),
                 signals(("AAA", "2024-01-01T01:00Z", 1)), start=data["start"], end=data["end"],
                 horizon=2, settings=settings)
    assert result.trades[0].stake == .4


def test_simulation_rejects_conflicting_legacy_protocol_numbers():
    from swarms.trading.protocol_simulator import simulate_window
    from tests.test_protocol_simulator import SHAPE, model

    manifest = model(base_fee_per_side=.1)
    with pytest.raises(ValueError, match="base_fee_per_side"):
        simulate_window(manifest, SHAPE, manifest["scenarios"][0], 17,
                        settings=ProtocolSettings.load("plans/protocol-settings.json"))


def test_simulation_cli_preserves_existing_reports(tmp_path):
    from scripts.simulate_protocol import main

    report = tmp_path / "recorded.json"
    report.write_text("historical evidence")
    with pytest.raises(FileExistsError):
        main(["--manifest", "unused.json", "--window-manifest", "unused.json", "--window-sha256", "a" * 64,
              "--output", str(report)])
    assert report.read_text() == "historical evidence"


def test_statistics_use_declared_annualization_and_reference_collinearity_limits():
    import numpy as np
    import pandas as pd
    from swarms.trading.statistics import fit_alpha, sharpe_statistics

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    rng = np.random.default_rng(48)
    index = pd.date_range("2020-01-01", periods=100, tz="UTC")
    returns = pd.Series(rng.normal(.01, .02, len(index)), index=index)
    baseline = sharpe_statistics(returns, settings=settings)
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"annualization_days": 252})
    measured = sharpe_statistics(returns, settings=changed)
    assert measured.daily_sharpe == baseline.daily_sharpe
    assert measured.annual_sharpe == pytest.approx(baseline.daily_sharpe * np.sqrt(252))
    market = rng.normal(size=len(index))
    factors = pd.DataFrame({"B": market, "M_LO": market + rng.normal(0, .5, len(index))}, index=index)
    assert not fit_alpha(returns, factors, settings=settings).dropped_factors
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"reference_vif_limit": 2})
    assert fit_alpha(returns, factors, settings=changed).dropped_factors == ("M_LO",)


@pytest.mark.parametrize("changes,gate", [
    ({"dsr_threshold": 1.}, "G1"), ({"recent_years": 4}, "G4"),
    ({"minimum_entries": 2000}, "G6"), ({"plateau_fraction": .75}, "G8"),
    ({"drawdown_volatility_multiple": .001}, "G5"), ({"concentration_coins": 3}, "G9"),
])
def test_search_gate_verdicts_follow_the_declared_limits(changes, gate):
    import numpy as np
    import pandas as pd
    from swarms.trading.gates import GateInput, evaluate_gates

    days = pd.date_range("2020-01-01", "2023-01-01", inclusive="left", tz="UTC")
    returns = pd.Series(np.random.default_rng(321).normal(.001, .01, len(days)), index=days)
    inputs = GateInput(returns, returns, tuple(days), tuple(returns), {"A": 1., "B": 1., "C": 1.})
    factors = pd.DataFrame(index=days)
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    batch = [returns, returns * 2, -returns, -returns * 2]
    assert evaluate_gates(inputs, factors, 1, batch, settings=settings).checks[gate]
    changed = ProtocolSettings.model_validate(settings.model_dump() | changes)
    assert not evaluate_gates(inputs, factors, 1, batch, settings=changed).checks[gate]


def test_candidate_selection_uses_both_declared_limits():
    import numpy as np
    import pandas as pd
    from swarms.trading.gates import Candidate, GateResult, select_candidates

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    days = pd.date_range("2020-01-01", periods=400, tz="UTC")
    candidates = [Candidate(str(index), str(index), GateResult({f"G{n}": True for n in range(1, 10)}, .9),
                            pd.Series(np.random.default_rng(index).normal(0, .01, len(days)), index=days))
                  for index in range(4)]
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"campaign_candidate_limit": 2, "pbo_threshold": .25})
    assert len(select_candidates(candidates, .24, settings=changed)) == 2
    assert not select_candidates(candidates, .25, settings=changed)


def test_near_copies_use_the_declared_correlation_limit_and_minimum_shared_days():
    import numpy as np
    import pandas as pd
    from swarms.trading.gates import near_copy

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    assert (settings.candidate_correlation_limit, settings.candidate_correlation_min_days) == (.7, 365)
    random = np.random.default_rng(5)
    days = pd.date_range("2020-01-01", periods=400, tz="UTC")
    first, noise, independent = (pd.Series(random.normal(0, .01, len(days)), index=days) for _ in range(3))
    related = first + 1.5 * noise
    assert not near_copy(first, related, settings=settings) and not near_copy(first, independent, settings=settings)
    looser = ProtocolSettings.model_validate(settings.model_dump() | {"candidate_correlation_limit": .4})
    assert near_copy(first, related, settings=looser)
    longer = ProtocolSettings.model_validate(settings.model_dump() | {"candidate_correlation_min_days": 401})
    assert near_copy(first, independent, settings=longer)


def test_fee_stress_flows_through_daily_trade_and_coin_gate_inputs():
    from swarms.trading.gates import gate_input
    from swarms.trading.results import RunResult

    result = RunResult.from_json(Path("tests/fixtures/run_result.json").read_text())
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"base_fee_per_side": .002, "stress_fee_per_side": .003})
    measured = gate_input(result, settings=changed)
    assert measured.daily_returns.equals(result.daily_returns(.002))
    assert measured.stressed_returns.equals(result.daily_returns(.003))
    assert sum(measured.trade_pnl) == pytest.approx(measured.daily_returns.sum())
    assert sum(measured.coin_pnl.values()) == pytest.approx(measured.daily_returns.sum())


def test_simulation_uncertainty_uses_the_declared_z_score():
    from swarms.trading.protocol_simulator import summarize_windows
    from tests.test_protocol_simulator import model, window

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"simulation_uncertainty_z": 1.})
    manifest = model()
    rows = [window(null_admitted=1, null_loss=index / 100, null_full_size=index % 2 == 0) for index in range(100)]
    records = [index / 100 for index in range(100)]
    baseline = summarize_windows(rows, records, manifest, settings=settings)
    measured = summarize_windows(rows, records, manifest, settings=changed)
    for measure in ("any_null_full_size", "null_admitted", "admitted_null_loss", "mean_null_loss"):
        assert measured[measure]["upper"] < baseline[measure]["upper"]


def test_simulation_loss_tail_names_its_declared_probability():
    from swarms.trading.protocol_simulator import summarize_windows
    from tests.test_protocol_simulator import model, window

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"simulation_loss_quantile": .9})
    manifest = model()

    def rows(count, admitted, loss):
        return [window(null_admitted=int(index < admitted), null_loss=loss(index)) for index in range(count)]

    measured = summarize_windows(rows(100, 100, lambda index: index / 100), [0., .1], manifest, settings=changed)
    assert measured["null_loss_quantile"]["probability"] == .9
    assert measured["null_loss_quantile"]["estimate"] == .9
    occasional = rows(1024, 60, lambda index: .3 * (index < 60))
    assert summarize_windows(occasional, [0., .1], manifest, settings=changed)["null_loss_quantile"]["upper"] == 0
    assert summarize_windows(occasional, [0., .1], manifest, settings=settings)["null_loss_quantile"]["upper"] == .3


@pytest.mark.parametrize("changes,expected", [
    ({"reference_min_coins": 10}, 0.),
    ({"reference_momentum_days": 31}, 0.),
    ({"reference_lag_days": 2}, 0.),
    ({"reference_tail_fraction": .2}, .04),
    ({"reference_long_short_leg": .25}, .015),
    ({"concurrent_notional_budget": 2.}, .06),
])
def test_reference_portfolios_use_declared_eligibility_ranking_and_leg_sizes(changes, expected):
    from datetime import date
    import pandas as pd
    from swarms.trading.references import reference_returns
    from tests.test_references import market_fixture

    market = market_fixture()
    for coin in range(9):
        symbol = market.klines.symbol.eq(f"C{coin:02d}")
        ranking = market.klines.close_time.eq(pd.Timestamp("2024-01-31T00:00Z"))
        trading = market.klines.open_time.eq(pd.Timestamp("2024-02-01T00:00Z"))
        market.klines.loc[symbol & (ranking | trading), ["close", "high"]] = 100. + coin
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    settings = ProtocolSettings.model_validate(settings.model_dump() | {"base_fee_per_side": 0.})
    baseline = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=settings)
    assert baseline.M_LS.iloc[0] == pytest.approx(.03)
    changed = ProtocolSettings.model_validate(settings.model_dump() | changes)
    measured = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=changed)
    assert measured.M_LS.iloc[0] == pytest.approx(expected)


def test_forward_sizing_uses_declared_first_review_interval_trailing_window_and_target():
    import numpy as np
    import pandas as pd
    from swarms.trading.protocol_simulator import follow_forward
    from swarms.trading.statistics import sharpe_lower_bound

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    settings = ProtocolSettings.model_validate(settings.model_dump() | {
        "forward_initial_days": 30, "forward_review_days": 11,
        "forward_trailing_days": 20, "full_size_sharpe_bound": 100.,
    })
    days = pd.date_range("2027-01-01", periods=60, tz="UTC")
    returns = pd.Series(np.random.default_rng(17).normal(.003, .001, len(days)), index=days)
    record = follow_forward(returns, pd.DataFrame(index=days), pd.Series(dtype=float), settings=settings)
    expected = min(sharpe_lower_bound(returns.iloc[:30], .95, settings=settings),
                   sharpe_lower_bound(returns.iloc[10:30], .95, settings=settings)) / 100
    assert 0 < expected < 1
    assert record.sizes[:30] == (0.,) * 30
    assert record.sizes[30:41] == pytest.approx([expected] * 11)
    assert record.sizes[41] != record.sizes[40]
    assert record.drop_reason is None


def test_forward_admissions_use_the_declared_window_slot_limit():
    from swarms.trading.protocol_simulator import simulate_window
    from tests.test_protocol_simulator import SHAPE, model

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    settings = ProtocolSettings.model_validate(settings.model_dump() | {"forward_slots": 2})
    manifest = model(campaigns_per_window=2, planted_hypotheses=3, planted_annual_alpha_sharpe=8.,
                     planted_hypothesis_sharpe_step=2., forward_slots=2)
    outcome = simulate_window(manifest, SHAPE, manifest["scenarios"][0], 23, planted=True, settings=settings)
    assert outcome["admitted"] == 2
    assert outcome["overflow"] == 1
    assert outcome["campaigns"] == 1


def test_entry_fraction_changes_whether_a_small_remaining_budget_can_enter():
    import pandas as pd
    from swarms.trading.execution import MarketData, run
    from tests.test_execution import market, signals

    data = market(symbols=("AAA", "BBB", "CCC"))
    second_day = data["eligibility"].day.eq(pd.Timestamp("2024-01-02T00:00Z"))
    data["eligibility"].loc[second_day, "eligible"] = data["eligibility"].symbol.eq("CCC")
    market_data = MarketData(**{name: data[name] for name in
                            ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    entries = signals(("AAA", "2024-01-01T01:00Z", 1), ("BBB", "2024-01-01T01:00Z", 1),
                      ("CCC", "2024-01-02T00:00Z", 1))
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    baseline = run(market_data, entries, start=data["start"], end=data["end"], horizon=40, settings=settings)
    assert [entry.symbol for entry in baseline.skipped_entries] == ["CCC"]
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"minimum_entry_fraction": .25})
    measured = run(market_data, entries, start=data["start"], end=data["end"], horizon=40, settings=changed)
    assert measured.trades[-1].symbol == "CCC"
    assert measured.trades[-1].stake == pytest.approx(1 / 3)


def test_liquidation_sensitivity_uses_declared_stress_fees():
    from swarms.trading.execution import liquidation_exit

    arguments = dict(side=-1, entry_price=100., stake=1., cumulative_funding=0.,
                     mark_open=100., mark_high=198.6, mark_low=100.,
                     tiers=[{"notional_cap": None, "rate": .005, "cumulative_amount": 0.}])
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    assert liquidation_exit(**arguments, settings=settings) is None
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"stress_fee_per_side": .002})
    assert liquidation_exit(**arguments, settings=changed)[1] == "depleted_collateral"


@pytest.mark.parametrize("changes,pooled", [
    ({"concentration_days": 6}, True), ({"concentration_months": 6}, True),
    ({"concentration_trades": 6}, False),
])
def test_concentration_removals_use_declared_counts(changes, pooled):
    import pandas as pd
    from swarms.trading.gates import GateInput, evaluate_holdout

    days = pd.date_range("2024-01-01", periods=366, tz="UTC")
    returns = pd.Series(0., index=days)
    returns.iloc[[0, 31, 60, 91, 121, 152]] = .1
    inputs = GateInput(returns, returns, (), (.1,) * 6, {"A": .3, "B": .3}, pooled=pooled)
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    assert evaluate_holdout(inputs, settings=settings).checks["G7"]
    changed = ProtocolSettings.model_validate(settings.model_dump() | changes)
    assert not evaluate_holdout(inputs, settings=changed).checks["G7"]


def test_consistency_uses_declared_calendar_periods_and_profitable_fraction():
    import numpy as np
    import pandas as pd
    from swarms.trading.gates import GateInput, evaluate_gates

    days = pd.date_range("2020-01-01", "2023-01-01", inclusive="left", tz="UTC")
    returns = pd.Series(np.where((days.month - 1) % 6 < 3, .002, -.001), index=days)
    inputs = GateInput(returns, returns, tuple(days), (), {"A": 1., "B": 1.})
    factors = pd.DataFrame(index=days)
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    assert evaluate_gates(inputs, factors, 1, [returns], settings=settings).checks["G3"]
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"consistency_period_months": 3})
    assert not evaluate_gates(inputs, factors, 1, [returns], settings=changed).checks["G3"]
    changed = ProtocolSettings.model_validate(changed.model_dump() | {"profitable_period_fraction": .5})
    assert evaluate_gates(inputs, factors, 1, [returns], settings=changed).checks["G3"]


@pytest.mark.parametrize("changes,field,index,baseline_missing", [
    ({"funding_delay_minutes": 120.}, "funding_rate", 1, False),
    ({"metrics_delay_seconds": 7200.}, "open_interest", 0, False),
    ({"funding_staleness_hours": 2.}, "funding_rate", 2, False),
    ({"metrics_staleness_hours": 2.}, "open_interest", 1, True),
    ({"premium_staleness_bars": 2}, "premium_close", 1, True),
])
def test_input_availability_uses_declared_delays_and_staleness(changes, field, index, baseline_missing):
    from dataclasses import replace
    import pandas as pd
    from swarms.trading.strategy_inputs import prepare_inputs
    from tests.test_strategy_inputs import market

    source = market(periods=4, symbols=("A",))
    observed = pd.Timestamp("2024-01-01T00:00Z")
    funding = pd.DataFrame({"symbol": ["A"], "settlement_time": [observed], "available_at": [observed],
                            "rate": [.001], "interval_hours": [8.], "mark_price": [100.]})
    source = replace(source, funding=funding)
    metrics = pd.DataFrame({"symbol": ["A"], "observed_at": [observed], "available_at": [observed], "open_interest": [100.]})
    premium = pd.DataFrame({"symbol": ["A"], "open_time": [observed - pd.Timedelta(hours=1)],
                           "close_time": [observed], "available_at": [observed], "close": [.001]})
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    _, baseline, _ = prepare_inputs(source, timeframe_hours=1, metrics=metrics, premium=premium, settings=settings)
    assert pd.isna(baseline[field].A.iloc[index]) == baseline_missing
    changed = ProtocolSettings.model_validate(settings.model_dump() | changes)
    _, measured, _ = prepare_inputs(source, timeframe_hours=1, metrics=metrics, premium=premium, settings=changed)
    assert pd.isna(measured[field].A.iloc[index]) != baseline_missing


def test_pbo_block_count_controls_the_minimum_common_span():
    import numpy as np
    import pandas as pd
    from swarms.trading.statistics import probability_of_backtest_overfitting

    days = pd.date_range("2024-01-01", periods=8, tz="UTC")
    returns = pd.DataFrame(np.random.default_rng(7).normal(size=(8, 3)), index=days)
    returns[0] += 10.
    factors = pd.DataFrame(index=days)
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    assert probability_of_backtest_overfitting(returns, factors, settings=settings).probability is None
    changed = ProtocolSettings.model_validate(settings.model_dump() | {"pbo_blocks": 4})
    assert probability_of_backtest_overfitting(returns, factors, settings=changed).probability < 1.


def test_synthetic_reference_market_uses_declared_funding_and_base_costs():
    import numpy as np
    from swarms.trading.protocol_simulator import generate_market
    from tests.test_protocol_simulator import model

    manifest = model(search_days=40, holdout_days=10, forward_days=10, eligible_coins_end=20)
    settings = ProtocolSettings.load("plans/protocol-settings.json")
    baseline = generate_market(manifest, manifest["scenarios"][0], 17, settings=settings)
    free_funding = ProtocolSettings.model_validate(settings.model_dump() | {"simulation_daily_funding_rate": 0.})
    changed = generate_market(manifest, manifest["scenarios"][0], 17, settings=free_funding)
    np.testing.assert_allclose(changed.factors.B - baseline.factors.B, .00001, atol=1e-14)
    np.testing.assert_allclose(changed.factors.M_LS, baseline.factors.M_LS, atol=1e-14)
    free_fills = ProtocolSettings.model_validate(settings.model_dump() | {"base_fee_per_side": 0.})
    changed = generate_market(manifest, manifest["scenarios"][0], 17, settings=free_fills)
    np.testing.assert_allclose(changed.factors.iloc[0] - baseline.factors.iloc[0], .0005, atol=1e-14)
