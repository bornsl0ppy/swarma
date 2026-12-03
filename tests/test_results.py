import json
from pathlib import Path

import pandas as pd
import pytest

from swarms.trading.results import RunResult


@pytest.fixture
def accounting():
    return {
        "start": "2024-06-29", "end": "2024-07-04",
        "eligible_coin_counts": [2, 2, 3, 3, 3],
        "trades": [
            {"id": "long", "symbol": "BTCUSDT", "side": 1, "stake": 0.5,
             "entry_time": "2024-06-30T23:00:00Z", "exit_time": "2024-07-01T02:00:00Z",
             "entry_price": 100, "exit_price": 110, "exit_reason": "horizon"},
            {"id": "short", "symbol": "ETHUSDT", "side": -1, "stake": 0.25,
             "entry_time": "2024-07-01T10:00:00Z", "exit_time": "2024-07-02T01:00:00Z",
             "entry_price": 200, "exit_price": 180, "exit_reason": "delisting"},
        ],
        "daily_pnl": [
            {"trade_id": "long", "day": "2024-06-30", "gross_pnl": -0.025, "funding_pnl": -0.001},
            {"trade_id": "long", "day": "2024-07-01", "gross_pnl": 0.075, "funding_pnl": 0.00025},
            {"trade_id": "short", "day": "2024-07-01", "gross_pnl": 0.0125, "funding_pnl": 0.0005},
            {"trade_id": "short", "day": "2024-07-02", "gross_pnl": 0.0125, "funding_pnl": -0.00025},
        ],
        "cost_legs": [
            {"trade_id": "long", "kind": "entry", "time": "2024-06-30T23:00:00Z", "notional": 0.5},
            {"trade_id": "long", "kind": "exit", "time": "2024-07-01T02:00:00Z", "notional": 0.55},
            {"trade_id": "short", "kind": "entry", "time": "2024-07-01T10:00:00Z", "notional": 0.25},
            {"trade_id": "short", "kind": "exit", "time": "2024-07-02T01:00:00Z", "notional": 0.225},
        ],
    }


def test_daily_returns_book_marks_funding_and_costs_on_a_complete_utc_calendar(accounting):
    result = RunResult.model_validate(accounting)
    base = result.daily_returns(fee_per_side=0.0005)
    expected = pd.Series(
        [0, -0.02625, 0.08785, 0.0121375, 0],
        index=pd.date_range("2024-06-29", periods=5, tz="UTC", unit="ns"), name="return",
    )
    pd.testing.assert_series_equal(base, expected)
    stress = result.daily_returns(fee_per_side=0.001)
    assert base.sum() == pytest.approx(0.0737375)
    assert base.sum() - stress.sum() == pytest.approx(0.0007625)


def test_serialized_result_preserves_trades_and_coin_half_year_accounting(accounting):
    result = RunResult.model_validate(accounting)
    serialized = result.to_json()
    payload = json.loads(serialized)
    totals = payload["coin_half_year_totals"]
    assert [(row["symbol"], row["half_year"]) for row in totals] == [
        ("BTCUSDT", "2024-H1"), ("BTCUSDT", "2024-H2"), ("ETHUSDT", "2024-H2"),
    ]
    assert [row["gross_pnl"] for row in totals] == pytest.approx([-0.025, 0.075, 0.025])
    assert [row["cost_notional"] for row in totals] == pytest.approx([0.5, 0.55, 0.475])
    assert [row["funding_pnl"] for row in totals] == pytest.approx([-0.001, 0.00025, 0.00025])
    restored = RunResult.from_json(serialized)
    assert restored == result
    assert restored.to_json() == serialized
    pd.testing.assert_series_equal(restored.daily_returns(0.001), result.daily_returns(0.001))


@pytest.mark.parametrize("change", [
    lambda row: row.update(end=row["start"]),
    lambda row: row["eligible_coin_counts"].pop(),
    lambda row: row["trades"].append(row["trades"][0]),
    lambda row: row["trades"][0].update(exit_time="2024-06-29T00:00:00Z"),
    lambda row: row["daily_pnl"][0].update(day="2024-06-28"),
    lambda row: row["daily_pnl"][0].update(trade_id="missing"),
    lambda row: row["daily_pnl"][0].update(gross_pnl=1),
    lambda row: row["daily_pnl"].append(row["daily_pnl"][0]),
    lambda row: row["cost_legs"].pop(),
    lambda row: row["cost_legs"].append(row["cost_legs"][0]),
    lambda row: row["cost_legs"][0].update(time="2024-06-30T22:00:00Z"),
])
def test_result_rejects_incomplete_or_inconsistent_accounting(accounting, change):
    change(accounting)
    with pytest.raises(ValueError):
        RunResult.model_validate(accounting)


@pytest.mark.parametrize("leg_index", [0, 1, 2, 3])
def test_cost_legs_use_the_notional_at_each_fill(accounting, leg_index):
    accounting["cost_legs"][leg_index]["notional"] += 0.01
    with pytest.raises(ValueError, match="notional"):
        RunResult.model_validate(accounting)


@pytest.mark.parametrize("fee", [-0.0001, float("nan"), float("inf"), -float("inf")])
def test_daily_returns_reject_invalid_fee_arguments(accounting, fee):
    with pytest.raises(ValueError, match="fee"):
        RunResult.model_validate(accounting).daily_returns(fee)


@pytest.fixture
def open_accounting(accounting):
    for field in ("exit_time", "exit_price", "exit_reason"):
        del accounting["trades"][1][field]
    accounting["cost_legs"].pop()
    accounting["daily_pnl"].append(
        {"trade_id": "short", "day": "2024-07-03", "gross_pnl": 0.0125, "funding_pnl": 0},
    )
    accounting["boundary_marks"] = [
        {"trade_id": "short", "time": "2024-07-04T00:00:00Z", "price": 170},
    ]
    return accounting


def test_open_positions_are_valued_without_an_exit_or_an_exit_fee(open_accounting):
    result = RunResult.model_validate(open_accounting)
    expected = pd.Series(
        [0, -0.02625, 0.08785, 0.01225, 0.0125],
        index=pd.date_range("2024-06-29", periods=5, tz="UTC", unit="ns"), name="return",
    )
    pd.testing.assert_series_equal(result.daily_returns(0.0005), expected)
    restored = RunResult.from_json(result.to_json())
    assert restored == result
    assert restored.trades[1].exit_time is None


@pytest.mark.parametrize("field", ["exit_time", "exit_price", "exit_reason"])
def test_partial_exit_records_are_rejected(accounting, field):
    accounting["trades"][0][field] = None
    with pytest.raises(ValueError, match="together"):
        RunResult.model_validate(accounting)


def accounting_of_the_serialized_fixture():
    payload = json.loads((Path(__file__).parent / "fixtures" / "run_result.json").read_text())
    for derived in ("coin_half_year_totals", "entry_days", "coins_per_entry_day"):
        del payload[derived]
    return payload


def test_a_liquidation_inside_the_report_must_lose_its_whole_stake():
    payload = accounting_of_the_serialized_fixture()
    piece = next(piece for piece in payload["daily_pnl"]
                 if piece["trade_id"] == "liquidated-short" and piece["day"] == "2024-07-01")
    piece["gross_pnl"] = -.18
    with pytest.raises(ValueError, match="whole stake"):
        RunResult.model_validate(payload)


def test_a_carried_in_liquidation_is_not_checked_against_its_stake():
    payload = accounting_of_the_serialized_fixture()
    payload["start"] = "2024-07-01"
    payload["eligible_coin_counts"] = payload["eligible_coin_counts"][1:]
    payload["daily_pnl"] = [piece for piece in payload["daily_pnl"] if piece["day"] >= "2024-07-01"]
    payload["cost_legs"] = [leg for leg in payload["cost_legs"] if leg["kind"] == "exit"]
    payload["boundary_marks"] = [mark for mark in payload["boundary_marks"] if mark["time"] != "2024-06-30T00:00:00Z"]
    payload["boundary_marks"] += [{"price": 100.0, "time": "2024-07-01T00:00:00Z", "trade_id": "carry-long"},
                                  {"price": 205.0, "time": "2024-07-01T00:00:00Z", "trade_id": "liquidated-short"}]
    assert RunResult.model_validate(payload).trades[1].exit_reason == "liquidation"


def test_carry_in_positions_use_the_start_mark_and_do_not_repeat_entry_fees(accounting):
    accounting["start"] = "2024-07-01"
    accounting["eligible_coin_counts"] = [3, 3, 3]
    accounting["daily_pnl"].pop(0)
    accounting["cost_legs"].pop(0)
    accounting["boundary_marks"] = [
        {"trade_id": "long", "time": "2024-07-01T00:00:00Z", "price": 95},
    ]
    result = RunResult.model_validate(accounting)
    expected = pd.Series(
        [0.08785, 0.0121375, 0],
        index=pd.date_range("2024-07-01", periods=3, tz="UTC", unit="ns"), name="return",
    )
    pd.testing.assert_series_equal(result.daily_returns(0.0005), expected)
    assert RunResult.from_json(result.to_json()) == result


@pytest.mark.parametrize("change", [
    lambda row: row["daily_pnl"].pop(0),
    lambda row: row["daily_pnl"][0].update(day="2024-06-29"),
])
def test_daily_pieces_cover_exactly_the_active_days_even_when_pnl_is_zero(accounting, change):
    accounting["daily_pnl"][0].update(gross_pnl=0, funding_pnl=0)
    accounting["daily_pnl"][1]["gross_pnl"] = 0.05
    change(accounting)
    with pytest.raises(ValueError, match="active days"):
        RunResult.model_validate(accounting)


@pytest.mark.parametrize("entry_time,exit_time", [
    ("2024-06-27T00:00:00Z", "2024-06-28T00:00:00Z"),
    ("2024-07-04T00:00:00Z", None),
    ("2024-07-05T00:00:00Z", None),
])
def test_snapshot_excludes_trades_outside_the_reporting_period(accounting, entry_time, exit_time):
    trade = accounting["trades"][0]
    trade.update(entry_time=entry_time, exit_time=exit_time, exit_price=100 if exit_time else None,
                 exit_reason="signal" if exit_time else None)
    accounting["trades"] = [trade]
    accounting["daily_pnl"] = []
    accounting["cost_legs"] = [{
        "trade_id": "long", "kind": "exit" if exit_time else "entry",
        "time": exit_time or entry_time, "notional": 0.5,
    }]
    accounting["boundary_marks"] = [{
        "trade_id": "long", "time": "2024-06-29T00:00:00Z" if exit_time else "2024-07-04T00:00:00Z",
        "price": 100,
    }]
    with pytest.raises(ValueError, match="reporting period"):
        RunResult.model_validate(accounting)


@pytest.mark.parametrize("change", [
    lambda row: row["boundary_marks"].append(row["boundary_marks"][0]),
    lambda row: row["boundary_marks"].append({"trade_id": "missing", "time": "2024-07-04T00:00:00Z", "price": 1}),
    lambda row: row["boundary_marks"].append({"trade_id": "long", "time": "2024-07-04T00:00:00Z", "price": 110}),
])
def test_boundary_marks_cannot_be_duplicated_or_attached_to_unrelated_positions(open_accounting, change):
    change(open_accounting)
    with pytest.raises(ValueError, match="Boundary marks"):
        RunResult.model_validate(open_accounting)


def test_reporting_period_end_is_not_a_trade_exit_reason(accounting):
    accounting["trades"][0]["exit_reason"] = "end_of_period"
    with pytest.raises(ValueError, match="exit_reason"):
        RunResult.model_validate(accounting)


@pytest.mark.parametrize("serialized", ["{}", "[]", "null", "42"])
def test_serialized_result_requires_an_object_with_derived_totals(serialized):
    with pytest.raises(ValueError, match="totals"):
        RunResult.from_json(serialized)


@pytest.mark.parametrize("totals", [None, {}, [], [{"symbol": "BTCUSDT"}]])
def test_serialized_result_rejects_missing_or_malformed_accounting_summaries(accounting, totals):
    payload = json.loads(RunResult.model_validate(accounting).to_json())
    payload["coin_half_year_totals"] = totals
    with pytest.raises(ValueError, match="totals"):
        RunResult.from_json(json.dumps(payload))


def test_serialized_result_revalidates_accounting_records(accounting):
    payload = json.loads(RunResult.model_validate(accounting).to_json())
    payload["cost_legs"][0]["notional"] += 1
    with pytest.raises(ValueError, match="notional"):
        RunResult.from_json(json.dumps(payload))


def test_serialized_fixture_preserves_open_carry_in_and_liquidated_positions():
    serialized = (Path(__file__).parent / "fixtures" / "run_result.json").read_text()
    result = RunResult.from_json(serialized)
    assert result.to_json() == serialized
    assert result.trades[0].exit_time is None
    assert result.trades[1].exit_reason == "liquidation"
    expected = pd.Series(
        [-0.0311, -0.129995, 0.02],
        index=pd.date_range("2024-06-30", periods=3, tz="UTC", unit="ns"), name="return",
    )
    pd.testing.assert_series_equal(result.daily_returns(0.0005), expected)


def test_an_exit_at_the_report_edge_is_booked_only_in_the_next_report():
    trade = {"id": "long", "symbol": "BTCUSDT", "side": 1, "stake": 1,
             "entry_time": "2024-06-30T23:00:00Z", "entry_price": 100}
    mark = {"trade_id": "long", "time": "2024-07-01T00:00:00Z", "price": 110}
    before = RunResult.model_validate({
        "start": "2024-06-30", "end": "2024-07-01", "eligible_coin_counts": [1],
        "trades": [trade], "boundary_marks": [mark],
        "daily_pnl": [{"trade_id": "long", "day": "2024-06-30", "gross_pnl": 0.1, "funding_pnl": 0}],
        "cost_legs": [{"trade_id": "long", "kind": "entry", "time": trade["entry_time"], "notional": 1}],
    })
    trade.update(exit_time=mark["time"], exit_price=110, exit_reason="signal")
    after = RunResult.model_validate({
        "start": "2024-07-01", "end": "2024-07-02", "eligible_coin_counts": [1],
        "trades": [trade], "boundary_marks": [mark],
        "daily_pnl": [{"trade_id": "long", "day": "2024-07-01", "gross_pnl": 0, "funding_pnl": 0}],
        "cost_legs": [{"trade_id": "long", "kind": "exit", "time": mark["time"], "notional": 1.1}],
    })
    assert before.daily_returns(0).sum() == pytest.approx(0.1)
    assert after.daily_returns(0).sum() == 0
    assert before.daily_returns(0.0005).sum() + after.daily_returns(0.0005).sum() == pytest.approx(0.09895)
    invalid = before.model_dump()
    invalid["trades"] = [trade]
    with pytest.raises(ValueError, match="reporting period"):
        RunResult.model_validate(invalid)


def test_a_boolean_cannot_silently_select_the_long_side(accounting):
    accounting["trades"][0]["side"] = True
    with pytest.raises(ValueError, match="side"):
        RunResult.model_validate(accounting)


def test_skipped_entries_and_execution_flags_survive_serialization(accounting):
    accounting["skipped_entries"] = [{"symbol": "OTHERUSDT", "time": "2024-07-01T03:00:00Z",
                                       "reason": "insufficient_budget"}]
    accounting["flags"] = ["delisting_fallback:ETHUSDT"]
    result = RunResult.model_validate(accounting)
    restored = RunResult.from_json(result.to_json())
    assert restored.skipped_entries[0].reason == "insufficient_budget"
    assert restored.flags == ("delisting_fallback:ETHUSDT",)


def test_skipped_entry_must_belong_to_the_reporting_period(accounting):
    accounting["skipped_entries"] = [{"symbol": "OTHERUSDT", "time": "2024-07-04T00:00:00Z",
                                       "reason": "insufficient_budget"}]
    with pytest.raises(ValueError, match="Skipped"):
        RunResult.model_validate(accounting)


def test_entry_day_diagnostics_count_unique_entered_coins_and_ignore_skips(accounting):
    from datetime import date

    for trade_id, symbol in (('repeat', 'BTCUSDT'), ('second_coin', 'ETHUSDT')):
        accounting['trades'].append(accounting['trades'][0] | {'id': trade_id, 'symbol': symbol})
        accounting['daily_pnl'].extend(piece | {'trade_id': trade_id} for piece in list(accounting['daily_pnl']) if piece['trade_id'] == 'long')
        accounting['cost_legs'].extend(leg | {'trade_id': trade_id} for leg in list(accounting['cost_legs']) if leg['trade_id'] == 'long')
    accounting['skipped_entries'] = [{'symbol': 'OTHER', 'time': '2024-07-02T01:00Z', 'reason': 'ineligible'}]
    result = RunResult.model_validate(accounting)
    assert result.entry_days == (date(2024, 6, 30), date(2024, 7, 1))
    assert result.coins_per_entry_day == (2, 1)


def test_serialized_entry_diagnostics_are_derived_and_verified(accounting):
    result = RunResult.model_validate(accounting)
    serialized = result.to_json()
    payload = json.loads(serialized)
    assert payload['entry_days'] == ['2024-06-30', '2024-07-01']
    assert payload['coins_per_entry_day'] == [1, 1]
    assert RunResult.from_json(serialized) == result
    for field, wrong in [('entry_days', ['2024-06-29']), ('coins_per_entry_day', [3, 3])]:
        broken = payload | {field: wrong}
        with pytest.raises(ValueError, match='Entry diagnostics'):
            RunResult.from_json(json.dumps(broken))
