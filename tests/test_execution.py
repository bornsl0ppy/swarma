from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import MarketData, run


def market(prices=None, symbols=("AAA",), start="2024-01-01", periods=48):
    opened = pd.date_range(start, periods=periods, freq="1h", tz="UTC")
    prices = np.ones(periods + 1) * 100 if prices is None else np.asarray(prices)
    tables = []
    for symbol in symbols:
        tables.append(pd.DataFrame({
            "symbol": symbol, "open_time": opened,
            "close_time": opened + pd.Timedelta(hours=1),
            "available_at": opened + pd.Timedelta(hours=1),
            "open": prices[:-1], "close": prices[1:],
            "high": np.maximum(prices[:-1], prices[1:]),
            "low": np.minimum(prices[:-1], prices[1:]),
        }))
    bars = pd.concat(tables, ignore_index=True)
    days = pd.date_range(start, periods=(periods + 23) // 24, freq="D", tz="UTC")
    return {
        "klines": bars, "mark_prices": bars.copy(),
        "funding": pd.DataFrame(columns=["symbol", "settlement_time", "available_at", "rate", "mark_price"]),
        "signals": pd.DataFrame(columns=["symbol", "decision_time", "side"]),
        "eligibility": pd.DataFrame([{"day": day, "symbol": symbol, "eligible": True}
                                      for day in days for symbol in symbols]),
        "metadata": {"symbols": {symbol: {} for symbol in symbols},
                     "maintenance_margin_tiers": [{"notional_cap": None, "rate": .005, "cumulative_amount": 0}]},
        "start": pd.Timestamp(start).date(),
        "end": (opened[-1] + pd.Timedelta(hours=1)).date(),
        "horizon": 2,
    }


def execute(inputs):
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    return run(data, inputs["signals"], start=inputs["start"], end=inputs["end"], horizon=inputs["horizon"], settings=SETTINGS)


def signals(*rows):
    return pd.DataFrame([{"symbol": symbol, "decision_time": pd.Timestamp(time), "side": side}
                         for symbol, time, side in rows])


def test_signal_at_close_enters_next_open_and_horizon_books_daily_gross_and_fill_notional():
    inputs = market(np.r_[100, 100, 110, 120, np.full(45, 120)])
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    result = execute(inputs)
    trade, = result.trades
    assert trade.entry_time == pd.Timestamp("2024-01-01T01:00Z")
    assert trade.exit_time == pd.Timestamp("2024-01-01T03:00Z")
    assert trade.entry_price == 100
    assert trade.exit_price == 120
    assert trade.exit_reason == "horizon"
    assert [leg.notional for leg in result.cost_legs] == pytest.approx([1, 1.2])
    assert result.daily_returns(.0005).tolist() == pytest.approx([.1989, 0])


def test_midnight_marks_split_pnl_and_reporting_boundaries_do_not_close_positions():
    prices = np.full(73, 100.)
    prices[24:] = 110
    prices[25:] = 120
    prices[48:] = 130
    inputs = market(prices, periods=72)
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", -1))
    inputs.update(horizon=100, start=pd.Timestamp("2024-01-02").date(), end=pd.Timestamp("2024-01-03").date())
    result = execute(inputs)
    assert len(result.trades) == 1
    assert result.trades[0].exit_time is None
    assert result.cost_legs == ()
    assert [(mark.time, mark.price) for mark in result.boundary_marks] == [
        (pd.Timestamp("2024-01-02T00:00Z"), 110),
        (pd.Timestamp("2024-01-03T00:00Z"), 130),
    ]
    assert result.daily_returns(.0005).tolist() == pytest.approx([-.2])


def test_funding_uses_settlement_mark_and_is_charged_before_an_exit_at_settlement():
    inputs = market(symbols=("AAA", "BBB"))
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", 1), ("BBB", "2024-01-01T23:00Z", -1))
    inputs["funding"] = pd.DataFrame([
        {"symbol": symbol, "settlement_time": pd.Timestamp("2024-01-02T00:00Z"),
         "available_at": pd.Timestamp("2024-01-02T00:01Z"), "rate": .01, "mark_price": 120}
        for symbol in ("AAA", "BBB")
    ])
    result = execute(inputs)
    assert [piece.funding_pnl for piece in result.daily_pnl] == pytest.approx([0, -.006, 0, .006])
    inputs["horizon"] = 1
    result = execute(inputs)
    assert [piece.funding_pnl for piece in result.daily_pnl] == pytest.approx([0, -.006, 0, .006])


def test_eligibility_changes_block_entries_and_record_skips_without_forcing_exits():
    inputs = market(symbols=("AAA", "BBB", "CCC"))
    inputs["horizon"] = 30
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1), ("BBB", "2024-01-01T01:00Z", 1),
                                ("CCC", "2024-01-02T00:00Z", 1))
    rows = inputs["eligibility"]
    rows.loc[(rows.day == pd.Timestamp("2024-01-02T00:00Z")) & (rows.symbol != "CCC"), "eligible"] = False
    result = execute(inputs)
    assert [trade.symbol for trade in result.trades] == ["AAA", "BBB"]
    assert [trade.stake for trade in result.trades] == pytest.approx([1 / 3, 1 / 3])
    assert all(trade.exit_time == pd.Timestamp("2024-01-02T07:00Z") for trade in result.trades)
    assert len(result.skipped_entries) == 1
    assert result.skipped_entries[0].symbol == "CCC"
    assert result.skipped_entries[0].reason == "insufficient_budget"


def test_all_due_exits_free_normalized_budget_before_same_open_entries_after_a_loss():
    prices = np.full(49, 100.)
    prices[24:] = 80
    inputs = market(prices, symbols=("AAA", "ZZZ"))
    inputs["horizon"] = 23
    rows = inputs["eligibility"]
    rows.loc[(rows.day == pd.Timestamp("2024-01-01T00:00Z")) & (rows.symbol == "AAA"), "eligible"] = False
    rows.loc[(rows.day == pd.Timestamp("2024-01-02T00:00Z")) & (rows.symbol == "ZZZ"), "eligible"] = False
    inputs["signals"] = signals(("ZZZ", "2024-01-01T01:00Z", 1), ("AAA", "2024-01-02T00:00Z", 1))
    result = execute(inputs)
    assert [trade.symbol for trade in result.trades] == ["ZZZ", "AAA"]
    assert [trade.stake for trade in result.trades] == [1, 1]
    assert result.skipped_entries == ()
    assert result.daily_returns(0).sum() == pytest.approx(-.2)


def test_delisting_closes_at_verified_settlement_even_without_a_final_traded_bar():
    inputs = market(symbols=("AAA", "BBB"))
    stop = pd.Timestamp("2024-01-02T00:00Z")
    for table in ("klines", "mark_prices"):
        frame = inputs[table]
        inputs[table] = frame[(frame.symbol != "AAA") | (frame.close_time <= stop)]
    inputs["metadata"]["symbols"]["AAA"] = {"delisted_at": stop.isoformat(), "settlement_price": 75,
                                               "settlement_source": "synthetic_verified_record"}
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", 1))
    inputs["horizon"] = 100
    result = execute(inputs)
    trade, = result.trades
    assert trade.exit_time == stop
    assert trade.exit_reason == "delisting"
    assert trade.exit_price == 75
    assert result.daily_returns(0).tolist() == pytest.approx([0, -.125])
    assert result.flags == ()


def test_unverified_delisting_uses_last_mark_and_flags_the_result():
    inputs = market()
    stop = pd.Timestamp("2024-01-02T00:00Z")
    inputs["klines"] = inputs["klines"][inputs["klines"].close_time <= stop]
    inputs["mark_prices"] = inputs["mark_prices"][inputs["mark_prices"].close_time <= stop].copy()
    inputs["mark_prices"].loc[inputs["mark_prices"].close_time == stop, "close"] = 90
    inputs["mark_prices"].loc[inputs["mark_prices"].close_time == stop, "low"] = 90
    inputs["metadata"]["symbols"]["AAA"] = {"delisted_at": stop.isoformat(), "settlement_price": 75}
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", 1))
    inputs["horizon"] = 100
    result = execute(inputs)
    assert result.trades[0].exit_price == 90
    assert result.flags == ("delisting_fallback:AAA",)


def test_one_x_short_liquidates_on_mark_high_at_maintenance_margin_boundary():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = 205
    result = execute(inputs)
    trade, = result.trades
    assert trade.exit_reason == "liquidation"
    assert trade.exit_price == pytest.approx(200 / 1.005)
    assert pd.Timestamp("2024-01-01T02:00Z") < trade.exit_time < pd.Timestamp("2024-01-01T03:00Z")
    assert result.daily_returns(0).sum() == pytest.approx(-1)


@pytest.mark.parametrize("funding_rate", [0., .01, -.01])
def test_a_liquidated_short_loses_exactly_its_stake_before_fees_and_pays_fees_on_the_exit_at_the_trigger(funding_rate):
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T03:00Z"), "high"] = 205
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T02:00Z"),
                                      "available_at": pd.Timestamp("2024-01-01T02:01Z"), "rate": funding_rate,
                                      "mark_price": 100}])
    result = execute(inputs)
    trade, = result.trades
    trigger = 200 / 1.005
    assert (trade.exit_reason, trade.exit_price) == ("liquidation", pytest.approx(trigger))
    assert [leg.notional for leg in result.cost_legs] == pytest.approx([1, trigger / 100])
    piece, = result.daily_pnl
    assert (piece.gross_pnl, piece.funding_pnl) == (pytest.approx(-1 - funding_rate), pytest.approx(funding_rate))
    assert result.daily_returns(.0005).sum() == pytest.approx(-1 - .0005 * (1 + trigger / 100))


def test_the_margin_a_liquidation_leaves_is_lost_on_the_liquidation_day():
    inputs = market(np.r_[100, 100, np.full(47, 150)])
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 30
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-02T03:00Z"), "high"] = 205
    result = execute(inputs)
    assert result.trades[0].exit_reason == "liquidation"
    assert [(piece.day.isoformat(), piece.gross_pnl) for piece in result.daily_pnl] == [
        ("2024-01-01", pytest.approx(-.5)), ("2024-01-02", pytest.approx(-.5))]


def test_a_stricter_maintenance_table_never_books_a_higher_pnl_on_one_price_path():
    tables = ([{"notional_cap": None, "rate": .005, "cumulative_amount": 0.}],
              [{"notional_cap": None, "rate": .2, "cumulative_amount": 0.}],
              [{"notional_cap": 1.2, "rate": .2, "cumulative_amount": 0.}, {"notional_cap": None, "rate": .5, "cumulative_amount": .36}],
              [{"notional_cap": None, "rate": .5, "cumulative_amount": 0.}],
              [{"notional_cap": None, "rate": .6, "cumulative_amount": 0.}])
    pnl, exits = [], []
    for tiers in tables:
        inputs = market(np.r_[100, 100, 120, np.full(46, 145)])
        inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
        inputs["horizon"] = 10
        inputs["metadata"]["maintenance_margin_tiers"] = tiers
        inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T03:00Z"), "high"] = 160
        result = execute(inputs)
        pnl.append(result.daily_returns(0).sum())
        exits.append(result.trades[0].exit_reason)
    assert exits == ["horizon", "horizon", "liquidation", "liquidation", "liquidation"]
    assert pnl == sorted(pnl, reverse=True)
    assert pnl == pytest.approx([-.45, -.45, -1, -1, -1])


def test_historical_maintenance_tier_changes_apply_only_when_effective():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["metadata"]["maintenance_margin_tiers"] = [
        {"effective_at": "2024-01-01T00:00Z", "notional_cap": None, "rate": .005, "cumulative_amount": 0},
        {"effective_at": "2024-01-01T03:00Z", "notional_cap": None, "rate": .1, "cumulative_amount": 0},
    ]
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time.isin(pd.to_datetime(["2024-01-01T02:00Z", "2024-01-01T03:00Z"])), "high"] = 190
    result = execute(inputs)
    trade, = result.trades
    assert pd.Timestamp("2024-01-01T03:00Z") < trade.exit_time < pd.Timestamp("2024-01-01T04:00Z")
    assert trade.exit_price == pytest.approx(200 / 1.1)


def test_liquidation_uses_the_tier_of_mark_notional_instead_of_entry_notional():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["metadata"]["maintenance_margin_tiers"] = [
        {"notional_cap": 1.5, "rate": .005, "cumulative_amount": 0},
        {"notional_cap": None, "rate": .1, "cumulative_amount": .1425},
    ]
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = 198
    result = execute(inputs)
    assert result.trades[0].exit_reason == "liquidation"
    assert result.trades[0].exit_price == pytest.approx(214.25 / 1.1)


@pytest.mark.parametrize("funding_rate,mark_high", [(0, 198.8), (-.01, 198.5)])
def test_a_crossing_of_only_the_depleted_trigger_liquidates_there_and_is_flagged(funding_rate, mark_high):
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = mark_high
    if funding_rate:
        inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T02:00Z"),
                                          "available_at": pd.Timestamp("2024-01-01T02:01Z"),
                                          "rate": funding_rate, "mark_price": 100}])
    result = execute(inputs)
    trade, = result.trades
    assert trade.exit_reason == "liquidation"
    assert sum(piece.gross_pnl + piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(-1)
    assert result.flags == ("worst_case_liquidation:depleted_collateral:AAA:2024-01-01T02:00:00+00:00",)


@pytest.mark.parametrize("paid_funding,crossing_high", [(0., 198.9), (-.01, 198.)])
def test_the_liquidation_exit_names_the_worst_case_it_resolved(paid_funding, crossing_high):
    from swarms.trading.execution import liquidation_exit
    from swarms.trading.protocol_settings import ProtocolSettings

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    arguments = dict(side=-1, entry_price=100., stake=1., cumulative_funding=paid_funding, mark_open=100., mark_low=100.,
                     tiers=[{"notional_cap": None, "rate": .005, "cumulative_amount": 0.}], settings=settings)
    collateral = 1 - settings.stress_fee_per_side + paid_funding
    depleted_trigger = (1 + collateral) / (.01 * (1 + .005 + settings.stress_fee_per_side))
    assert depleted_trigger < crossing_high < 200 / 1.005
    assert liquidation_exit(**arguments, mark_high=crossing_high) == (pytest.approx(depleted_trigger), "depleted_collateral")
    assert liquidation_exit(**arguments, mark_high=205.) == (pytest.approx(200 / 1.005), None)
    assert liquidation_exit(**arguments, mark_high=depleted_trigger - .1) is None
    assert liquidation_exit(**arguments | {"mark_open": crossing_high}, mark_high=crossing_high) == (crossing_high,
                                                                                                   "depleted_gap")
    assert liquidation_exit(**arguments | {"mark_open": 205.}, mark_high=205.) == (205., "gap")


def test_a_mark_gap_through_liquidation_loses_the_whole_stake_at_the_open_and_is_flagged():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    row = inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z")
    inputs["mark_prices"].loc[row, ["open", "high"]] = 205
    result = execute(inputs)
    trade, = result.trades
    assert (trade.exit_reason, trade.exit_time, trade.exit_price) == ("liquidation", pd.Timestamp("2024-01-01T02:00Z"), 205)
    assert sum(piece.gross_pnl + piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(-1)
    assert result.flags == ("worst_case_liquidation:gap:AAA:2024-01-01T02:00:00+00:00",)


def test_funding_inside_a_strategy_bar_is_booked_at_its_exact_settlement():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T01:30Z"),
                                      "available_at": pd.Timestamp("2024-01-01T01:31Z"), "rate": .01, "mark_price": 110}])
    result = execute(inputs)
    assert result.daily_returns(0).sum() == pytest.approx(-.011)


def test_funding_inside_a_liquidating_bar_still_loses_exactly_the_stake_and_is_flagged():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T01:00Z"), "high"] = 205
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T01:30Z"),
                                      "available_at": pd.Timestamp("2024-01-01T01:31Z"), "rate": -.01, "mark_price": 110}])
    result = execute(inputs)
    trade, = result.trades
    assert trade.exit_reason == "liquidation"
    assert sum(piece.gross_pnl + piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(-1)
    assert result.flags == ("worst_case_liquidation:funding_order:AAA:2024-01-01T01:00:00+00:00",)


@pytest.mark.parametrize("mark_high,exit_reason,flags", [
    (190, "liquidation", ("worst_case_liquidation:tier_change:AAA:2024-01-01T02:00:00+00:00",)),
    (100, "horizon", ()),
])
def test_a_tier_change_inside_a_bar_liquidates_when_either_tier_set_would(mark_high, exit_reason, flags):
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["metadata"]["maintenance_margin_tiers"] = [
        {"effective_at": "2024-01-01T00:00Z", "notional_cap": None, "rate": .005, "cumulative_amount": 0},
        {"effective_at": "2024-01-01T02:30Z", "notional_cap": None, "rate": .1, "cumulative_amount": 0},
    ]
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = mark_high
    result = execute(inputs)
    trade, = result.trades
    assert trade.exit_reason == exit_reason
    if exit_reason == "liquidation":
        assert (trade.exit_time.hour, trade.exit_price) == (2, mark_high)
    assert result.flags == flags


def test_when_both_tier_sets_of_a_bar_liquidate_it_exits_at_the_bars_high():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["metadata"]["maintenance_margin_tiers"] = [
        {"effective_at": "2024-01-01T00:00Z", "notional_cap": None, "rate": .1, "cumulative_amount": 0},
        {"effective_at": "2024-01-01T02:30Z", "notional_cap": None, "rate": .005, "cumulative_amount": 0},
    ]
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = 205
    result = execute(inputs)
    trade, = result.trades
    assert (trade.exit_reason, trade.exit_price) == ("liquidation", 205)
    assert result.flags == ("worst_case_liquidation:tier_change:AAA:2024-01-01T02:00:00+00:00",)


def test_funding_that_depletes_a_position_inside_the_bar_liquidates_it_at_the_bars_end_and_high():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"),
                              ["open", "high"]] = 190
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T02:30Z"),
                                      "available_at": pd.Timestamp("2024-01-01T02:31Z"), "rate": -.1, "mark_price": 100}])
    result = execute(inputs)
    trade, = result.trades
    assert trade.exit_reason == "liquidation" and trade.exit_price == 190
    assert pd.Timestamp("2024-01-01T02:59Z") < trade.exit_time < pd.Timestamp("2024-01-01T03:00Z")
    assert result.flags == ("worst_case_liquidation:depleted_gap+funding_order:AAA:2024-01-01T02:00:00+00:00",)


def test_a_gap_at_the_open_liquidates_before_that_opens_entries_and_the_bars_funding():
    inputs = market(symbols=("AAA", "BBB"))
    inputs["signals"] = pd.DataFrame([
        {"symbol": symbol, "decision_time": pd.Timestamp(time), "side": side, "eligible": eligible}
        for time, symbol, side, eligible in [("2024-01-01T01:00Z", "AAA", -1, True), ("2024-01-01T01:00Z", "BBB", 0, False),
                                             ("2024-01-01T02:00Z", "AAA", 0, False), ("2024-01-01T02:00Z", "BBB", 1, True)]])
    inputs["horizon"] = 10
    marks = inputs["mark_prices"]
    marks.loc[(marks.symbol == "AAA") & (marks.open_time == pd.Timestamp("2024-01-01T02:00Z")), ["open", "high"]] = 205
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T02:30Z"),
                                      "available_at": pd.Timestamp("2024-01-01T02:31Z"), "rate": .01, "mark_price": 100}])
    result = execute(inputs)
    gapped, entered = result.trades
    assert (gapped.symbol, gapped.exit_reason, gapped.exit_time, gapped.exit_price) == (
        "AAA", "liquidation", pd.Timestamp("2024-01-01T02:00Z"), 205)
    assert (entered.symbol, entered.entry_time, entered.stake) == ("BBB", pd.Timestamp("2024-01-01T02:00Z"), 1)
    assert all(piece.funding_pnl == 0 for piece in result.daily_pnl if piece.trade_id == gapped.id)
    assert result.flags == ("worst_case_liquidation:gap:AAA:2024-01-01T02:00:00+00:00",)



def test_a_depleted_long_liquidates_at_the_dearest_price_the_bar_reached_below_its_trigger():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    inputs["horizon"] = 10
    marks = inputs["mark_prices"]
    marks.loc[marks.open_time == pd.Timestamp("2024-01-01T02:00Z"), ["open", "low", "high", "close"]] = 40., 40., 50., 45.
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T02:30Z"),
                                      "available_at": pd.Timestamp("2024-01-01T02:31Z"), "rate": 1., "mark_price": 50}])
    result = execute(inputs)
    trade, = result.trades
    assert (trade.exit_reason, trade.exit_price) == ("liquidation", 50)
    assert result.flags == ("worst_case_liquidation:depleted_gap+funding_order:AAA:2024-01-01T02:00:00+00:00",)

@pytest.mark.parametrize("mark_high", [198., 200.])
def test_a_scheduled_exit_at_an_open_past_the_depleted_trigger_holds_to_a_liquidation_at_the_bars_end(mark_high):
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 1
    marks = inputs["mark_prices"]
    marks.loc[marks.open_time == pd.Timestamp("2024-01-01T02:00Z"), ["open", "high"]] = 198., mark_high
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T01:30Z"),
                                      "available_at": pd.Timestamp("2024-01-01T01:31Z"), "rate": -.01, "mark_price": 100}])
    result = execute(inputs)
    trade, = result.trades
    assert (trade.exit_reason, trade.exit_price) == ("liquidation", mark_high)
    assert pd.Timestamp("2024-01-01T02:59Z") < trade.exit_time < pd.Timestamp("2024-01-01T03:00Z")
    assert result.flags == ("worst_case_liquidation:depleted_gap:AAA:2024-01-01T02:00:00+00:00",)


@pytest.mark.parametrize("missing", ["tiers", "mark"])
def test_a_position_without_recorded_margin_or_mark_data_is_invalid(missing):
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    if missing == "tiers":
        del inputs["metadata"]["maintenance_margin_tiers"]
    else:
        inputs["mark_prices"] = inputs["mark_prices"].iloc[2:]
    with pytest.raises(ValueError, match="[Mm]a(rk|intenance)"):
        execute(inputs)


def test_a_signal_cannot_enter_before_its_decision_bar_is_available():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    inputs["klines"].loc[0, "available_at"] += pd.Timedelta(minutes=5)
    with pytest.raises(ValueError, match="available"):
        execute(inputs)


@pytest.mark.parametrize("table", ["klines", "mark_prices", "signals", "eligibility"])
def test_duplicate_observations_are_invalid_instead_of_overwriting_events(table):
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    inputs[table] = pd.concat([inputs[table], inputs[table].iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        execute(inputs)


def test_naive_input_clocks_are_rejected_instead_of_assumed_to_be_utc():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    inputs["signals"]["decision_time"] = inputs["signals"]["decision_time"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone"):
        execute(inputs)


def test_missing_traded_bars_are_invalid_instead_of_bridging_the_gap():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    for table in ("klines", "mark_prices"):
        inputs[table] = inputs[table].drop(index=2)
    with pytest.raises(ValueError, match="gap"):
        execute(inputs)


def test_an_intrabar_liquidation_cannot_free_budget_for_an_earlier_open_fill():
    inputs = market(symbols=("AAA", "BBB", "CCC"))
    inputs["horizon"] = 40
    inputs["eligibility"].loc[inputs["eligibility"].symbol == "BBB", "eligible"] = False
    inputs["eligibility"].loc[inputs["eligibility"].day == pd.Timestamp("2024-01-02T00:00Z"), "eligible"] = True
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1), ("CCC", "2024-01-01T01:00Z", 1),
                                ("BBB", "2024-01-02T00:00Z", 1))
    row = (inputs["mark_prices"].symbol == "AAA") & (inputs["mark_prices"].open_time == pd.Timestamp("2024-01-02T00:00Z"))
    inputs["mark_prices"].loc[row, "high"] = 205
    result = execute(inputs)
    assert [trade.symbol for trade in result.trades] == ["AAA", "CCC"]
    assert result.skipped_entries[0].symbol == "BBB"
    assert result.skipped_entries[0].reason == "insufficient_budget"


def test_a_binding_budget_fills_same_bar_entries_without_favouring_early_symbols():
    from collections import Counter
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    racers, days = ("AAA", "BBB", "CCC"), 12
    inputs = market(symbols=(*racers, "ZZZ"), periods=24 * days)
    rows = inputs["eligibility"]
    rows.loc[rows.day.eq(pd.Timestamp("2024-01-01T00:00Z")) & rows.symbol.isin(["BBB", "CCC"]), "eligible"] = False
    observations = []
    for clock in pd.date_range("2024-01-01T01:00Z", periods=24 * days - 1, freq="h"):
        race = clock.day > 1 and clock.hour % 2 == 0
        observations += [{"symbol": symbol, "decision_time": clock, "side": int(race), "signal_exit": not race}
                         for symbol in racers]
        observations.append({"symbol": "ZZZ", "decision_time": clock, "side": 1, "signal_exit": False})
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    result = run(data, pd.DataFrame(observations), start=inputs["start"], end=inputs["end"], settings=SETTINGS,
                 policy=ExecutionPolicy((ExitRule("signal"),)))
    anchor, *fills = result.trades
    races = 12 * (days - 1)
    assert (anchor.symbol, anchor.stake) == ("ZZZ", .5)
    assert len(fills) == 2 * races and {trade.stake for trade in fills} == {.25}
    assert len(result.skipped_entries) == races
    filled = Counter(trade.symbol for trade in fills)
    assert all(.55 < filled[symbol] / races < .8 for symbol in racers), filled


def test_same_bar_entries_within_the_budget_keep_symbol_order_and_full_stakes():
    inputs = market(symbols=("CCC", "AAA", "BBB"))
    inputs["signals"] = signals(*((symbol, "2024-01-01T01:00Z", 1) for symbol in ("CCC", "BBB", "AAA")))
    result = execute(inputs)
    assert [(trade.id, trade.symbol, trade.stake) for trade in result.trades] == [
        ("0", "AAA", pytest.approx(1 / 3)), ("1", "BBB", pytest.approx(1 / 3)), ("2", "CCC", pytest.approx(1 / 3))]
    assert result.skipped_entries == ()


def test_funding_at_delisting_is_booked_before_the_settlement_exit():
    inputs = market()
    stop = pd.Timestamp("2024-01-02T00:00Z")
    for table in ("klines", "mark_prices"):
        inputs[table] = inputs[table][inputs[table].close_time <= stop]
    inputs["metadata"]["symbols"]["AAA"] = {"delisted_at": stop.isoformat(), "settlement_price": 90,
                                               "settlement_source": "synthetic_verified_record"}
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", 1))
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": stop,
                                      "available_at": stop + pd.Timedelta(minutes=1), "rate": .01, "mark_price": 95}])
    inputs["horizon"] = 100
    result = execute(inputs)
    assert result.daily_returns(0).tolist() == pytest.approx([0, -.1095])


def legacy_configs():
    import json
    from pathlib import Path

    return json.loads((Path(__file__).parent / "fixtures" / "legacy_configs.json").read_text())


@pytest.mark.parametrize("config", legacy_configs())
def test_all_declared_legacy_configs_match_synthetic_timing_fills_and_gross_returns(config):
    from collections import defaultdict

    from tests.legacy_signals import FADE, SIGNAL_FN

    count = 192
    duration = pd.Timedelta(config["timeframe"].replace("d", "D"))
    opened = pd.date_range("2024-01-01", periods=count, freq=duration, tz="UTC")
    prices = 100 * np.exp(np.r_[0, np.cumsum(np.random.default_rng(912).normal(0, .012, count))])
    bars = pd.DataFrame({"symbol": "AAA", "open_time": opened, "close_time": opened + duration,
                         "available_at": opened + duration, "open": prices[:-1], "close": prices[1:],
                         "high": np.maximum(prices[:-1], prices[1:]) * 1.001,
                         "low": np.minimum(prices[:-1], prices[1:]) * .999})
    inputs = market()
    inputs["klines"], inputs["mark_prices"] = bars, bars.copy()
    inputs["end"] = (opened[-1] + duration).date()
    days = pd.date_range(inputs["start"], inputs["end"], inclusive="left", tz="UTC")
    inputs["eligibility"] = pd.DataFrame({"symbol": "AAA", "day": days, "eligible": True})
    params = config["params"]
    inputs["horizon"] = params["horizon"]
    raw_signal = SIGNAL_FN[config["strategy_type"]](bars.set_index("close_time"), params["lookback"]).to_numpy()
    sides = np.where(raw_signal > params["threshold"], 1, np.where(raw_signal < -params["threshold"], -1, 0))
    if config["strategy_type"] in FADE:
        sides *= -1
    inputs["signals"] = pd.DataFrame({"symbol": "AAA", "decision_time": bars.close_time, "side": sides})
    result = execute(inputs)
    expected, earliest = [], 0
    for signal_index in np.flatnonzero(sides):
        if signal_index < earliest:
            continue
        entry_index = signal_index + 1
        exit_index = entry_index + params["horizon"]
        if exit_index >= len(bars):
            break
        expected.append((opened[entry_index], opened[exit_index], int(sides[signal_index]),
                         bars.open.iloc[entry_index], bars.open.iloc[exit_index]))
        earliest = exit_index
    closed = [trade for trade in result.trades if trade.exit_time is not None]
    assert [(trade.entry_time, trade.exit_time, trade.side, trade.entry_price, trade.exit_price)
            for trade in closed] == expected
    gross = defaultdict(float)
    for piece in result.daily_pnl:
        gross[piece.trade_id] += piece.gross_pnl
    assert [gross[trade.id] for trade in closed] == pytest.approx(
        [side * (exit_price / entry_price - 1) for *_, side, entry_price, exit_price in expected], abs=1e-12)
    assert all(trade.exit_reason == "horizon" for trade in closed)
    assert sum(piece.gross_pnl for piece in result.daily_pnl) == pytest.approx(result.daily_returns(0).sum())


def test_a_liquidation_snapshot_round_trips_without_changing_its_exit_clock():
    from swarms.trading.results import RunResult

    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T01:00Z"), "high"] = 205
    result = execute(inputs)
    assert RunResult.from_json(result.to_json()) == result


def test_full_synthetic_window_reconciles_lifecycle_budget_and_serialized_accounting():
    from swarms.trading.results import RunResult
    from tests.fixture_window import load_fixture_window

    window = load_fixture_window()
    bars, metadata = window.tables["klines"], window.metadata
    volume = bars.groupby([bars.open_time.dt.floor("D"), "symbol"]).quote_volume.sum().unstack()
    prior_volume = volume.rolling(30).median().shift(1)
    eligibility = pd.DataFrame([
        {"day": day, "symbol": symbol,
         "eligible": bool(prior_volume.at[day, symbol] >= 10_000_000 and
                          pd.Timestamp(info["listed_at"]) <= day - pd.Timedelta(days=30) and
                          (not info["delisted_at"] or day < pd.Timestamp(info["delisted_at"])))}
        for day in prior_volume.index for symbol, info in metadata["symbols"].items()
    ])
    premium = window.tables["premium_index"]
    decisions = premium.loc[premium.close_time.dt.hour.mod(6).eq(0), ["symbol", "close_time", "close"]].rename(
        columns={"close_time": "decision_time", "close": "side"})
    decisions["side"] = np.sign(decisions.side).astype(int)
    forced_times = [pd.Timestamp(metadata["symbols"][metadata["cases"]["delisted"]]["delisted_at"]) - pd.Timedelta(hours=1),
                    pd.Timestamp(metadata["end"]) - pd.Timedelta(hours=1)]
    boundary_decisions = premium.loc[premium.close_time.isin(forced_times), ["symbol", "close_time"]].rename(
        columns={"close_time": "decision_time"}).assign(side=1)
    decisions = pd.concat([decisions, boundary_decisions], ignore_index=True)
    data = MarketData(bars, window.tables["mark_prices"], window.tables["funding"], eligibility, metadata)
    result = run(data, decisions, start=pd.Timestamp(metadata["scoring_start"]).date(),
                 end=pd.Timestamp(metadata["end"]).date(), horizon=8, settings=SETTINGS)
    assert len(result.daily_returns(.0005)) == 60
    assert RunResult.from_json(result.to_json()) == result
    assert metadata["cases"]["illiquid"] not in {trade.symbol for trade in result.trades}
    late = [trade for trade in result.trades if trade.symbol == metadata["cases"]["late_listing"]]
    assert late and min(trade.entry_time for trade in late) >= pd.Timestamp("2024-03-11T00:00Z")
    assert any(trade.exit_reason == "delisting" for trade in result.trades)
    assert any(trade.exit_time is None for trade in result.trades)
    events = [(trade.entry_time, 1, trade.stake) for trade in result.trades]
    events += [(trade.exit_time, 0, -trade.stake) for trade in result.trades if trade.exit_time is not None]
    assert np.cumsum([amount for _, _, amount in sorted(events)]).max() <= 1 + 1e-12


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_horizon_requires_a_positive_integer_bar_count(horizon):
    inputs = market()
    inputs["horizon"] = horizon
    with pytest.raises(ValueError, match="horizon"):
        execute(inputs)


@pytest.mark.parametrize("column,value", [("high", np.nan), ("low", -1), ("high", 99), ("close", np.inf)])
def test_malformed_ohlc_cannot_hide_liquidation_or_invent_prices(column, value):
    inputs = market()
    inputs["mark_prices"].loc[0, column] = value
    with pytest.raises(ValueError, match="OHLC"):
        execute(inputs)


def test_a_bar_cannot_claim_its_completed_prices_were_available_before_its_close():
    inputs = market()
    inputs["klines"].loc[0, "available_at"] = inputs["klines"].loc[0, "open_time"]
    with pytest.raises(ValueError, match="availability"):
        execute(inputs)


def test_hourly_marks_cover_every_hour_of_a_four_hour_strategy_bar():
    inputs = market()
    inputs["klines"] = inputs["klines"].groupby(inputs["klines"].open_time.dt.floor("4h"), as_index=False).agg(
        symbol=("symbol", "first"), open_time=("open_time", "first"), close_time=("close_time", "last"),
        available_at=("available_at", "last"), open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"))
    inputs["signals"] = signals(("AAA", "2024-01-01T04:00Z", -1))
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T06:00Z"), "high"] = 205
    result = execute(inputs)
    assert result.trades[0].exit_reason == "liquidation"
    assert result.trades[0].exit_price == pytest.approx(200 / 1.005)


def test_a_scheduled_exit_cannot_hide_a_liquidation_gap_at_its_open():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 1
    row = inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z")
    inputs["mark_prices"].loc[row, ["open", "high"]] = 210
    result = execute(inputs)
    trade, = result.trades
    assert (trade.exit_reason, trade.exit_time, trade.exit_price) == ("liquidation", pd.Timestamp("2024-01-01T02:00Z"), 210)
    assert sum(piece.gross_pnl + piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(-1)
    assert result.flags == ("worst_case_liquidation:gap:AAA:2024-01-01T02:00:00+00:00",)


def test_intrabar_funding_depletion_cannot_be_hidden_by_a_later_receipt():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T01:00Z"), "high"] = 198.5
    inputs["funding"] = pd.DataFrame([
        {"symbol": "AAA", "settlement_time": pd.Timestamp(time), "available_at": pd.Timestamp(time) + pd.Timedelta(minutes=1),
         "rate": rate, "mark_price": 100}
        for time, rate in [("2024-01-01T01:20Z", -.01), ("2024-01-01T01:40Z", .01)]
    ])
    result = execute(inputs)
    assert result.trades[0].exit_reason == "liquidation"
    assert result.flags == ("worst_case_liquidation:depleted_collateral+funding_order:AAA:2024-01-01T01:00:00+00:00",)


@pytest.mark.parametrize("table,column,value", [
    ("funding", "rate", np.nan), ("funding", "mark_price", -1),
    ("funding", "available_at", pd.Timestamp("2024-01-01T01:00Z")),
])
def test_funding_requires_finite_settlement_values_and_a_causal_publication_clock(table, column, value):
    inputs = market()
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": pd.Timestamp("2024-01-01T02:00Z"),
                                      "available_at": pd.Timestamp("2024-01-01T02:01Z"), "rate": .01, "mark_price": 100}])
    inputs[table].loc[0, column] = value
    with pytest.raises(ValueError, match="[Ff]unding"):
        execute(inputs)


def test_non_utc_input_clocks_are_rejected_before_utc_day_accounting():
    inputs = market()
    for table in ("klines", "mark_prices"):
        for clock in ("open_time", "close_time", "available_at"):
            inputs[table][clock] = inputs[table][clock].dt.tz_convert("Europe/Prague")
    with pytest.raises(ValueError, match="UTC"):
        execute(inputs)


def test_ineligible_signals_are_recorded_without_opening_a_position():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    inputs["eligibility"]["eligible"] = False
    result = execute(inputs)
    assert result.trades == ()
    assert [(entry.symbol, entry.time, entry.reason) for entry in result.skipped_entries] == [
        ("AAA", pd.Timestamp("2024-01-01T01:00Z"), "ineligible")]


@pytest.mark.parametrize("side", [True, 2, np.nan, "long"])
def test_invalid_signal_sides_are_rejected_even_when_the_coin_is_ineligible(side):
    inputs = market()
    inputs["signals"] = pd.DataFrame([{"symbol": "AAA", "decision_time": pd.Timestamp("2024-01-01T01:00Z"), "side": side}])
    inputs["eligibility"]["eligible"] = False
    with pytest.raises(ValueError, match="side"):
        execute(inputs)


def test_eligibility_must_be_explicit_boolean_observations_for_each_traded_day():
    inputs = market()
    inputs["eligibility"]["eligible"] = 1
    with pytest.raises(ValueError, match="Eligibility"):
        execute(inputs)


def test_a_missing_eligibility_day_cannot_silently_become_a_zero_coin_universe():
    inputs = market()
    inputs["eligibility"] = inputs["eligibility"].iloc[:1]
    with pytest.raises(ValueError, match="Eligibility"):
        execute(inputs)


def test_shared_market_validation_rejects_an_incomplete_final_mark_interval():
    from swarms.trading.execution import validate_market

    inputs = market()
    inputs["klines"] = inputs["klines"].groupby(inputs["klines"].open_time.dt.floor("4h"), as_index=False).agg(
        symbol=("symbol", "first"), open_time=("open_time", "first"), close_time=("close_time", "last"),
        available_at=("available_at", "last"), open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"))
    inputs["mark_prices"] = inputs["mark_prices"].iloc[:-1]
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    with pytest.raises(ValueError, match="Mark prices"):
        validate_market(data)


def test_a_truncated_market_cannot_pad_the_unobserved_reporting_tail_with_zero_returns():
    inputs = market()
    for table in ("klines", "mark_prices"):
        inputs[table] = inputs[table].iloc[:24]
    with pytest.raises(ValueError, match="reporting"):
        execute(inputs)


def test_a_truncated_market_cannot_pad_the_unobserved_reporting_start_with_zero_returns():
    inputs = market()
    for table in ("klines", "mark_prices"):
        inputs[table] = inputs[table].iloc[24:]
    with pytest.raises(ValueError, match="reporting"):
        execute(inputs)


def test_a_bar_cannot_cross_utc_midnight_without_an_intermediate_daily_mark():
    from swarms.trading.execution import validate_market

    inputs = market()
    for table in ("klines", "mark_prices"):
        for clock in ("open_time", "close_time", "available_at"):
            inputs[table][clock] += pd.Timedelta(minutes=30)
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    with pytest.raises(ValueError, match="UTC day"):
        validate_market(data)


def test_a_delisting_inside_an_unresolved_price_bar_is_invalid():
    inputs = market()
    inputs["metadata"]["symbols"]["AAA"] = {"delisted_at": "2024-01-01T01:30Z", "settlement_price": 95,
                                               "settlement_source": "synthetic_verified_record"}
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    with pytest.raises(ValueError, match="delisting.*bar"):
        execute(inputs)


def test_an_entire_missing_eligible_symbol_cannot_silently_dilute_stakes():
    inputs = market(symbols=("AAA", "BBB"))
    for table in ("klines", "mark_prices"):
        inputs[table] = inputs[table][inputs[table].symbol != "BBB"]
    with pytest.raises(ValueError, match="eligible symbol"):
        execute(inputs)


def test_mixed_strategy_timeframes_cannot_release_future_liquidation_budget():
    inputs = market(symbols=("AAA", "BBB", "CCC"))
    inputs["horizon"] = 100
    inputs["eligibility"].loc[inputs["eligibility"].symbol.eq("BBB"), "eligible"] = False
    inputs["eligibility"].loc[inputs["eligibility"].day.eq(pd.Timestamp("2024-01-02T00:00Z")), "eligible"] = True
    bars = inputs["klines"]
    coarse = bars[bars.symbol.isin(["AAA", "CCC"])].groupby(
        ["symbol", bars.open_time.dt.floor("4h")], as_index=False).agg(
            open_time=("open_time", "first"), close_time=("close_time", "last"),
            available_at=("available_at", "last"), open=("open", "first"), high=("high", "max"),
            low=("low", "min"), close=("close", "last"))
    inputs["klines"] = pd.concat([coarse, bars[bars.symbol.eq("BBB")]], ignore_index=True)
    inputs["signals"] = signals(("AAA", "2024-01-01T04:00Z", -1), ("CCC", "2024-01-01T04:00Z", 1),
                                ("BBB", "2024-01-02T01:00Z", 1))
    liquidates = inputs["mark_prices"].symbol.eq("AAA") & inputs["mark_prices"].open_time.eq(
        pd.Timestamp("2024-01-02T02:00Z"))
    inputs["mark_prices"].loc[liquidates, "high"] = 205
    with pytest.raises(ValueError, match="timeframe"):
        execute(inputs)


def test_strategy_bars_must_align_to_the_utc_timeframe_grid():
    from swarms.trading.execution import validate_market

    inputs = market()
    inputs["klines"] = inputs["klines"].iloc[1:9].groupby(
        np.repeat([0, 1], 4), as_index=False).agg(
            symbol=("symbol", "first"), open_time=("open_time", "first"), close_time=("close_time", "last"),
            available_at=("available_at", "last"), open=("open", "first"), high=("high", "max"),
            low=("low", "min"), close=("close", "last"))
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    with pytest.raises(ValueError, match="timeframe grid"):
        validate_market(data)


@pytest.mark.parametrize("rate", [-.5, 1., float("inf"), float("nan"), True])
def test_invalid_maintenance_rates_cannot_make_a_liquidated_short_survive(rate):
    inputs = market()
    inputs["metadata"]["maintenance_margin_tiers"][0]["rate"] = rate
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time.eq(pd.Timestamp("2024-01-01T02:00Z")), "high"] = 205
    with pytest.raises(ValueError, match="Maintenance.*rate"):
        execute(inputs)


@pytest.mark.parametrize("field,value", [
    ("notional_cap", 0), ("notional_cap", -1), ("notional_cap", np.nan), ("notional_cap", True),
    ("cumulative_amount", -1), ("cumulative_amount", np.nan), ("cumulative_amount", np.inf),
    ("cumulative_amount", True),
])
def test_invalid_normalized_maintenance_amounts_are_rejected_before_replay(field, value):
    inputs = market()
    inputs["metadata"]["maintenance_margin_tiers"][0][field] = value
    with pytest.raises(ValueError, match="Maintenance.*amount|Maintenance.*cap"):
        execute(inputs)


@pytest.mark.parametrize("tiers", [
    [{"notional_cap": None, "rate": .005, "cumulative_amount": .1}],
    [{"notional_cap": 2., "rate": .005, "cumulative_amount": 0},
     {"notional_cap": 1., "rate": .1, "cumulative_amount": .19}],
    [{"notional_cap": 1., "rate": .005, "cumulative_amount": 0},
     {"notional_cap": 1., "rate": .1, "cumulative_amount": .095}],
    [{"notional_cap": None, "rate": .005, "cumulative_amount": 0},
     {"notional_cap": None, "rate": .1, "cumulative_amount": .095}],
    [{"notional_cap": 1., "rate": .1, "cumulative_amount": 0},
     {"notional_cap": None, "rate": .005, "cumulative_amount": 0}],
    [{"notional_cap": 1., "rate": .005, "cumulative_amount": 0},
     {"notional_cap": None, "rate": .1, "cumulative_amount": 1}],
])
def test_incoherent_maintenance_schedules_cannot_change_the_liquidation_boundary(tiers):
    inputs = market()
    inputs["metadata"]["maintenance_margin_tiers"] = tiers
    with pytest.raises(ValueError, match="Maintenance.*schedule"):
        execute(inputs)


@pytest.mark.parametrize("effective_at", [None, "NaT", "2024-01-01", "2024-01-01T01:00+01:00"])
def test_maintenance_schedule_clocks_require_explicit_utc_instants(effective_at):
    inputs = market()
    inputs["metadata"]["maintenance_margin_tiers"][0]["effective_at"] = effective_at
    with pytest.raises(ValueError, match="Maintenance.*UTC"):
        execute(inputs)


def test_intraday_eligibility_cannot_overwrite_the_daily_coin_count():
    inputs = market(symbols=("AAA", "BBB"))
    extra = pd.DataFrame([{"symbol": "BBB", "day": pd.Timestamp("2024-01-01T12:00Z"), "eligible": True}])
    inputs["eligibility"] = pd.concat([inputs["eligibility"], extra], ignore_index=True)
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    with pytest.raises(ValueError, match="Eligibility.*midnight"):
        execute(inputs)


def test_an_exit_on_a_report_bound_belongs_to_the_report_that_starts_there():
    inputs = market(np.r_[100, np.full(21, 100), 101, 103, 107, np.full(24, 107)])
    inputs["signals"] = signals(("AAA", "2024-01-01T22:00Z", 1))
    inputs.update(start=pd.Timestamp("2024-01-01").date(), end=pd.Timestamp("2024-01-02").date())
    first = execute(inputs)
    assert first.trades[0].exit_time is None
    assert [leg.kind for leg in first.cost_legs] == ["entry"]
    assert [(mark.time, mark.price) for mark in first.boundary_marks] == [(pd.Timestamp("2024-01-02T00:00Z"), 107)]
    inputs.update(start=pd.Timestamp("2024-01-02").date(), end=pd.Timestamp("2024-01-03").date())
    second = execute(inputs)
    trade, = second.trades
    assert (trade.entry_price, trade.exit_time, trade.exit_price) == (101, pd.Timestamp("2024-01-02T00:00Z"), 107)
    assert [leg.kind for leg in second.cost_legs] == ["exit"]


def test_a_short_liquidation_at_exactly_the_trigger_fills_there():
    from swarms.trading.execution import _liquidation_price

    tiers = [{"notional_cap": None, "rate": .005, "cumulative_amount": 0}]
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["horizon"] = 10
    trigger = _liquidation_price({"side": -1, "entry_price": 100., "stake": 1.}, tiers, 1.)
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = trigger
    trade, = execute(inputs).trades
    assert (trade.exit_reason, trade.exit_price) == ("liquidation", trigger)


def test_maintenance_rates_cannot_fall_as_notional_grows():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", -1))
    inputs["metadata"]["maintenance_margin_tiers"] = [
        {"notional_cap": .5, "rate": .01, "cumulative_amount": 0.},
        {"notional_cap": 1., "rate": .02, "cumulative_amount": .005},
        {"notional_cap": None, "rate": .015, "cumulative_amount": 0.},
    ]
    with pytest.raises(ValueError, match="nondecreasing rates"):
        execute(inputs)


def test_funding_clocks_must_be_utc_because_settlements_are_booked_by_utc_day():
    inputs = market()
    inputs["signals"] = signals(("AAA", "2024-01-01T01:00Z", 1))
    settled = pd.Timestamp("2024-01-01T23:30Z").tz_convert("Europe/Prague")
    inputs["funding"] = pd.DataFrame([{"symbol": "AAA", "settlement_time": settled, "available_at": settled + pd.Timedelta(minutes=1),
                                      "rate": .01, "mark_price": 100.}])
    inputs["horizon"] = 30
    with pytest.raises(ValueError, match="UTC"):
        execute(inputs)


def test_collateral_checks_on_coarse_bars_read_the_lowest_hourly_mark():
    hourly = market(periods=24)
    bars = hourly["klines"]
    coarse = bars[bars.open_time.dt.hour % 4 == 0].copy()
    coarse["close_time"] = coarse.open_time + pd.Timedelta(hours=4)
    coarse["available_at"] = coarse.close_time
    marks = hourly["mark_prices"]
    marks.loc[marks.open_time == pd.Timestamp("2024-01-01T10:00Z"), "low"] = 45.
    settled = pd.Timestamp("2024-01-01T08:00Z")
    data = MarketData(coarse, marks, pd.DataFrame([{"symbol": "AAA", "settlement_time": settled, "available_at": settled,
                                                    "rate": .5, "mark_price": 100.}]),
                      hourly["eligibility"], hourly["metadata"])
    result = run(data, signals(("AAA", "2024-01-01T04:00Z", 1)), start=hourly["start"], end=hourly["end"], horizon=5,
                 settings=SETTINGS)
    assert result.trades[0].exit_reason == "liquidation"
    assert result.flags == ("worst_case_liquidation:depleted_collateral:AAA:2024-01-01T08:00:00+00:00",)
