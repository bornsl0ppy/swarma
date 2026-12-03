from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import MarketData
from swarms.trading.references import reference_returns


@pytest.mark.parametrize("funding_at_stop", [False, True])
def test_intrabar_delisting_values_the_lifecycle_tail_without_closing_other_holdings(funding_at_stop):
    from dataclasses import replace
    from tests.test_execution import market as execution_market
    from tests.test_lifecycle_execution import lifecycle_market

    stopped = lifecycle_market()
    live = execution_market(symbols=tuple(f"C{coin:02d}" for coin in range(8)), start="2022-05-12", periods=24)
    data = replace(stopped,
        klines=pd.concat([stopped.klines, live["klines"]], ignore_index=True),
        mark_prices=pd.concat([stopped.mark_prices, live["mark_prices"]], ignore_index=True),
        eligibility=pd.concat([stopped.eligibility, live["eligibility"]], ignore_index=True),
        metadata=stopped.metadata | {"symbols": stopped.metadata["symbols"] | live["metadata"]["symbols"]})
    if funding_at_stop:
        stop = pd.Timestamp("2022-05-12T15:30Z")
        data = replace(data, funding=pd.DataFrame({"symbol": ["LUNAUSDT", "C00"], "settlement_time": [stop, stop],
                       "available_at": [stop, stop], "rate": [.01, .01], "mark_price": [110., 100.]}))
    result = reference_returns(data, start=date(2022, 5, 12), end=date(2022, 5, 13), settings=SETTINGS)
    funding = .021 / 9 if funding_at_stop else 0.
    assert result.B.iloc[0] == pytest.approx(-.1 / 9 - .0005 - .9 / 9 * .0005 - funding)


def market_fixture(coins=9, days=35):
    clocks = pd.date_range("2023-12-31", periods=days, freq="D", tz="UTC")
    rows = [{"symbol": f"C{coin:02d}", "open_time": clock, "close_time": clock + pd.Timedelta(days=1),
             "available_at": clock + pd.Timedelta(days=1), "open": 100., "high": 101.,
             "low": 99., "close": 100.} for clock in clocks for coin in range(coins)]
    bars = pd.DataFrame(rows)
    eligible = pd.DataFrame({"day": bars.open_time, "symbol": bars.symbol, "eligible": True})
    funding = pd.DataFrame(columns=["symbol", "settlement_time", "available_at", "rate", "mark_price"])
    metadata = {"symbols": {f"C{coin:02d}": {} for coin in range(coins)},
                "maintenance_margin_tiers": [{"notional_cap": None, "rate": .005, "cumulative_amount": 0}]}
    return MarketData(bars, bars.copy(), funding, eligible, metadata)


def test_benchmark_books_price_change_and_only_actual_initial_turnover():
    market = market_fixture()
    last_day = market.klines.open_time.eq(pd.Timestamp("2024-02-01T00:00Z"))
    market.klines.loc[last_day, ["close", "high"]] = [110, 111]
    market.mark_prices.loc[last_day, ["close", "high"]] = [110, 111]
    returns = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)
    assert returns.loc["2024-02-01", "B"] == pytest.approx(.1 - .0005)


def test_momentum_uses_lagged_thirds_and_both_legs_get_half_the_budget():
    market = market_fixture()
    for coin in range(9):
        symbol = f"C{coin:02d}"
        mask = market.klines.symbol.eq(symbol) & market.klines.close_time.eq(pd.Timestamp("2024-01-31T00:00Z"))
        market.klines.loc[mask, "close"] = 100 + coin
        market.klines.loc[mask, "high"] = 110
    scored = market.klines.open_time.eq(pd.Timestamp("2024-02-01T00:00Z"))
    market.klines.loc[scored & market.klines.symbol.isin(["C06", "C07", "C08"]), "close"] = 110
    market.klines.loc[scored & market.klines.symbol.isin(["C00", "C01", "C02"]), "close"] = 90
    market.klines.loc[scored, ["high", "low"]] = [111, 89]
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"base_fee_per_side": 0}))
    assert result.M_LS.iloc[0] == pytest.approx(.1)
    assert result.M_LO.iloc[0] == pytest.approx(.1)
    assert result.B.iloc[0] == pytest.approx(0)


def test_daily_rebalance_charges_only_the_change_in_quantity():
    market = market_fixture()
    first = market.klines.open_time.eq(pd.Timestamp("2024-02-01T00:00Z"))
    second = market.klines.open_time.eq(pd.Timestamp("2024-02-02T00:00Z"))
    market.klines.loc[first, "close"] = 110
    market.klines.loc[second, ["open", "close"]] = 110
    market.klines.loc[first | second, "high"] = 111
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)
    assert result.B.iloc[1] == pytest.approx(-.1 * .0005)


def test_funding_uses_held_quantity_and_settlement_mark_price():
    market = market_fixture()
    funding = pd.DataFrame({"symbol": ["C00"], "settlement_time": [pd.Timestamp("2024-02-01T08:00Z")],
                            "available_at": [pd.Timestamp("2024-02-01T08:00Z")],
                            "rate": [.01], "mark_price": [120.]})
    market = MarketData(market.klines, market.mark_prices, funding, market.eligibility, market.metadata)
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"base_fee_per_side": 0}))
    assert result.B.iloc[0] == pytest.approx(-(.01 * 120 / 100) / 9)


def test_runs_and_references_charge_only_the_recorded_settlements_across_a_funding_gap():
    from swarms.trading.execution import run

    market = market_fixture()
    settled = pd.to_datetime(["2024-02-01T08:00Z", "2024-02-01T20:00Z"])
    funding = pd.DataFrame({"symbol": "C00", "settlement_time": settled, "available_at": settled + pd.Timedelta(minutes=5),
                            "rate": .01, "interval_hours": 4., "mark_price": 100.})
    market = MarketData(market.klines, market.mark_prices, funding, market.eligibility, market.metadata)
    free = ProtocolSettings.model_validate(SETTINGS.model_dump() | {"base_fee_per_side": 0})
    assert reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=free).B.iloc[0] == pytest.approx(-.02 / 9)
    entry = pd.DataFrame({"symbol": ["C00"], "decision_time": [pd.Timestamp("2024-02-01T00:00Z")], "side": [1]})
    result = run(market, entry, start=date(2024, 2, 1), end=date(2024, 2, 2), horizon=1, settings=SETTINGS)
    assert sum(piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(-.02 / 9)


def test_holdings_pay_a_settlement_at_the_bar_open_before_rebalancing():
    market = market_fixture()
    settled = pd.Timestamp("2024-02-02T00:00Z")
    funding = pd.DataFrame({"symbol": ["C00"], "settlement_time": [settled], "available_at": [settled],
                            "rate": [.01], "mark_price": [120.]})
    market = MarketData(market.klines, market.mark_prices, funding, market.eligibility, market.metadata)
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"base_fee_per_side": 0}))
    assert result.loc["2024-02-01"].tolist() == pytest.approx([0, 0, 0])
    assert result.loc["2024-02-02"].to_dict() == pytest.approx({"B": -.012 / 9, "M_LS": -.012 / 6, "M_LO": -.012 / 3})


def test_reference_portfolios_stay_flat_below_nine_eligible_coins():
    market = market_fixture(coins=8)
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)
    assert result.eq(0).all().all()


def test_delisted_reference_holding_uses_settlement_and_stops_receiving_funding():
    market = market_fixture()
    delisted = pd.Timestamp("2024-02-02T00:00Z")
    market.metadata["symbols"]["C00"] = {"delisted_at": delisted.isoformat(),
                                          "settlement_source": "fixture", "settlement_price": 80.}
    live = ~((market.klines.symbol == "C00") & (market.klines.open_time >= delisted))
    market.eligibility.loc[(market.eligibility.symbol == "C00") &
                           (market.eligibility.day >= delisted), "eligible"] = False
    market = MarketData(market.klines[live], market.mark_prices[live], market.funding,
                        market.eligibility, market.metadata)
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)
    assert result.B.iloc[1] == pytest.approx(-.2 / 9 - (.8 / 9 + 8 / 9) * .0005)


def test_a_liquidated_reference_short_cannot_recover_with_the_close():
    market = market_fixture()
    mask = market.mark_prices.open_time.eq(pd.Timestamp("2024-02-01T00:00Z")) & market.mark_prices.symbol.eq("C08")
    market.mark_prices.loc[mask, "high"] = 205.
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)
    liquidation_price = 200 / 1.005
    assert result.M_LS.iloc[0] == pytest.approx(-1 / 6 - .0005 * (1 + liquidation_price / 100 / 6))


def test_a_reference_short_liquidates_on_the_collateral_its_fees_leave():
    market = market_fixture()
    mask = market.mark_prices.open_time.eq(pd.Timestamp("2024-02-01T00:00Z")) & market.mark_prices.symbol.eq("C08")
    market.mark_prices.loc[mask, "high"] = 198.9
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)
    liquidation_price = 100 * (2 - SETTINGS.stress_fee_per_side) / (1 + .005 + SETTINGS.stress_fee_per_side)
    assert liquidation_price < 198.9 < 200 / 1.005
    assert result.attrs["flags"] == ("reference_liquidation:M_LS:C08:2024-02-01T00:00:00+00:00",)
    assert result.M_LS.iloc[0] == pytest.approx(-1 / 6 - .0005 * (1 + liquidation_price / 100 / 6))


@pytest.mark.parametrize("funding_rate,mark_high,liquidation_price", [
    (0., 205., 200 / 1.005), (.01, 205., 200 / 1.005), (-.01, 205., 200 / 1.005),
    (-.01, 198.5, 100 * (2 - .001 - .01) / (1 + .005 + .001)),
], ids=["full", "received", "paid", "depleted"])
def test_a_liquidated_reference_short_loses_exactly_its_stake_since_the_rebalance_before_fees(funding_rate, mark_high,
                                                                                              liquidation_price):
    market = hourly_reference_market()
    settled = pd.Timestamp("2024-02-02T08:00Z")
    funding = pd.DataFrame({"symbol": ["C08"], "settlement_time": [settled], "available_at": [settled],
                            "rate": [funding_rate], "mark_price": [100.]})
    spike = market.mark_prices.symbol.eq("C08") & market.mark_prices.open_time.eq(pd.Timestamp("2024-02-02T12:00Z"))
    market.mark_prices.loc[spike, "high"] = mark_high
    market = MarketData(market.klines, market.mark_prices, funding, market.eligibility, market.metadata)
    span = dict(start=date(2024, 2, 2), end=date(2024, 2, 3))
    free = ProtocolSettings.model_validate(SETTINGS.model_dump() | {"base_fee_per_side": 0})
    result = reference_returns(market, **span, settings=free)
    assert result.attrs["flags"] == ("reference_liquidation:M_LS:C08:2024-02-02T12:00:00+00:00",)
    assert result.M_LS.iloc[0] == pytest.approx(-1 / 6)
    assert result.B.iloc[0] == pytest.approx(-funding_rate / 9)
    charged = reference_returns(market, **span, settings=SETTINGS)
    assert charged.M_LS.iloc[0] == pytest.approx(-1 / 6 - .0005 * (1 + liquidation_price / 600))


def test_a_stricter_maintenance_table_never_books_a_higher_reference_return_on_one_price_path():
    tables = ([{"notional_cap": None, "rate": .005, "cumulative_amount": 0.}],
              [{"notional_cap": None, "rate": .2, "cumulative_amount": 0.}],
              [{"notional_cap": .2, "rate": .2, "cumulative_amount": 0.}, {"notional_cap": None, "rate": .5, "cumulative_amount": .06}],
              [{"notional_cap": None, "rate": .5, "cumulative_amount": 0.}],
              [{"notional_cap": None, "rate": .6, "cumulative_amount": 0.}])
    free = ProtocolSettings.model_validate(SETTINGS.model_dump() | {"base_fee_per_side": 0})
    returns, liquidated = [], []
    for tiers in tables:
        market = market_fixture()
        moved = market.klines.symbol.eq("C08") & market.klines.open_time.eq(pd.Timestamp("2024-02-01T00:00Z"))
        for frame in (market.klines, market.mark_prices):
            frame.loc[moved, ["high", "close"]] = [160., 145.]
        market.metadata["maintenance_margin_tiers"] = tiers
        result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=free)
        returns.append(result.M_LS.iloc[0])
        liquidated.append(bool(result.attrs["flags"]))
    assert liquidated == [False, False, True, True, True]
    assert returns == sorted(returns, reverse=True)
    assert returns == pytest.approx([-.45 / 6, -.45 / 6, -1 / 6, -1 / 6, -1 / 6])


def test_missing_rank_history_excludes_only_that_coin_from_momentum():
    market = market_fixture(coins=10)
    unavailable = market.klines.symbol.eq("C09") & market.klines.close_time.eq(pd.Timestamp("2024-01-01T00:00Z"))
    market = MarketData(market.klines[~unavailable], market.mark_prices[~unavailable], market.funding,
                        market.eligibility, market.metadata)
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)
    assert result.M_LO.iloc[0] == pytest.approx(-.0005)


def test_reference_portfolios_run_on_the_serialized_window_without_truth_inputs():
    from tests.fixture_window import load_fixture_window

    window = load_fixture_window()
    bars = window.tables["klines"]
    daily_quote = bars.groupby([bars.open_time.dt.floor("D"), "symbol"]).quote_volume.sum().unstack()
    trailing = daily_quote.rolling(30).median().shift(1)
    eligibility = []
    for day, quotes in trailing.iterrows():
        for symbol, details in window.metadata["symbols"].items():
            eligible = pd.Timestamp(details["listed_at"]) <= day - pd.Timedelta(days=30)
            eligible &= details["delisted_at"] is None or day < pd.Timestamp(details["delisted_at"])
            eligibility.append({"day": day, "symbol": symbol,
                                "eligible": bool(eligible and quotes[symbol] >= 10_000_000)})
    market = MarketData(bars, window.tables["mark_prices"], window.tables["funding"],
                        pd.DataFrame(eligibility), window.metadata)
    result = reference_returns(market, start=date(2024, 1, 31), end=date(2024, 3, 31), settings=SETTINGS)
    assert result.shape == (60, 3)
    assert np.isfinite(result.to_numpy()).all()
    assert result.std().gt(0).all()
    assert result.index[0] == pd.Timestamp("2024-01-31T00:00Z")


def test_daily_rebalance_cannot_reset_a_short_after_a_liquidation_gap():
    market = market_fixture()
    for frame in (market.klines, market.mark_prices):
        mask = frame.symbol.eq("C08") & frame.open_time.eq(pd.Timestamp("2024-02-02T00:00Z"))
        frame.loc[mask, ["open", "close", "high", "low"]] = [210, 210, 211, 209]
    with pytest.raises(ValueError, match="gap"):
        reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)


@pytest.mark.parametrize("missing_day", ["2024-02-01", "2024-02-02", "2024-02-03"])
def test_missing_whole_market_day_cannot_be_reported_as_flat(missing_day):
    market = market_fixture()
    keep = market.klines.open_time.ne(pd.Timestamp(missing_day, tz="UTC"))
    market = MarketData(market.klines[keep], market.mark_prices[keep], market.funding,
                        market.eligibility, market.metadata)
    with pytest.raises(ValueError, match="gap|coverage"):
        reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 4), settings=SETTINGS)


def test_momentum_cannot_rank_on_a_close_published_after_rebalance():
    market = market_fixture()
    delayed = market.klines.symbol.eq("C00") & market.klines.close_time.eq(pd.Timestamp("2024-01-31T00:00Z"))
    market.klines.loc[delayed, "available_at"] = pd.Timestamp("2024-02-01T01:00Z")
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)
    assert result.M_LO.iloc[0] == 0
    assert result.M_LS.iloc[0] == 0
    assert result.B.iloc[0] < 0


def test_later_funding_credit_cannot_hide_earlier_collateral_depletion():
    market = market_fixture()
    affected = market.mark_prices.symbol.eq("C08") & market.mark_prices.open_time.eq(pd.Timestamp("2024-02-01T00:00Z"))
    market.mark_prices.loc[affected, "high"] = 195.
    settlements = pd.to_datetime(["2024-02-01T08:00Z", "2024-02-01T16:00Z"])
    funding = pd.DataFrame({"symbol": ["C08", "C08"], "settlement_time": settlements,
                            "available_at": settlements, "rate": [-.1, .1], "mark_price": [100., 100.]})
    market = MarketData(market.klines, market.mark_prices, funding, market.eligibility, market.metadata)
    with pytest.raises(ValueError, match="collateral|sensitive|funding"):
        reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)


def test_intrabar_maintenance_change_cannot_be_ignored():
    market = market_fixture()
    market.metadata["maintenance_margin_tiers"].append({"effective_at": "2024-02-01T12:00Z",
        "notional_cap": None, "rate": .01, "cumulative_amount": 0})
    with pytest.raises(ValueError, match="intrabar maintenance"):
        reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)


def test_missing_eligible_coin_cannot_shrink_the_initial_reference_universe():
    market = market_fixture()
    missing = market.klines.symbol.eq("C08") & market.klines.open_time.ge(pd.Timestamp("2024-02-01T00:00Z"))
    market = MarketData(market.klines[~missing], market.mark_prices[~missing], market.funding,
                        market.eligibility, market.metadata)
    with pytest.raises(ValueError, match="eligible|coverage"):
        reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)


def hourly_reference_market(coins=9, days=33):
    from tests.test_execution import market as execution_market

    raw = execution_market(symbols=tuple(f"C{coin:02d}" for coin in range(coins)), start="2024-01-01", periods=24 * days)
    return MarketData(raw["klines"], raw["mark_prices"], raw["funding"], raw["eligibility"], raw["metadata"])


@pytest.mark.parametrize("verified", [False, True])
def test_an_unverified_reference_delisting_uses_the_mark_closing_at_the_stop_and_is_flagged(verified):
    market = market_fixture()
    delisted = pd.Timestamp("2024-02-02T00:00Z")
    market.metadata["symbols"]["C00"] = {"delisted_at": delisted.isoformat(), "settlement_price": 80.}
    if verified:
        market.metadata["symbols"]["C00"]["settlement_source"] = "fixture"
    live = ~((market.klines.symbol == "C00") & (market.klines.open_time >= delisted))
    final = market.mark_prices.symbol.eq("C00") & market.mark_prices.close_time.eq(delisted)
    market.mark_prices.loc[final, ["close", "low"]] = 90.
    market.eligibility.loc[market.eligibility.symbol.eq("C00") & market.eligibility.day.ge(delisted), "eligible"] = False
    market = MarketData(market.klines[live], market.mark_prices[live], market.funding, market.eligibility, market.metadata)
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)
    price = 80. if verified else 90.
    assert result.B.iloc[1] == pytest.approx((price - 100) / 100 / 9 - (price / 100 / 9 + 8 / 9) * .0005)
    assert result.attrs["flags"] == (() if verified else ("delisting_fallback:C00",))


def test_a_held_reference_coin_without_prices_invalidates_the_series():
    market = hourly_reference_market()
    gone = market.klines.symbol.eq("C00") & market.klines.open_time.ge(pd.Timestamp("2024-02-02T12:00Z"))
    market = MarketData(market.klines[~gone], market.mark_prices[~gone], market.funding, market.eligibility, market.metadata)
    with pytest.raises(ValueError, match="open reference holding"):
        reference_returns(market, start=date(2024, 2, 2), end=date(2024, 2, 3), settings=SETTINGS)


def test_a_daily_rebalance_books_the_move_from_the_previous_close_to_the_open():
    market = market_fixture()
    gapped = market.klines.open_time.eq(pd.Timestamp("2024-02-02T00:00Z"))
    market.klines.loc[gapped, ["open", "close", "high"]] = [110., 110., 111.]
    market.mark_prices.loc[gapped, ["open", "close", "high"]] = [110., 110., 111.]
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 3), settings=SETTINGS)
    assert result.B.iloc[1] == pytest.approx(.1 - .1 * .0005)


def test_reference_funding_and_liquidation_in_one_bar_is_ambiguous_and_liquidations_are_flagged():
    market = market_fixture()
    mask = market.mark_prices.open_time.eq(pd.Timestamp("2024-02-01T00:00Z")) & market.mark_prices.symbol.eq("C08")
    market.mark_prices.loc[mask, "high"] = 205.
    result = reference_returns(market, start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)
    assert result.attrs["flags"] == ("reference_liquidation:M_LS:C08:2024-02-01T00:00:00+00:00",)
    funding = pd.DataFrame({"symbol": ["C08"], "settlement_time": [pd.Timestamp("2024-02-01T08:00Z")],
                            "available_at": [pd.Timestamp("2024-02-01T08:00Z")], "rate": [.0001], "mark_price": [100.]})
    with pytest.raises(ValueError, match="Ambiguous intrabar reference funding"):
        reference_returns(MarketData(market.klines, market.mark_prices, funding, market.eligibility, market.metadata),
                          start=date(2024, 2, 1), end=date(2024, 2, 2), settings=SETTINGS)


@pytest.mark.parametrize("hole", ["late_start", "market_wide_gap"])
def test_reference_prices_must_cover_every_hour_from_the_start(hole):
    market = hourly_reference_market(coins=2, days=3)
    bars = market.klines
    if hole == "late_start":
        kept = bars.open_time.ge(pd.Timestamp("2024-01-01T01:00Z"))
    else:
        kept = ~((bars.symbol == "C00") & bars.open_time.ge(pd.Timestamp("2024-01-02T10:00Z"))
                 | (bars.symbol == "C01") & bars.open_time.lt(pd.Timestamp("2024-01-02T11:00Z")))
    eligibility = market.eligibility.assign(eligible=False)
    market = MarketData(bars[kept], market.mark_prices[kept], market.funding, eligibility, market.metadata)
    with pytest.raises(ValueError, match="Incomplete reference price coverage"):
        reference_returns(market, start=date(2024, 1, 1), end=date(2024, 1, 4), settings=SETTINGS)
