from swarms.trading.protocol_settings import ProtocolSettings

from collections import defaultdict

import numpy as np
import pandas as pd

from swarms.trading.execution import (
    DAY, MarketData, isolated_margin, liquidation_exit, nanoseconds, timestamp, utc_date, validate_market,
)


def reference_returns(market: MarketData, *, start, end, settings: ProtocolSettings) -> pd.DataFrame:
    fee_per_side = settings.base_fee_per_side
    index = validate_market(market)
    start_time, end_time = pd.to_datetime(start, utc=True).as_unit("ns"), pd.to_datetime(end, utc=True).as_unit("ns")
    returns = pd.DataFrame(0., index=pd.date_range(start_time, end_time, inclusive="left", freq="D"),
                           columns=["B", "M_LS", "M_LO"])
    eligibility = market.eligibility
    eligible_by_day = defaultdict(set)
    listed = eligibility.eligible.to_numpy(dtype=bool)
    for day, symbol in zip((nanoseconds(eligibility.day)[listed] // DAY).tolist(), eligibility.symbol[listed]):
        eligible_by_day[utc_date(day)].add(symbol)
    positions = {name: {} for name in returns.columns}
    totals = defaultdict(float)
    start_ns, end_ns = start_time.value, end_time.value
    steps = [(opened, first, last) for opened, first, last in index.steps if start_ns <= opened < end_ns]
    starts = np.array([first for _, first, last in steps if last > first], dtype=np.int64)
    if not len(starts) or index.opened[starts[0]] != start_ns:
        raise ValueError("Incomplete reference price coverage")
    final_closes = np.maximum.reduceat(index.closed[starts[0]:steps[-1][2]], starts - starts[0])
    if final_closes[-1] != end_ns or (final_closes[:-1] != index.opened[starts[1:]]).any():
        raise ValueError("Incomplete reference price coverage")
    midnight = index.closed % DAY == 0
    daily_closes = {(index.symbols[code], closed): row for code, closed, row in
                    zip(index.code[midnight].tolist(), index.closed[midnight].tolist(), np.flatnonzero(midnight).tolist())}
    flags = set()
    for opened, first, last in steps:
        day = opened - opened % DAY
        rows = dict(zip((index.symbols[code] for code in index.code[first:last].tolist()), range(first, last)))
        stopping = index.delistings.get(opened, ())
        stopping_symbols = {symbol for symbol, _ in stopping}
        for name, held in positions.items():
            for symbol, position in held.items():
                if symbol in rows:
                    settlement = index.funding_at[rows[symbol]]
                elif symbol in stopping_symbols:
                    settlement = index.delisting_funding.get(symbol, -1)
                else:
                    continue
                if settlement >= 0:
                    amount = -position["quantity"] * index.funding_mark.item(settlement) * index.funding_rate.item(settlement)
                    totals[day, name] += amount
                    position["funding"] += amount
            for symbol, info in stopping:
                if symbol not in held:
                    continue
                position = held.pop(symbol)
                price = info.get("settlement_price") if info.get("settlement_source") else None
                if price is None:
                    price = index.fallback_marks.get(symbol)
                    if price is None:
                        raise ValueError(f"Missing reference delisting mark: {symbol}")
                    flags.add(f"delisting_fallback:{symbol}")
                totals[day, name] += position["quantity"] * (price - position["price"])
                totals[day, name] -= abs(position["quantity"]) * price * fee_per_side
            if not rows:
                continue
            if any(symbol not in rows for symbol in held):
                raise ValueError("Missing prices for an open reference holding")
            for symbol, position in held.items():
                mark_open = index.mark_open.item(rows[symbol])
                if liquidation_exit(
                        side=1 if position["quantity"] > 0 else -1, entry_price=position["entry_price"],
                        stake=position["stake"], cumulative_funding=position["funding"], mark_open=mark_open,
                        mark_high=mark_open, mark_low=mark_open, tiers=index.tiers.at(opened), settings=settings):
                    raise ValueError("Mark gap through liquidation trigger")
        if not rows:
            continue
        if opened == day:
            if eligible_by_day[utc_date(day // DAY)] - set(rows):
                raise ValueError("Missing price coverage for an eligible reference coin")
            eligible = sorted(eligible_by_day[utc_date(day // DAY)])
            weights = {name: {} for name in returns.columns}
            if len(eligible) >= settings.reference_min_coins:
                weights["B"] = dict.fromkeys(eligible, settings.concurrent_notional_budget / len(eligible))
                rank_end = day - settings.reference_lag_days * DAY
                rank_start = rank_end - settings.reference_momentum_days * DAY
                scores = {symbol: index.close.item(daily_closes[symbol, rank_end]) / index.close.item(daily_closes[symbol, rank_start]) - 1
                          for symbol in eligible
                          if (symbol, rank_end) in daily_closes and (symbol, rank_start) in daily_closes
                          and index.available[daily_closes[symbol, rank_end]] <= day
                          and index.available[daily_closes[symbol, rank_start]] <= day}
                if len(scores) >= settings.reference_min_coins:
                    ranked = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))
                    third = int(len(ranked) * settings.reference_tail_fraction)
                    weights["M_LO"] = dict.fromkeys(ranked[:third], settings.concurrent_notional_budget / third)
                    weights["M_LS"] = dict.fromkeys(ranked[:third], settings.concurrent_notional_budget * settings.reference_long_short_leg / third)
                    weights["M_LS"].update(dict.fromkeys(ranked[-third:], -settings.concurrent_notional_budget * settings.reference_long_short_leg / third))
            for name, held in positions.items():
                for symbol in sorted(set(held) | set(weights[name])):
                    price = index.open.item(rows[symbol])
                    previous = held.get(symbol, {"quantity": 0., "price": price})
                    quantity = weights[name].get(symbol, 0.) / price
                    totals[day, name] += previous["quantity"] * (price - previous["price"])
                    totals[day, name] -= abs(quantity - previous["quantity"]) * price * fee_per_side
                    if quantity:
                        held[symbol] = {"quantity": quantity, "price": price,
                                        "entry_price": price, "stake": abs(weights[name][symbol]), "funding": 0.}
                    else:
                        held.pop(symbol, None)
        for name, held in positions.items():
            for symbol, position in list(held.items()):
                row = rows[symbol]
                closed = index.closed.item(row)
                inside = range(index.funding_from[row], index.funding_to[row])
                minimum_funding = position["funding"]
                for settlement in inside:
                    amount = -position["quantity"] * index.funding_mark.item(settlement) * index.funding_rate.item(settlement)
                    settled = index.funding_time.item(settlement)
                    totals[settled - settled % DAY, name] += amount
                    position["funding"] += amount
                    minimum_funding = min(minimum_funding, position["funding"])
                if index.tiers.changes_inside(opened, closed):
                    raise ValueError("Ambiguous intrabar maintenance tier change")
                liquidation = liquidation_exit(
                    side=1 if position["quantity"] > 0 else -1, entry_price=position["entry_price"],
                    stake=position["stake"], cumulative_funding=minimum_funding, mark_open=index.mark_open.item(row),
                    mark_high=index.mark_high.item(row), mark_low=index.mark_low.item(row), tiers=index.tiers.at(opened),
                    settings=settings)
                if liquidation is not None:
                    liquidation_price, worst_case = liquidation
                    # Unlike a strategy run, a reference never takes a worst case: a lower reference return can raise
                    # the alpha of every strategy exposed to it.
                    if worst_case in ("gap", "depleted_gap"):
                        raise ValueError("Mark gap through liquidation trigger")
                    if inside:
                        raise ValueError("Ambiguous intrabar reference funding and liquidation")
                    totals[day, name] += position["quantity"] * (liquidation_price - position["price"])
                    totals[day, name] -= isolated_margin(stake=position["stake"], quantity=position["quantity"],
                                                         entry_price=position["entry_price"], price=liquidation_price,
                                                         funding=position["funding"])
                    totals[day, name] -= abs(position["quantity"]) * liquidation_price * fee_per_side
                    held.pop(symbol)
                    flags.add(f"reference_liquidation:{name}:{symbol}:{timestamp(opened).isoformat()}")
                    continue
                totals[day, name] += position["quantity"] * (index.close.item(row) - position["price"])
                position["price"] = index.close.item(row)
    for (day, name), total in totals.items():
        returns.at[timestamp(day), name] = total
    returns.attrs["flags"] = tuple(sorted(flags))
    return returns
