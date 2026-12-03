from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

import pandas as pd
import pytest

from swarms.trading.execution import ExecutionPolicy, ExitRule, MarketData, run
from tests.test_execution import market, signals

STAMP = pd.Timestamp("2024-01-02T00:00Z")


def settled(inputs, *, rate=.005, symbol="AAA", time=STAMP):
    inputs["funding"] = pd.DataFrame([{"symbol": symbol, "settlement_time": time,
                                       "available_at": time + pd.Timedelta(minutes=5), "rate": rate,
                                       "mark_price": 100.}])
    return inputs


def execute(inputs, stamp_price=None, policy=None):
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    exits = {"policy": policy} if policy is not None else {"horizon": inputs["horizon"]}
    return run(data, inputs["signals"], start=inputs["start"], end=inputs["end"], settings=SETTINGS,
               stamp_price=stamp_price, **exits)


class Prices:
    """A stamp price source that records each fill the engine moved to it."""

    def __init__(self, price):
        self.price, self.asked = price, []

    def __call__(self, symbol, stamp):
        self.asked.append((symbol, stamp))
        return self.price


def funding(result):
    return sum(piece.funding_pnl for piece in result.daily_pnl)


def test_an_exit_at_a_stamp_keeps_the_settlement_and_fills_at_the_stamp_price():
    inputs = settled(market())
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", -1))
    inputs["horizon"] = 1
    prices = Prices(108.)
    result = execute(inputs, prices)
    trade, = result.trades
    assert (trade.entry_price, trade.exit_price, trade.exit_time, trade.exit_reason) == (100, 108, STAMP, "horizon")
    assert funding(result) == pytest.approx(.005)
    assert prices.asked == [("AAA", STAMP)]


def test_without_a_stamp_price_source_the_same_exit_fills_at_the_open():
    inputs = settled(market())
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", -1))
    inputs["horizon"] = 1
    trade, = execute(inputs).trades
    assert (trade.exit_price, trade.exit_time) == (100, STAMP)


def test_an_entry_at_a_stamp_pays_none_of_that_settlement_and_fills_at_the_stamp_price():
    inputs = settled(market())
    inputs["signals"] = signals(("AAA", "2024-01-02T00:00Z", 1))
    inputs["horizon"] = 2
    prices = Prices(95.)
    result = execute(inputs, prices)
    trade, = result.trades
    assert (trade.entry_time, trade.entry_price, trade.exit_price) == (STAMP, 95, 100)
    assert funding(result) == 0
    assert prices.asked == [("AAA", STAMP)]


def test_a_flip_at_a_stamp_keeps_both_fills_on_the_bar_open_so_a_zero_cooldown_still_re_enters():
    inputs = settled(market())
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", 1), ("AAA", "2024-01-02T00:00Z", -1))
    policy = ExecutionPolicy(exits=(ExitRule("horizon", bars=10),), opposite="flip")
    first, second = execute(inputs, Prices(104.), policy).trades
    assert (first.side, first.exit_time, first.exit_price, first.exit_reason) == (1, STAMP, 104, "signal")
    assert (second.side, second.entry_time, second.entry_price) == (-1, STAMP, 104)


def test_run_strategy_passes_the_stamp_price_source_to_the_engine():
    from dataclasses import replace
    from datetime import date

    from swarms.trading.strategy import run_strategy
    from tests.test_strategy_rebalance import ranked_exit_case

    data, panels, eligible, spec = ranked_exit_case()
    entered = pd.Timestamp("2024-01-01T01:00Z")
    data = replace(data, funding=settled({}, time=entered)["funding"])
    prices = Prices(97.)
    result = run_strategy(data, spec, panels, eligible, start=date(2024, 1, 1), end=date(2024, 1, 5),
                          settings=SETTINGS, stamp_price=prices)
    trade, = [trade for trade in result.trades if trade.symbol == "AAA"]
    assert (trade.entry_time, trade.entry_price) == (entered, 97)
    assert ("AAA", entered) in prices.asked


@pytest.fixture
def frozen_snapshot(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.universe import build_eligibility
    from swarms.trading.window_manifest import WindowDefinition
    from tests.fixture_window import load_fixture_window
    from tests.test_window_manifest import data_checkout, definition_data

    root = data_checkout(tmp_path)
    window = load_fixture_window()
    template = definition_data()["symbol_map"][0]
    records = [template | {"symbol": symbol, "instrument_id": symbol.lower(), "base_asset": symbol[:-4],
                           "listed_at": info["listed_at"], "delisted_at": info["delisted_at"],
                           "settlement_price": info.get("settlement_price"),
                           "settlement_source": info.get("settlement_source")}
               for symbol, info in window.metadata["symbols"].items()]
    definition = WindowDefinition.model_validate(definition_data() | {
        "search_start": "2024-01-01T00:00:00Z", "holdout_start": "2024-04-01T00:00:00Z",
        "cutoff": "2025-04-01T00:00:00Z", "symbol_map": records, "input_starts": []})
    tables = {name: window.tables[name] for name in ("klines", "mark_prices", "funding", "premium_index", "metrics")}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start="2024-01-01T00:00:00Z",
                                              end="2024-03-31T00:00:00Z", settings=definition.settings)
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]
    manifest = write_snapshot(root / "search", definition, tables, stage="exploration")
    engine = root / "swarms/trading/execution.py"
    engine.write_text(engine.read_text() + "\n# live timing\n")
    return root, manifest


def test_a_changed_engine_opens_a_frozen_snapshot_only_under_a_named_override(frozen_snapshot):
    from swarms.trading.exploration_data import ExplorationData

    root, manifest = frozen_snapshot
    with pytest.raises(ValueError, match="Frozen data code hash mismatch"):
        ExplorationData(root / "search", expected_sha256=manifest.sha256, source_root=root)
    opened = ExplorationData(root / "search", expected_sha256=manifest.sha256, source_root=root,
                             data_code_override="live-timing-replay")
    assert opened.data_code_override == "live-timing-replay"
    frozen, running = opened.data_code_hashes["frozen"], opened.data_code_hashes["running"]
    assert frozen["swarms/trading/execution.py"] != running["swarms/trading/execution.py"]
    assert {path for path in frozen if frozen[path] != running[path]} == {"swarms/trading/execution.py"}
    assert len(opened.table("klines"))


def test_the_override_keeps_every_other_snapshot_check(frozen_snapshot):
    from swarms.trading.exploration_data import ExplorationData

    root, manifest = frozen_snapshot
    with pytest.raises(ValueError, match="Snapshot manifest hash mismatch"):
        ExplorationData(root / "search", expected_sha256="0" * 64, source_root=root,
                        data_code_override="live-timing-replay")
    with pytest.raises(ValueError, match="names its outside analysis"):
        ExplorationData(root / "search", expected_sha256=manifest.sha256, source_root=root, data_code_override=" ")
    opened = ExplorationData(root / "search", expected_sha256=manifest.sha256, source_root=root,
                             data_code_override="live-timing-replay")
    artifact = next(item for item in manifest.artifacts if item.table == "klines")
    path = root / "search" / artifact.path
    path.chmod(0o600)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Snapshot artifact hash mismatch"):
        opened.table("klines")


def test_a_delisting_exit_at_a_stamp_keeps_its_settlement_price():
    inputs = market(symbols=("AAA", "BBB"))
    for table in ("klines", "mark_prices"):
        frame = inputs[table]
        inputs[table] = frame[(frame.symbol != "AAA") | (frame.close_time <= STAMP)]
    inputs["metadata"]["symbols"]["AAA"] = {"delisted_at": STAMP.isoformat(), "settlement_price": 75,
                                               "settlement_source": "synthetic_verified_record"}
    inputs = settled(inputs)
    inputs["signals"] = signals(("AAA", "2024-01-01T23:00Z", 1))
    inputs["horizon"] = 100
    prices = Prices(999.)
    trade, = execute(inputs, prices).trades
    assert (trade.exit_price, trade.exit_reason) == (75, "delisting")
    assert prices.asked == []
