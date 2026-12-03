"""A holdout read on the fixture window (5.3): the confirmation adapter over the exact holdout, the venue preflight on
the confirmation snapshot's own coverage, evaluate_holdout's checks and the sealed payload's digest."""
import pandas as pd
import pytest

from swarms.trading import confirmation_read
from swarms.trading.confirmation_read import (HoldoutData, PreflightRefused, holdout_summary, preflight,
                                              read_candidate)
from swarms.trading.confirmation_records import payload_sha256
from swarms.trading.gates import evaluate_holdout
from swarms.trading.loop.backtests import gate_input
from swarms.trading.run_summary import research_payload
from swarms.trading.strategy import run_strategy
from tests.confirmation_harness import (CUTOFF, HOLDOUT_START, builder_tolerated, fixture_definition, fixture_tables,
                                        momentum, reads_source, write_snapshots)

RELAUNCH = "SYN040USDT-20240304"


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    return write_snapshots(tmp_path_factory.mktemp("confirmation-read"))


def variant(tmp_path, snapshots, name, *, definition=None, tables=None, tolerated=None, source_archives=()):
    """Another confirmation snapshot of the fixture window beside the shared exploration snapshot."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "exploration").symlink_to(snapshots[0].root)
    return write_snapshots(tmp_path, definition, tables, tolerated=tolerated, source_archives=source_archives,
                           confirmation_name=name)


def without(tables, name, symbol, start, end, clock="open_time"):
    """The tables without one contract's rows of an input over [start, end)."""
    start, end = (pd.Timestamp(value) for value in (start, end))
    start, end = (value if value.tzinfo else value.tz_localize("UTC") for value in (start, end))
    frame = tables[name]
    dropped = frame.symbol.eq(symbol) & frame[clock].ge(start) & frame[clock].lt(end)
    return tables | {name: frame[~dropped].reset_index(drop=True)}


def test_a_read_runs_its_spec_through_a_trials_engine_path_over_the_exact_holdout_and_evaluate_holdout_decides(
        snapshots):
    exploration, confirmation = snapshots
    read = read_candidate(exploration, confirmation, momentum(), None)
    summary = holdout_summary(exploration, confirmation, momentum(), None)
    decided = evaluate_holdout(gate_input(summary), settings=confirmation.settings)
    assert (read.passed, read.gates, read.numbers) == (decided.passed, decided.checks, decided.numbers)
    assert set(read.numbers) == {"G2", "G5", "G7", "G9"} and read.numbers["G5"]["limit"] > 0
    assert read.payload_sha256 == payload_sha256(research_payload(summary))
    assert (summary["days"][0], summary["days"][-1]) == ("2024-02-20", "2024-03-19")
    assert len(summary["days"]) == (CUTOFF - HOLDOUT_START).days and summary["pooled"]
    assert read.preflight["admitted"] and read.preflight["required_inputs"] == ["klines", "mark_prices"]
    assert (read.preflight["checked_by_the_build"], read.preflight["recorded_unknowns"]) == (["funding"], {})


def test_warm_up_opens_no_position_so_none_carries_search_period_p_and_l_into_the_holdout(snapshots):
    exploration, confirmation = snapshots
    spec = momentum(lookback=120, horizon=480)
    holdout = HoldoutData(exploration, confirmation)
    market, inputs, eligible = holdout.strategy_inputs(4)
    read = run_strategy(market, spec, inputs, eligible, start=HOLDOUT_START, end=CUTOFF, settings=holdout.settings)
    whole, whole_inputs, whole_eligible = confirmation.prepare(timeframe_hours=4, exploration=exploration, end=CUTOFF)
    unrestricted = run_strategy(whole, spec, whole_inputs, whole_eligible, start=HOLDOUT_START, end=CUTOFF,
                                settings=holdout.settings)
    entries = [trade.entry_time for trade in read.trades]
    assert entries and min(entries) == HOLDOUT_START
    carried = {trade.id for trade in unrestricted.trades if trade.entry_time < HOLDOUT_START}
    assert carried and {piece.trade_id for piece in unrestricted.daily_pnl} & carried, (
        "a continuous run would carry warm-up positions and their P&L into the holdout")
    assert {piece.trade_id for piece in read.daily_pnl} <= {trade.id for trade in read.trades}
    assert all(leg.time >= HOLDOUT_START for leg in read.cost_legs)


def test_nothing_at_or_after_the_cutoff_is_read_so_other_forward_data_changes_nothing(snapshots, tmp_path):
    exploration, confirmation = snapshots
    tables = fixture_tables()
    altered = {}
    for name, frame in tables.items():
        clock = {"funding": "settlement_time", "metrics": "observed_at"}.get(name, "open_time")
        later = frame[clock].ge(CUTOFF)
        numbers = [column for column in frame.columns if column not in ("symbol", "interval_hours")
                   and pd.api.types.is_float_dtype(frame[column])]
        changed = frame.copy()
        changed.loc[later, numbers] = changed.loc[later, numbers] * 3
        altered[name] = changed
    other = variant(tmp_path, snapshots, "forward", tables=altered)[1]
    assert other.manifest.sha256 != confirmation.manifest.sha256
    for spec, symbol in ((momentum(), None), (momentum(), "SYN003USDT")):
        assert read_candidate(exploration, other, spec, symbol) == read_candidate(exploration, confirmation, spec,
                                                                                  symbol)


def test_a_single_coin_read_keeps_its_coin_with_the_whole_unit_budget_and_its_single_coin_checks(snapshots):
    exploration, confirmation = snapshots
    holdout = HoldoutData(exploration, confirmation)
    market, inputs, eligible = holdout.strategy_inputs(4)
    run = run_strategy(market, momentum(lookback=24, horizon=24), inputs, eligible, start=HOLDOUT_START, end=CUTOFF,
                       settings=holdout.settings, symbol="SYN003USDT")
    assert run.trades and {trade.symbol for trade in run.trades} == {"SYN003USDT"}
    assert {trade.stake for trade in run.trades} == {holdout.settings.concurrent_notional_budget}
    summary = holdout_summary(exploration, confirmation, momentum(lookback=24, horizon=24), "SYN003USDT")
    read = read_candidate(exploration, confirmation, momentum(lookback=24, horizon=24), "SYN003USDT")
    assert not summary["pooled"] and set(summary["coin_pnl"]) == {"SYN003USDT"}
    assert read.numbers["G9"] is None and set(read.numbers["G7"]) == {"without_best_trades"}
    pooled = preflight(confirmation, momentum(lookback=24, horizon=24), None)
    assert read.preflight["admitted"] and read.preflight["recorded_unknowns"] == pooled["recorded_unknowns"]


def test_a_refused_preflight_stops_the_attempt_with_its_reasons_and_never_runs_the_read(snapshots, tmp_path,
                                                                                         monkeypatch):
    exploration = snapshots[0]
    tables = without(fixture_tables(), "premium_index", "SYN005USDT", "2024-03-01", "2024-03-02")
    confirmation = variant(tmp_path, snapshots, "gap", tables=tables)[1]

    def never(*arguments):
        raise AssertionError("the read ran")

    monkeypatch.setattr(confirmation_read, "holdout_summary", never)
    with pytest.raises(PreflightRefused) as refused:
        read_candidate(exploration, confirmation, reads_source("premium_close"), None)
    assert str(refused.value) == "The preflight refused the read for 1 reason: SYN005USDT: incomplete premium_index " \
                                 "coverage"
    assert preflight(confirmation, momentum(), None)["admitted"]


def test_funding_coverage_is_the_window_builds_own_check_so_no_funding_row_refuses_a_read(snapshots, tmp_path):
    """A move to a longer funding schedule read as a gap under a second, forward-only rule (2026-11-07); the build that
    wrote the snapshot is the one rule, and the snapshot's hashes keep what it checked."""
    exploration = snapshots[0]
    funding = fixture_tables()["funding"]
    shortened = funding.symbol.eq("SYN005USDT") & funding.settlement_time.eq(pd.Timestamp("2024-03-05T08:00Z"))
    earlier = funding[shortened].assign(settlement_time=lambda frame: frame.settlement_time - pd.Timedelta(hours=4),
                                        available_at=lambda frame: frame.available_at - pd.Timedelta(hours=4),
                                        interval_hours=4)
    funding = pd.concat([funding.assign(interval_hours=funding.interval_hours.mask(shortened, 4)), earlier])
    tables = fixture_tables() | {"funding": funding.sort_values(["symbol", "settlement_time"]).reset_index(drop=True)}
    confirmation = variant(tmp_path, snapshots, "schedule", tables=tables)[1]
    evidence = preflight(confirmation, momentum(), None)
    assert evidence["admitted"], evidence["reasons"]
    assert (evidence["required_inputs"], evidence["checked_by_the_build"]) == (["klines", "mark_prices"], ["funding"])
    assert read_candidate(exploration, confirmation, momentum(), None).preflight == evidence


def test_a_gap_the_snapshot_manifest_lists_as_tolerated_is_a_recorded_unknown(snapshots, tmp_path):
    from swarms.trading.binance_archives import _listed

    exploration = snapshots[0]
    missing = pd.date_range("2024-03-01T05:00Z", periods=3, freq="h")
    tables = without(without(fixture_tables(), "premium_index", "SYN005USDT", missing[0], missing[-1] + pd.Timedelta(
        hours=1)), "premium_index", "SYN006USDT", "2024-03-03", "2024-03-04")
    definition = fixture_definition()
    premium = [{"symbol": "SYN005USDT", "input": "premium_index", "kind": "premiumIndexKlines", "interval": "1h",
                "start": "2024-02-19T00:00:00+00:00", "end": "2024-03-30T00:00:00+00:00",
                "findings": [_listed("missing bars", missing, limit=None)]},
               {"symbol": "SYN006USDT", "input": "premium_index", "kind": "premiumIndexKlines", "interval": "1h",
                "start": "2024-02-19T00:00:00+00:00", "end": "2024-03-30T00:00:00+00:00",
                "findings": [_listed("absent daily files", ["2024-03-03"], limit=None)]}]
    confirmation = variant(tmp_path, snapshots, "tolerated", tables=tables,
                           tolerated=builder_tolerated(definition, tables) + premium)[1]
    evidence = preflight(confirmation, reads_source("premium_close"), None)
    assert evidence["admitted"] and evidence["recorded_unknowns"]["premium_index"] == {"tolerated": 4}
    unrecorded = variant(tmp_path / "unrecorded", snapshots, "unrecorded", tables=tables)[1]
    assert preflight(unrecorded, reads_source("premium_close"), None)["reasons"] == [
        "SYN005USDT: incomplete premium_index coverage", "SYN006USDT: incomplete premium_index coverage"]


def test_a_metrics_day_only_the_archive_quality_records_hold_is_a_recorded_unknown_of_the_contract_trading_then(
        snapshots, tmp_path):
    exploration = snapshots[0]
    tables = without(without(fixture_tables(), "metrics", "SYN006USDT", "2024-03-05", "2024-03-06", "observed_at"),
                     "metrics", RELAUNCH, "2024-03-10", "2024-03-11", "observed_at")
    definition = fixture_definition(input_starts=[{"symbol": RELAUNCH, "input": "metrics",
                                                   "start": "2024-03-05T00:00:00Z"}])

    def missing_day(directory, day):
        following = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
        return {"url": f"https://data.binance.vision/data/futures/um/daily/metrics/{directory}/{directory}-metrics-"
                       f"{day}.zip", "sha256": None, "start": f"{day}T00:00:00Z", "end": f"{following}T00:00:00Z",
                "quality": {"convention": None, "convention_from": None, "file_missing": True, "rows": 0,
                            "missing_slots": 288, "duplicates": 0, "conflicts": 0, "off_grid": 0}}

    receipts = [missing_day("SYN006USDT", "2024-03-05"), missing_day("SYN040USDT", "2024-03-10")]
    confirmation = variant(tmp_path, snapshots, "quality", definition=definition, tables=tables,
                           source_archives=receipts)[1]
    evidence = preflight(confirmation, reads_source("open_interest"), None)
    assert evidence["admitted"], evidence["reasons"]
    assert evidence["recorded_unknowns"]["metrics"] == {"declared": 1, "quality": 2}
    unrecorded = variant(tmp_path / "unrecorded", snapshots, "unrecorded", definition=definition, tables=tables)[1]
    assert preflight(unrecorded, reads_source("open_interest"), None)["reasons"] == [
        "SYN006USDT: incomplete metrics coverage", f"{RELAUNCH}: incomplete metrics coverage"]


def test_rows_are_expected_from_an_inputs_frozen_start_and_from_the_listing_without_one(snapshots, tmp_path):
    exploration = snapshots[0]
    tables = without(fixture_tables(), "premium_index", "SYN007USDT", "2024-02-01", "2024-03-01")
    declared = fixture_definition(input_starts=[{"symbol": "SYN007USDT", "input": "premium_index",
                                                 "start": "2024-03-01T00:00:00Z"}])
    confirmation = variant(tmp_path, snapshots, "declared", definition=declared, tables=tables)[1]
    evidence = preflight(confirmation, reads_source("premium_close"), None)
    assert evidence["admitted"] and evidence["recorded_unknowns"]["premium_index"] == {"declared": 1}
    undeclared = variant(tmp_path / "undeclared", snapshots, "undeclared", tables=tables)[1]
    assert preflight(undeclared, reads_source("premium_close"), None)["reasons"] == [
        "SYN007USDT: incomplete premium_index coverage"]


def test_a_tolerated_finding_of_a_kind_the_read_does_not_know_stops_the_attempt():
    from swarms.trading.confirmation_read import _tolerated_spans
    from swarms.trading.snapshots import ToleratedFindings

    record = ToleratedFindings(symbol="AAAUSDT", input="premium_index", kind="premiumIndexKlines", interval="1h",
                               start="2024-02-29T23:00Z", end="2024-03-02T16:00Z",
                               findings=("a gap of a kind nobody wrote down yet (1): 2024-03-01",))
    with pytest.raises(ValueError, match="unreadable tolerated finding"):
        _tolerated_spans(record)


def test_a_single_coin_read_is_refused_for_an_unrecorded_gap_in_another_coin_its_graph_reads(snapshots, tmp_path):
    exploration = snapshots[0]
    tables = without(fixture_tables(), "premium_index", "SYN005USDT", "2024-03-01", "2024-03-02")
    confirmation = variant(tmp_path, snapshots, "context-gap", tables=tables)[1]
    evidence = preflight(confirmation, reads_source("premium_close"), "SYN003USDT")
    assert not evidence["admitted"] and evidence["reasons"] == ["SYN005USDT: incomplete premium_index coverage"]
