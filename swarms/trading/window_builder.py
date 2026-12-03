import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from swarms.trading.binance_archives import ArchiveDataError, settled_symbol
from swarms.trading.snapshots import FLOW_COLUMNS, TABLE_COLUMNS, write_snapshot
from swarms.trading.strategy_inputs import hourly_metrics
from swarms.trading.universe import attach_settlement_marks, build_eligibility


ARCHIVE_KINDS = {"klines": "klines", "mark_prices": "markPriceKlines", "premium_index": "premiumIndexKlines",
                 "funding": "fundingRate", "metrics": "metrics"}


def empty_table(name):
    clocks = {"open_time", "close_time", "available_at", "settlement_time", "observed_at", "day"}
    return pd.DataFrame({column: pd.Series(dtype="datetime64[ns, UTC]" if column in clocks else
                                         "str" if column == "symbol" else "bool" if column == "eligible" else "float64")
                         for column in TABLE_COLUMNS[name]})


def _archive_spans(record, left, right):
    """The archive directories holding a contract's data from left to right: its archive symbol's, and from its final
    archive day the <SYMBOL>SETTLED directory Binance moved that day to when a relaunch took the symbol."""
    archive = record.archive_symbol or record.symbol
    final = None if record.final_archive_day is None else pd.Timestamp(record.final_archive_day)
    if final is None or right <= final:
        return [(archive, left, right)]
    if left >= final:
        return [(settled_symbol(archive), left, right)]
    return [(archive, left, final), (settled_symbol(archive), final, right)]


def _write_report(path, definition, stage, problems, tolerated):
    report = {"window_id": definition.window_id, "definition_sha256": definition.sha256, "stage": stage,
              "problems": [{"symbol": error.symbol, "input": name, "kind": error.kind, "interval": error.interval,
                            "start": error.start.isoformat(), "end": error.end.isoformat(), "findings": list(error.findings)}
                           for name, error in problems],
              "tolerated": tolerated}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as temporary:
        json.dump(report, temporary, indent=2)
    Path(temporary.name).chmod(0o640 if stage == "exploration" else 0o600)
    Path(temporary.name).replace(path)


def build_window(destination, definition, archives, *, stage, source_root, forward_end=None):
    """Reads every input of every contract, then writes the snapshot.

    Data problems are collected per symbol and input; with any, the build writes them to <destination>.build-report.json
    instead of a snapshot and fails. What the reader tolerated goes into that report, written also by a build without
    problems when the list is not empty, and into the snapshot manifest. Any other error stops the build at once.
    """
    if stage not in ("exploration", "confirmation") or definition.venue != "binance":
        raise ValueError("The archive builder supports Binance exploration or confirmation snapshots")
    definition.verify_data_code(source_root)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    report = destination.with_name(destination.name + ".build-report.json")
    report.unlink(missing_ok=True)
    start = pd.Timestamp(definition.search_start if stage == "exploration" else definition.holdout_start)
    end = pd.Timestamp(definition.holdout_start if stage == "exploration" else definition.cutoff)
    if forward_end is not None:
        forward_end = pd.Timestamp(forward_end)
        if stage != "confirmation" or forward_end.tz is None or forward_end <= end or forward_end != forward_end.normalize():
            raise ValueError("Forward snapshot bounds must extend confirmation through UTC midnight")
        end = forward_end
    history_start = start - pd.Timedelta(days=definition.settings.liquidity_lookback_days)
    starts = {(item.symbol, item.input): pd.Timestamp(item.start) for item in definition.input_starts}
    frames = {name: [] for name in TABLE_COLUMNS}
    receipts, problems, tolerated = [], [], []

    def read(record, name, left, right, interval="1h", terminal_time=None):
        """The record's rows from its archive directories, under its own symbol, or None after any data problem."""
        pieces, failed = [], False
        for symbol, span_start, span_end in _archive_spans(record, left, right):
            arguments = {"terminal_time": terminal_time} if terminal_time is not None and span_end == right else {}
            try:
                frame = archives.read(symbol, ARCHIVE_KINDS[name], span_start, span_end, settings=definition.settings,
                                      interval=interval, **arguments)
            except ArchiveDataError as error:
                problems.append((name, error))
                failed = True
                continue
            receipts.extend({"start": span_start, "end": span_end} | item for item in frame.attrs.get("archives", ()))
            if frame.attrs.get("tolerated"):
                tolerated.append({"symbol": record.symbol, "input": name, "kind": ARCHIVE_KINDS[name],
                                  "interval": None if name in ("funding", "metrics") else interval,
                                  "start": span_start.isoformat(), "end": span_end.isoformat(),
                                  "findings": list(frame.attrs["tolerated"])})
            frame.attrs = {}
            pieces.append(frame.assign(symbol=record.symbol))
        return None if failed else pd.concat(pieces, ignore_index=True)

    for record in definition.symbol_map:
        stopped = pd.Timestamp(record.delisted_at) if record.delisted_at else end
        right = min(end, stopped)
        if right < start or record.listed_at >= end:
            continue
        for required in ("klines", "mark_prices", "funding", "premium_index"):
            if (record.symbol, required) not in starts:
                raise ValueError(f"Missing frozen input start: {record.symbol} {required}")
        partial = right < end and right != right.floor("h")
        for name in ARCHIVE_KINDS:
            declared = starts.get((record.symbol, name))
            if declared is None:
                continue
            context_start = start
            if stage == "confirmation":
                delay = max(definition.settings.bar_delay_seconds, definition.settings.metrics_delay_seconds,
                            definition.settings.funding_delay_minutes * 60)
                context_start = (start - pd.Timedelta(seconds=delay, nanoseconds=1)).floor("D")
            left = max(history_start if name == "klines" else context_start, pd.Timestamp(record.listed_at), declared)
            if name in ("klines", "mark_prices", "premium_index"):
                left = left.ceil("h")
                bar_end = right.floor("h")
                frame = read(record, name, left, bar_end) if left < bar_end else None
                if frame is not None:
                    frames[name].append(frame)
                tail = read(record, name, bar_end, right, "1m") if partial and name in ("klines", "mark_prices") else None
                if tail is not None:
                    if name == "mark_prices":
                        frames[name].append(tail)
                    else:
                        reducers = {"symbol": "first", "open_time": "first", "close_time": "last", "available_at": "max",
                                    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
                                    "quote_volume": "sum", "trade_count": "sum", "taker_buy_volume": "sum", "taker_buy_quote_volume": "sum"}
                        if "ignore" in tail:
                            reducers["ignore"] = "last"
                        segment = tail.groupby("symbol", as_index=False).agg({k: v for k, v in reducers.items() if k != "symbol"})
                        frames["lifecycle_bars"].append(segment.assign(**{field: np.nan for field in FLOW_COLUMNS if tail[field].isna().any()}))
            else:
                terminal = stopped if name == "funding" and record.delisted_at and stopped < end else None
                if left < right or left == right and terminal is not None:
                    frame = read(record, name, left, right, terminal_time=terminal)
                    if frame is not None:
                        frames[name].append(hourly_metrics(frame, settings=definition.settings) if name == "metrics" else frame)
    if problems:
        _write_report(report, definition, stage, problems, tolerated)
        raise ValueError(f"Data problems ({len(problems)}), reported in {report}:\n" + "\n".join(str(error) for _, error in problems))
    tables = {name: pd.concat(values, ignore_index=True) if values else empty_table(name) for name, values in frames.items()}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start=start, end=end, settings=definition.settings)
    settlement_marks = tables["mark_prices"][["symbol", "open_time", "open"]]
    endpoints = []
    for record in definition.symbol_map:
        if record.delisted_at is None:
            continue
        final = tables["mark_prices"][(tables["mark_prices"].symbol == record.symbol)
                                      & tables["mark_prices"].close_time.eq(record.delisted_at)]
        if len(final):
            endpoints.append({"symbol": record.symbol, "open_time": record.delisted_at, "open": final.iloc[-1].close})
    if endpoints:
        settlement_marks = pd.concat([settlement_marks, pd.DataFrame(endpoints)], ignore_index=True)
    tables["funding"] = attach_settlement_marks(tables["funding"].drop(columns="mark_price", errors="ignore"), settlement_marks)
    definition.verify_data_code(source_root)
    manifest = write_snapshot(destination, definition, tables, stage=stage, source_archives=receipts, endbound=end, tolerated=tolerated)
    if tolerated:
        _write_report(report, definition, stage, [], tolerated)
    return manifest
