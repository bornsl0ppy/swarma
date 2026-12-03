"""The live-timing replay of window 1's funding candidates, as pre-registered in section 7 of the research protocol
(2026-12-01). Its results are plans/live-timing-replay-results.json.

    .venv/bin/python scripts/live_timing_replay.py run --config replay.json   # the driver, as root on the host
    .venv/bin/python scripts/live_timing_replay.py holdout < request.json     # the sealed child, as schwarma-confirm

The driver connects to the ledger as the owner. It backfills the outside trials the window's count still lacks,
declares and journals every run before it starts, re-runs each candidate's batch on the search period at live timing,
judges G1-G9 at the pre-registered trial count, and has a sealed child read the holdout once per strategy, which
returns its checks and aggregates only. Each strategy's outcome then follows mechanically: works, unproven_candidate
or dead. Results go to the ledger's outside results and to a JSON file for the repository.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarms.trading.binance_archives import ArchiveDataError, BinanceArchives  # noqa: E402
from swarms.trading.campaign_data import CampaignData  # noqa: E402
from swarms.trading.code_versions import code_version  # noqa: E402
from swarms.trading.confirmation_data import ConfirmationData  # noqa: E402
from swarms.trading.confirmation_read import HoldoutData, preflight  # noqa: E402
from swarms.trading.execution import nanoseconds  # noqa: E402
from swarms.trading.exploration_data import ExplorationData  # noqa: E402
from swarms.trading.gates import evaluate_gates, evaluate_holdout, gate_input  # noqa: E402
from swarms.trading.loop.backtests import CampaignSpan  # noqa: E402
from swarms.trading.statistics import fit_alpha, sharpe_statistics  # noqa: E402
from swarms.trading.strategy import compile_spec, run_strategy  # noqa: E402
from swarms.trading.window_builder import _archive_spans  # noqa: E402
from swarms.trading.window_manifest import canonical_bytes  # noqa: E402

ANALYSIS = "live-timing-replay"
TRIAL_COUNT = 2001
SETS = {
    "sniper": {"frozen": "8f04206a-79e5-428d-9510-f2738944d153", "batch": (
        "445b8973-9bcd-41ab-9e5a-956538a5d0e8", "73b27596-2f9c-493b-8eb5-c364f5a54d71",
        "94439065-09ce-4843-97ba-abd8ea3985b5", "8f04206a-79e5-428d-9510-f2738944d153",
        "f64cff5c-5751-4b77-b0d5-f043e3e2c601")},
    "bounce": {"frozen": "65e4c11a-8105-4c51-8cc7-6340bc87125d", "batch": (
        "d9117057-8afa-4cb8-9b4f-340fed7401d9", "c9d01b69-798c-4c4c-b10e-fd051f009096",
        "bb10e256-37ac-4856-a16e-47ed24b1d271", "a2891584-d76d-49d2-a1ca-9cd38fcd5c72",
        "65e4c11a-8105-4c51-8cc7-6340bc87125d", "927af777-d1dc-4f71-aa16-0596926071ce",
        "bf9c3156-1f72-4d53-b577-8b4b2c661c82", "48de1ec0-f2b3-4aee-9217-59a5959f511d",
        "93f107de-2de0-4a6f-a57b-b02bd73ed73f")},
    "spark": {"frozen": "cf1202aa-d6a8-41f9-98b2-18ca40009150", "batch": (
        "fae9dd3b-e8f2-47e0-80bd-d0694c73504f", "82ade0a2-89a0-4ee2-9fc9-810bd25281ea",
        "a362c7e8-54a0-4c8d-a2d9-7ae33f8e803f", "0d4941f3-5ddf-456a-ada5-acb80af3a08f",
        "d3eb6678-2dc5-4bac-bb12-93540c605537", "df00f7e7-423d-498b-851d-c44088484d5a",
        "cad6f6f5-319f-43e3-8c09-97ac526e35ab", "cf1202aa-d6a8-41f9-98b2-18ca40009150",
        "2dc7f42e-208a-4aa2-9225-54ae8c645e4e")},
}
# The sniper's and the bounce's kill-only re-reads always run; the spark reads the holdout only after clearing G2-G9
# on the search period (brief, section 15.5).
ALWAYS_READ = ("sniper", "bounce")
# The 4 outside trials of Astraeus's sleeve, run on window 1's exploration snapshot on 2026-11-23 (vault-re,
# docs/ASTRAEUS_SLEEVE.md), which the window's count lacks.
ASTRAEUS = tuple({
    "id": f"astraeus-sleeve-2026-11-23-{variant}", "symbol": None,
    "spec": {"analysis": "astraeus-sleeve", "variant": variant, "source": "vault-re docs/ASTRAEUS_SLEEVE.md",
             "snapshot": "window-1 exploration"},
    "period_start": "2020-01-01T00:00:00+00:00", "period_end": "2025-10-01T00:00:00+00:00",
    "declared_at": "2026-11-23T00:00:00+00:00"} for variant in ("sleeve", "ladder-trend", "ladder-trend-over-sigma",
                                                                 "combo-with-btc-rule"))
MINUTE, HOUR, DAY = pd.Timedelta(minutes=1), pd.Timedelta(hours=1), pd.Timedelta(days=1)
_MINUTE_NS, _HOUR_NS = MINUTE.value, HOUR.value
# Fetch Binance's monthly 1-minute zip when a (directory, month) has at least this many uncached needed days
# (brief, section 15.2b), falling back to daily zips for absent/invalid months or missing days.
MONTHLY_THRESHOLD = 3
# A holdout run's collecting passes download the archive days it reaches until it reaches no new one. Prices from
# downloaded days can move a stop to another bar and so reach new days, so it may take several passes.
COLLECTING_PASSES = 25
# Outside trial ids follow from the run they replay, so a driver that stopped part way resumes on the trials it
# declared instead of declaring new ones, which would raise the pre-registered count.
NAMESPACE = uuid.UUID("5f0c4a8e-3b1d-4f6a-9c2e-7d8b1a0e4c21")


def finite(value):
    """The value with every NaN or infinite float replaced by None: the ledger and the results file take strict JSON,
    and a degenerate statistic of one run must not stop the replay after hours."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if isinstance(value, np.floating):
        return finite(float(value))
    return value


def outside_id(trial_id, data):
    return str(uuid.uuid5(NAMESPACE, f"{ANALYSIS}:{data}:{trial_id}"))


class ReplayDataError(RuntimeError):
    """A download, cache or price the replay can't trust. It stops the replay instead of counting as a failed trial,
    which only a strategy's own data may cause."""


class MissingMinutes(ReplayDataError):
    """A sealed read reached an archive day its cache lacks, which its collecting passes should have downloaded."""


def _compress_minutes(frame) -> tuple[np.ndarray, np.ndarray]:
    """For each UTC hour present with at least one bar in [HH:01, HH:59], the hour's open timestamp (ns) and the open
    price of that first post-stamp minute bar."""
    times = nanoseconds(frame.open_time)
    opens = frame.open.to_numpy(dtype=float)
    post_stamp = (times % _HOUR_NS) >= _MINUTE_NS
    if not post_stamp.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=float)
    times, opens = times[post_stamp], opens[post_stamp]
    hours = times - (times % _HOUR_NS)
    first = np.empty(len(hours), dtype=bool)
    first[0] = True
    first[1:] = hours[1:] != hours[:-1]
    return hours[first], opens[first]


def _present_days(frame) -> set[str]:
    return {f"{day:%Y-%m-%d}" for day in frame.open_time.dt.floor("D").unique()}


class MinuteCache:
    """In-memory compressed post-stamp minute index shared across trials in one process.

    Each cached archive holds at most one fill open price per UTC hour (~12 KB per month, ~0.4 KB per day) plus its
    receipt, so multi-trial batches parse each monthly or daily archive at most once.
    """

    def __init__(self, archives):
        self.archives = archives
        self._daily = {}
        self._monthly = {}

    def put_daily(self, directory, day, found):
        if found is None or isinstance(found, str):
            entry = found
        else:
            frame, receipt = found
            entry = (*_compress_minutes(frame), receipt)
        self._daily[(directory, day)] = entry
        return entry

    def put_monthly(self, directory, month, found):
        if found is None or isinstance(found, str):
            entry = found
        else:
            frame, receipt = found
            entry = (*_compress_minutes(frame), _present_days(frame), receipt)
        self._monthly[(directory, month)] = entry
        return entry

    def daily(self, directory, day):
        key = (directory, day)
        if key not in self._daily:
            self.put_daily(directory, day, _minute_day(self.archives, directory, day))
        return self._daily[key]

    def monthly(self, directory, month):
        key = (directory, month)
        if key not in self._monthly:
            self.put_monthly(directory, month, _minute_month(self.archives, directory, month))
        return self._monthly[key]

    def clear(self):
        self._daily.clear()
        self._monthly.clear()


class StampPrices:
    """Live timing's fill price at a funding stamp: the open of the first 1-minute bar at or after 60 seconds past the
    stamp and before the hour ends, from Binance's 1-minute archive of the contract's directory (monthly when cached,
    daily otherwise); with no such bar, or no valid file for the day, the close of the hourly kline that starts at the
    stamp (brief, O4).

    `record` prices nothing from minutes: it notes the archive days a run needs and answers the hourly open, so a dry
    pass lists what to download first. `cached_only` never downloads, for the sealed child without a network: with
    `collect`, a day its cache lacks is noted and priced at the hourly open, so one pass lists every missing day;
    without it, such a day raises."""

    def __init__(self, archives, symbol_map, hourly, *, fallback_days=(), record=False, cached_only=False,
                 collect=False, cache=None):
        self.archives, self.hourly = archives, hourly
        self.records = {record.symbol: record for record in symbol_map}
        self.fallback_days = set(map(tuple, fallback_days))
        self.record, self.cached_only, self.collect = record, cached_only, collect
        self.cache = cache if cache is not None else MinuteCache(archives)
        self.needed, self.missing, self.absent, self.invalid, self.receipts = set(), set(), set(), {}, {}
        self.fills = self.fallbacks = 0
        self.downloaded = False
        self._resolved = {}

    def __call__(self, symbol, stamp):
        stamp = pd.Timestamp(stamp)
        hour_open, hour_close = self.hourly.at(symbol, stamp)
        directory, day = self.directory(symbol, stamp)
        if self.record:
            self.needed.add((directory, day))
            return hour_open
        found = self._load(directory, day)
        if found is _MISSING:
            return hour_open
        self.fills += 1
        if found is not None:
            hours, opens = found
            position = int(np.searchsorted(hours, stamp.value))
            if position < len(hours) and hours[position] == stamp.value:
                return float(opens[position])
        self.fallbacks += 1
        return hour_close

    def directory(self, symbol, stamp):
        day = stamp.floor("D")
        spans = [span for span in _archive_spans(self.records[symbol], day, day + DAY) if span[1] <= stamp < span[2]]
        return spans[0][0], f"{day:%Y-%m-%d}"

    def _load(self, directory, day):
        key = (directory, day)
        if key in self._resolved:
            return self._resolved[key]
        if key in self.fallback_days:
            self._resolved[key] = None
            return None
        month = day[:7]
        daily_exists = minute_path(self.archives, directory, day).exists()
        monthly_exists = not daily_exists and monthly_minute_path(self.archives, directory, month).exists()
        if monthly_exists:
            found = self.cache.monthly(directory, month)
            if isinstance(found, str):
                raise ReplayDataError(f"Cached monthly archive {directory} {month} is invalid: {found}")
            # A monthly file that omits the day leaves it to the day's own file, which is downloaded or, in the sealed
            # child, collected like any missing day.
            if isinstance(found, tuple) and day in found[2]:
                hours, opens, _, receipt = found
                self.receipts[receipt["url"]] = receipt["sha256"]
                self._resolved[key] = (hours, opens)
                return hours, opens
        if not daily_exists:
            if self.cached_only:
                if self.collect:
                    self.missing.add(key)
                    self._resolved[key] = _MISSING
                    return _MISSING
                raise MissingMinutes(f"{directory} {day}")
            self.downloaded = True
        found = self.cache.daily(directory, day)
        if found is None:
            self.absent.add(key)
            self._resolved[key] = None
            return None
        if isinstance(found, str):
            self.invalid[f"{directory} {day}"] = found
            self._resolved[key] = None
            return None
        hours, opens, receipt = found
        self.receipts[receipt["url"]] = receipt["sha256"]
        self._resolved[key] = (hours, opens)
        return hours, opens


_MISSING = object()


def _minute_day(archives, directory, day):
    """One archive day: its bars and receipt, None where the archive has no file, or the reason its file is invalid,
    which the replay treats like a missing file. A checksum or cache failure stops the replay."""
    try:
        return archives.minute_bars(directory, pd.Timestamp(day, tz="UTC"))
    except ArchiveDataError as error:
        return str(error)[:500]
    except ValueError as error:
        raise ReplayDataError(f"{directory} {day}: {error}") from error


def _minute_month(archives, directory, month):
    """One archive month: its bars and receipt, None where the archive has no monthly file, or the reason its file is
    invalid. A checksum or cache failure stops the replay."""
    try:
        return archives.minute_bars_month(directory, pd.Timestamp(f"{month}-01", tz="UTC"))
    except ArchiveDataError as error:
        return str(error)[:500]
    except ValueError as error:
        raise ReplayDataError(f"{directory} {month}: {error}") from error


class HourlyPrices:
    """Each contract's hourly klines, and the partial hours before delistings, by open time."""

    def __init__(self, *frames):
        frame = pd.concat([item[["symbol", "open_time", "open", "close"]] for item in frames], ignore_index=True)
        self._by_symbol = {symbol: (nanoseconds(group.open_time), group.open.to_numpy(float), group.close.to_numpy(float))
                           for symbol, group in frame.sort_values("open_time").groupby("symbol")}

    def at(self, symbol, stamp):
        times, opens, closes = self._by_symbol.get(symbol, (np.empty(0, dtype=np.int64), (), ()))
        position = np.searchsorted(times, stamp.value)
        if position == len(times) or times[position] != stamp.value:
            raise ReplayDataError(f"No hourly kline opens at the stamp: {symbol} {stamp.isoformat()}")
        return float(opens[position]), float(closes[position])


def minute_path(archives, directory, day):
    return archives.cache_dir / "daily" / "klines" / directory / "1m" / f"{directory}-1m-{day}.zip"


def monthly_minute_path(archives, directory, month):
    return archives.cache_dir / "monthly" / "klines" / directory / "1m" / f"{directory}-1m-{month}.zip"


def prefetch(archives, pairs, *, concurrency=16, monthly_threshold=MONTHLY_THRESHOLD, cache=None):
    """Download every listed archive day once, in parallel. Months already cached as monthly files or with at least
    `monthly_threshold` uncached days fetch Binance's monthly 1-minute zip first and fall back to daily zips only when
    the monthly file is absent, invalid or omits a needed day."""
    absent, invalid, receipts = set(), {}, {}
    by_month = defaultdict(set)
    for directory, day in set(pairs):
        by_month[(directory, day[:7])].add(day)

    monthly_targets, daily_targets = [], set()
    for (directory, month), days in sorted(by_month.items()):
        if cache is not None and (directory, month) in cache._monthly:
            cached = cache._monthly[(directory, month)]
            if isinstance(cached, tuple):
                _, _, present_days, receipt = cached
                receipts[receipt["url"]] = receipt["sha256"]
                for day in days - present_days:
                    daily_targets.add((directory, day))
            else:
                for day in days:
                    daily_targets.add((directory, day))
            continue
        uncached = [day for day in days if not minute_path(archives, directory, day).exists()]
        if monthly_minute_path(archives, directory, month).exists() or len(uncached) >= monthly_threshold:
            monthly_targets.append((directory, month, sorted(days)))
        else:
            for day in days:
                daily_targets.add((directory, day))

    def fetch_month(item):
        directory, month, days = item
        return directory, month, days, _minute_month(archives, directory, month)

    def fetch_day(pair):
        return pair, _minute_day(archives, *pair)

    with ThreadPoolExecutor(concurrency) as pool:
        if monthly_targets:
            for directory, month, days, found in pool.map(fetch_month, monthly_targets):
                entry = cache.put_monthly(directory, month, found) if cache is not None else None
                if found is None or isinstance(found, str):
                    for day in days:
                        daily_targets.add((directory, day))
                else:
                    frame, receipt = found
                    receipts[receipt["url"]] = receipt["sha256"]
                    present_days = entry[2] if entry is not None else _present_days(frame)
                    for day in days:
                        if day not in present_days:
                            daily_targets.add((directory, day))

        pending_days = []
        for directory, day in sorted(daily_targets):
            if cache is not None and (directory, day) in cache._daily:
                cached = cache._daily[(directory, day)]
                if cached is None:
                    absent.add((directory, day))
                elif isinstance(cached, str):
                    invalid[f"{directory} {day}"] = cached
                else:
                    receipts[cached[2]["url"]] = cached[2]["sha256"]
                continue
            pending_days.append((directory, day))

        if pending_days:
            for pair, found in pool.map(fetch_day, pending_days):
                if cache is not None:
                    cache.put_daily(*pair, found)
                if found is None:
                    absent.add(pair)
                elif isinstance(found, str):
                    invalid[" ".join(pair)] = found
                else:
                    receipts[found[1]["url"]] = found[1]["sha256"]
    return absent, invalid, receipts


def diagnostics(result, settings, *, funding=None) -> dict:
    """What a run reports and nothing decides (brief, 6.5): price against funding P&L, per-trade edge in bp of stake by
    entry year, and, for a holdout run (`funding` given), P&L by month, coin, funding interval and leg."""
    trades = {trade.id: trade for trade in result.trades}
    pnl = defaultdict(lambda: [0., 0.])
    for piece in result.daily_pnl:
        pnl[piece.trade_id][0] += piece.gross_pnl
        pnl[piece.trade_id][1] += piece.funding_pnl
    fees = defaultdict(float)
    for leg in result.cost_legs:
        fees[leg.trade_id] += leg.notional * settings.base_fee_per_side
    years = defaultdict(lambda: {"trades": 0, "stake": 0., "price": 0., "funding": 0., "fees": 0.})
    for trade_id, trade in trades.items():
        year = years[str(trade.entry_time.astimezone(timezone.utc).year)]
        year["trades"] += 1
        year["stake"] += trade.stake
        year["price"] += pnl[trade_id][0]
        year["funding"] += pnl[trade_id][1]
        year["fees"] += fees[trade_id]
    for year in years.values():
        year["gross_bp_of_stake"] = 1e4 * (year["price"] + year["funding"]) / year["stake"] if year["stake"] else None
        year["net_bp_of_stake"] = (1e4 * (year["price"] + year["funding"] - year["fees"]) / year["stake"]
                                   if year["stake"] else None)
    report = {"price": sum(value[0] for value in pnl.values()), "funding": sum(value[1] for value in pnl.values()),
              "fees": sum(fees.values()), "trades": len(trades), "by_entry_year": dict(sorted(years.items()))}
    if funding is None:
        return report
    intervals = _entry_intervals(trades.values(), funding)
    groups = {"by_month": defaultdict(float), "by_coin": defaultdict(float), "by_interval": defaultdict(float),
              "by_leg": defaultdict(float)}
    for piece in result.daily_pnl:
        groups["by_month"][f"{piece.day:%Y-%m}"] += piece.gross_pnl + piece.funding_pnl
    for leg in result.cost_legs:
        groups["by_month"][f"{leg.time.astimezone(timezone.utc):%Y-%m}"] -= leg.notional * settings.base_fee_per_side
    for trade_id, trade in trades.items():
        net = pnl[trade_id][0] + pnl[trade_id][1] - fees[trade_id]
        groups["by_coin"][trade.symbol] += net
        groups["by_interval"][intervals.get(trade_id, "unknown")] += net
        groups["by_leg"]["long" if trade.side == 1 else "short"] += net
    return report | {name: dict(sorted(values.items())) for name, values in groups.items()}


def _moments(series: pd.Series) -> dict:
    """Population skewness and kurtosis matching statistics._sharpe_columns (normal kurtosis = 3)."""
    values = np.asarray(series, dtype=float)
    centered = values - values.mean()
    scale = float(np.sqrt(np.mean(centered * centered)))
    if not np.isfinite(scale) or scale <= 0:
        return {"skewness": None, "kurtosis": None}
    standardized = centered / scale
    return {"skewness": float(np.mean(standardized ** 3)), "kurtosis": float(np.mean(standardized ** 4))}


def search_stats(inputs, references, trial_count, *, settings) -> dict:
    """Alpha and raw Sharpe statistics, moments, exposures and gate numbers for a search run (brief, 8 and 15.5)."""
    report = {"total_return": float(inputs.daily_returns.sum()),
              "stressed_return": float(inputs.stressed_returns.sum()),
              "numbers": evaluate_holdout(inputs, settings=settings).numbers}
    try:
        raw = sharpe_statistics(inputs.daily_returns, 1, settings=settings)
        report["raw"] = {"annual_sharpe": raw.annual_sharpe, "daily_sharpe": raw.daily_sharpe,
                         "effective_sample": raw.effective_sample, "standard_error": raw.standard_error,
                         **_moments(inputs.daily_returns)}
    except ValueError:
        report["raw"] = None
    try:
        fit = fit_alpha(inputs.daily_returns, references, settings=settings)
        measured = sharpe_statistics(fit.alpha, trial_count, settings=settings)
        report["alpha"] = {"annual_sharpe": measured.annual_sharpe, "daily_sharpe": measured.daily_sharpe,
                           "effective_sample": measured.effective_sample, "luck_sharpe": measured.luck_sharpe,
                           "dsr": measured.dsr, "standard_error": measured.standard_error, **_moments(fit.alpha),
                           "exposures": {name: float(value) for name, value in fit.exposures.items()},
                           "dropped_factors": list(fit.dropped_factors)}
    except (ValueError, np.linalg.LinAlgError):
        report["alpha"] = None
    return report


def _entry_intervals(trades, funding):
    """Each trade's funding interval at entry: the interval its contract's last settlement at or before entry recorded."""
    by_symbol = {symbol: (nanoseconds(group.settlement_time), group.interval_hours.to_numpy())
                 for symbol, group in funding.sort_values("settlement_time").groupby("symbol")}
    found = {}
    for trade in trades:
        times, hours = by_symbol.get(trade.symbol, (np.empty(0, dtype=np.int64), ()))
        position = np.searchsorted(times, trade.entry_time.value, "right") - 1
        if position >= 0:
            found[trade.id] = f"{int(hours[position])}h"
    return found


def outcome(search, holdout) -> str:
    """Brief, 15.5: works clears G1-G9 on the search period and every holdout check; unproven_candidate fails only G1,
    which the operator then judges at the testing bar's door; anything else is dead."""
    if not all(search[f"G{number}"] for number in range(2, 10)) or holdout is None or not all(holdout.values()):
        return "dead"
    return "works" if search["G1"] else "unproven_candidate"


def holdout(request) -> dict:
    """The sealed child: one strategy's run on the holdout at live timing, from the confirmation snapshot with the
    exploration snapshot for warm-up. A `collect` pass returns only the archive days the run reached that its cache
    lacks, or that it lacks none; a `read` runs it once from the cache and returns its checks and the aggregates U1
    authorizes. Either returns the error of a run its own data fails, and a preflight's refusal."""
    exploration = ExplorationData(request["exploration"], expected_sha256=request["exploration_sha256"],
                                  source_root=ROOT, data_code_override=ANALYSIS)
    confirmation = ConfirmationData(request["confirmation"], expected_sha256=request["confirmation_sha256"],
                                    source_root=ROOT, data_code_override=ANALYSIS)
    definition = confirmation.manifest.definition
    spec, symbol = request["spec"], request["symbol"]
    evidence = preflight(confirmation, spec, symbol)
    if not evidence["admitted"]:
        return {"refused": evidence["reasons"]}
    compiled = compile_spec(spec)
    market, inputs, eligible = HoldoutData(exploration, confirmation).strategy_inputs(compiled.spec.timeframe_hours)
    hourly = HourlyPrices(confirmation.holdout("klines"), confirmation.holdout("lifecycle_bars"))
    collecting = request["mode"] == "collect"
    prices = StampPrices(BinanceArchives(request["minutes"]), definition.symbol_map, hourly,
                         fallback_days=request["fallback_days"], cached_only=True, collect=collecting)
    try:
        result = run_strategy(market, compiled, inputs, eligible, start=definition.holdout_start, end=definition.cutoff,
                              settings=definition.settings, symbol=symbol, stamp_price=prices)
    except ReplayDataError:
        raise
    except ValueError as error:
        return {"error": str(error)[:2000]}
    if collecting:
        return {"missing": sorted(prices.missing)} if prices.missing else {"ready": True}
    measured = gate_input(result, pooled=symbol is None, settings=definition.settings)
    checks = evaluate_holdout(measured, settings=definition.settings)
    returns = json.dumps([measured.daily_returns.tolist(), measured.stressed_returns.tolist()]).encode()
    return {"passed": checks.passed, "gates": checks.checks, "numbers": checks.numbers,
            "preflight": {key: value for key, value in evidence.items() if key != "reasons"},
            "fills": {"stamp": prices.fills, "fallback": prices.fallbacks},
            "archive_files": {"read": len(prices.receipts), "fallback_days": len(prices.fallback_days)},
            "receipts_sha256": sha256(canonical_bytes(prices.receipts)).hexdigest(),
            "returns_sha256": sha256(returns).hexdigest(),
            "flags": dict(Counter(flag.split(":")[0] for flag in result.flags)),
            "diagnostics": diagnostics(result, definition.settings, funding=confirmation.holdout("funding"))}


def sealed_child(source_root, readable):
    """Run the holdout child as schwarma-confirm in the sealed verifier's sandbox: no network and no ledger socket."""
    from swarms.trading.confirmation_versions import SEALED_VERIFIER

    def run(request):
        command = ["/usr/bin/systemd-run", *SEALED_VERIFIER, "-p", f"WorkingDirectory={source_root}",
                   *(argument for path in readable for argument in ("-p", f"ReadOnlyPaths={path}")),
                   f"{source_root}/.venv/bin/python", f"{source_root}/scripts/live_timing_replay.py", "holdout"]
        done = subprocess.run(command, input=json.dumps(request).encode(), capture_output=True, check=False)
        if done.returncode:
            raise ReplayDataError(f"The sealed holdout child failed: {done.stderr.decode()[-2000:]}")
        return json.loads(done.stdout)
    return run


class Replay:
    """The driver. `store` is the owner's ledger connection, `archives` the 1-minute archive cache, `child` runs a
    holdout request in the sandbox (in process in tests), `journal` sends one line to the journal chat before what it
    announces runs, `notify` (optional) also sends the final outcome summary to the operator chat, and `on_prefetch`
    hands the archive cache to the child's user after each download."""

    def __init__(self, *, store, exploration, confirmation, archives, child, journal, notify=None,
                 window_id="window-1", commit=None, on_prefetch=lambda: None,
                 now=lambda: datetime.now(timezone.utc), log=lambda text: None):
        self.store, self.exploration, self.confirmation, self.archives = store, exploration, confirmation, archives
        self.child, self.journal, self.notify = child, journal, notify
        self.window_id, self.on_prefetch, self.now = window_id, on_prefetch, now
        self.log, self.commit, self.code_version = log, commit, code_version(ROOT)
        hashes = exploration.data_code_hashes
        self.provenance = {"commit": commit, "code_version": self.code_version, "data_code_override": ANALYSIS,
                           "data_code_sha256": sha256(canonical_bytes(hashes["running"])).hexdigest()}
        self.absent_path = archives.cache_dir / "absent.json"
        self.invalid_path = archives.cache_dir / "invalid.json"
        self.receipts_path = archives.cache_dir / "receipts.json"
        self._campaigns = {}
        self._minute_cache = MinuteCache(archives)

    def run(self) -> dict:
        records = {trial_id: record for name in SETS for trial_id, record in
                   zip(SETS[name]["batch"], self.store.trial_records(list(SETS[name]["batch"])))}
        campaigns = {campaign.id: campaign for campaign in self.store.campaigns(self.window_id)}
        spans = {name: CampaignSpan.of(campaigns[records[SETS[name]["frozen"]].campaign_id]) for name in SETS}
        self._declare_search(records, spans)
        hashes = self.exploration.data_code_hashes
        results = {"analysis": ANALYSIS, "trial_count": TRIAL_COUNT, **self.provenance,
                   "data_code": {"frozen": hashes["frozen"], "running": hashes["running"],
                                 "changed": sorted(path for path, digest in hashes["frozen"].items()
                                                   if hashes["running"].get(path) != digest)},
                   "strategies": {}}
        searched = {}
        for name in SETS:
            searched[name] = self._search(name, records, spans[name])
            frozen = searched[name]["frozen"]
            self.log(f"{name}: search {frozen['status']}, gates {frozen['gates']}, DSR {frozen.get('dsr')}")
        # The sealed child loads both snapshots, so the search data goes first: the host's memory is shared.
        self._campaigns.clear()
        self._minute_cache.clear()
        gc.collect()
        for name, search in searched.items():
            read = None
            if name in ALWAYS_READ or all(search["frozen"]["gates"][f"G{number}"] for number in range(2, 10)):
                read = self._holdout(name, records[SETS[name]["frozen"]])
            if read is not None and "refused" in read:
                verdict = "refused"
            else:
                verdict = outcome(search["frozen"]["gates"], None if read is None else read.get("gates"))
            results["strategies"][name] = {"outcome": verdict, "search": search, "holdout": read}
            self.log(f"{name}: holdout {None if read is None else read.get('gates', read)}, outcome {verdict}")
        results["minutes"] = self._minutes_record()
        summary = ("Live-timing replay ended: " + ", ".join(
            f"{name} {value['outcome']}" for name, value in results["strategies"].items()) + ".")
        self.journal(summary)
        if self.notify is not None:
            self.notify(summary)
        return results

    def _declare_search(self, records, spans):
        backfill = [trial for trial in ASTRAEUS if not self.store.has_trial(trial["id"])]
        trials = [{"id": outside_id(trial_id, "search"), "symbol": records[trial_id].symbol,
                   "period_start": spans[name].start, "period_end": spans[name].end, "declared_at": self.now(),
                   "spec": {"analysis": ANALYSIS, "replays": trial_id, "data": "search", "timing": "live",
                            **self.provenance, "strategy": records[trial_id].spec}}
                  for name in SETS for trial_id in SETS[name]["batch"]
                  if not self.store.has_trial(outside_id(trial_id, "search"))]
        for name, span in spans.items():
            expected = self.store.overlapping_trial_count(span.start, span.end) + len(trials) + len(backfill)
            if expected != TRIAL_COUNT:
                raise RuntimeError(f"The {name} span would count {expected} trials, not the pre-registered "
                                   f"{TRIAL_COUNT}: stop and ask the operator")
        if not trials and not backfill:
            return
        self.journal(f"Live-timing replay at {self.commit}: {len(backfill)} outside trials of Astraeus's sleeve "
                     f"backfilled, {len(trials)} search-period runs declared, trial count {TRIAL_COUNT}.")
        self.store.declare_outside_trials(backfill + trials)
        for name, span in spans.items():
            counted = self.store.overlapping_trial_count(span.start, span.end)
            if counted != TRIAL_COUNT:
                raise RuntimeError(f"The {name} span counts {counted} trials after declaring, not {TRIAL_COUNT}")

    def _search(self, name, records, span):
        key = (span.start, span.end, span.input_sets)
        if key not in self._campaigns:
            self._campaigns.clear()
            self._campaigns[key] = CampaignData(self.exploration, start=span.start, end=span.end,
                                                input_sets=span.input_sets)
        data = self._campaigns[key]
        references = data.references(start=span.start, end=span.end)
        hourly = HourlyPrices(self.exploration.table("klines", start=span.start, end=span.end, symbols=data.symbols),
                              self.exploration.table("lifecycle_bars", start=span.start, end=span.end,
                                                     symbols=data.symbols))
        definition = self.exploration.manifest.definition
        needed = set()
        for number, trial_id in enumerate(SETS[name]["batch"], 1):
            self.log(f"{name}: dry pass {number}/{len(SETS[name]['batch'])} ({trial_id})")
            dry = StampPrices(self.archives, definition.symbol_map, hourly, record=True)
            try:
                self._execute(data, records[trial_id], span, dry)
            except ValueError:
                pass
            needed |= dry.needed
        self._prefetch(needed)
        runs, measured = {}, {}
        live_downloaded = False
        for number, trial_id in enumerate(SETS[name]["batch"], 1):
            self.log(f"{name}: live-timing run {number}/{len(SETS[name]['batch'])} ({trial_id})")
            prices = StampPrices(self.archives, definition.symbol_map, hourly, fallback_days=self._fallback_days(),
                                 cache=self._minute_cache)
            try:
                result = self._execute(data, records[trial_id], span, prices)
            except ValueError as error:
                runs[trial_id] = {"status": "failed", "error": str(error)[:2000]}
                continue
            finally:
                live_downloaded |= prices.downloaded
                self._keep(prices.absent, prices.invalid, prices.receipts)
            measured[trial_id] = gate_input(result, pooled=records[trial_id].symbol is None, settings=data.settings)
            runs[trial_id] = {"status": "completed", "fills": {"stamp": prices.fills, "fallback": prices.fallbacks},
                              "diagnostics": diagnostics(result, data.settings), "flags": list(result.flags),
                              "daily_returns": measured[trial_id].daily_returns.tolist(),
                              "stressed_returns": measured[trial_id].stressed_returns.tolist()}
        if live_downloaded:
            self.on_prefetch()
        batch = [measured[trial_id].daily_returns if trial_id in measured else None for trial_id in SETS[name]["batch"]]
        for trial_id, inputs in measured.items():
            checked = evaluate_gates(inputs, references, TRIAL_COUNT, batch, settings=data.settings)
            runs[trial_id] |= {"gates": checked.checks, "dsr": checked.dsr,
                               "stats": search_stats(inputs, references, TRIAL_COUNT, settings=data.settings)}
        runs = {trial_id: finite(run) for trial_id, run in runs.items()}
        recorded = self.store.outside_results(ANALYSIS)
        for trial_id, run in runs.items():
            if outside_id(trial_id, "search") not in recorded:
                self.store.record_outside_result(
                    outside_id(trial_id, "search"), analysis=ANALYSIS, status=run["status"],
                    record={"replays": trial_id, "set": name, "data": "search", **self.provenance, **run})
        frozen = runs[SETS[name]["frozen"]]
        if frozen["status"] != "completed":
            frozen = frozen | {"gates": {f"G{number}": False for number in range(1, 10)}}
        summary = {trial_id: {key: run[key] for key in ("status", "gates", "dsr", "stats", "fills", "error")
                              if key in run} for trial_id, run in runs.items()}
        return {"frozen": {key: frozen[key] for key in ("status", "gates", "dsr", "stats", "fills", "diagnostics",
                                                        "flags", "error") if key in frozen}, "batch": summary}

    def _execute(self, data, record, span, prices):
        compiled = compile_spec(record.spec)
        market, inputs, eligible = data.strategy_inputs(compiled.spec.timeframe_hours)
        return run_strategy(market, compiled, inputs, eligible, start=span.start, end=span.end, settings=data.settings,
                            symbol=record.symbol, stamp_price=prices)

    def _holdout(self, name, record):
        """One strategy's holdout run. Collecting passes download what it reaches before anything is declared, so a
        refusal or a stop on the way leaves no trial behind; then the run is journaled, declared and read once."""
        definition = self.confirmation.manifest.definition
        trial = outside_id(record.id, "holdout")
        recorded = self.store.outside_results(ANALYSIS)
        if trial in recorded:
            return recorded[trial][1]
        if self.store.has_trial(trial):
            raise RuntimeError(f"The {name}'s holdout run {trial} was declared and has no result, so it may have "
                               f"run: it never runs again, and the operator decides")
        request = {"exploration": str(self.exploration.root), "exploration_sha256": self.exploration.manifest.sha256,
                   "confirmation": str(self.confirmation.root),
                   "confirmation_sha256": self.confirmation.manifest.sha256, "minutes": str(self.archives.cache_dir),
                   "spec": record.spec, "symbol": record.symbol}
        for number in range(1, COLLECTING_PASSES + 1):
            self.log(f"{name}: holdout collecting pass {number}")
            collected = self.child(request | {"mode": "collect", "fallback_days": sorted(self._fallback_days())})
            if "refused" in collected:
                return {"replays": record.id, "set": name, "data": "holdout", "refused": collected["refused"]}
            if "missing" not in collected:
                break
            self._prefetch(collected["missing"])
        else:
            raise ReplayDataError(f"The {name}'s holdout run still reached new archive days after "
                                  f"{COLLECTING_PASSES} collecting passes")
        self.journal(f"Live-timing replay: the {name}'s holdout run ({record.id}) is declared as {trial} and runs "
                     f"once at {self.commit}.")
        self.store.declare_outside_trials([{
            "id": trial, "symbol": record.symbol, "period_start": definition.holdout_start,
            "period_end": definition.cutoff, "declared_at": self.now(),
            "spec": {"analysis": ANALYSIS, "replays": record.id, "data": "holdout", "timing": "live",
                     **self.provenance, "strategy": record.spec}}])
        read = collected if "error" in collected else self.child(
            request | {"mode": "read", "fallback_days": sorted(self._fallback_days())})
        status = "completed" if "gates" in read else "failed"
        read = finite({"replays": record.id, "set": name, "data": "holdout", **self.provenance, **read})
        self.store.record_outside_result(trial, analysis=ANALYSIS, status=status, record=read)
        return read

    def _prefetch(self, pairs):
        pairs = {tuple(pair) for pair in pairs} - self._fallback_days()
        self.log(f"prefetching up to {len(pairs)} archive days")
        absent, invalid, receipts = prefetch(self.archives, pairs, cache=self._minute_cache)
        self.log(f"archive files: {len(receipts)} read, {len(absent)} absent days, {len(invalid)} invalid days")
        self._keep(absent, invalid, receipts)
        self.on_prefetch()

    def _keep(self, absent, invalid, receipts):
        """Merge what a download or a run found into the cache's records of absent days, invalid days and receipts."""
        if absent:
            known = json.loads(self.absent_path.read_text()) if self.absent_path.exists() else []
            self.absent_path.write_text(json.dumps(sorted({tuple(pair) for pair in known} | set(absent))))
        for path, values in ((self.invalid_path, invalid), (self.receipts_path, receipts)):
            if values:
                known = json.loads(path.read_text()) if path.exists() else {}
                path.write_text(json.dumps(known | values, sort_keys=True))

    def _fallback_days(self):
        """The archive days priced at the hourly close: absent from the archive or with an invalid file."""
        absent = json.loads(self.absent_path.read_text()) if self.absent_path.exists() else []
        invalid = json.loads(self.invalid_path.read_text()) if self.invalid_path.exists() else {}
        return {tuple(pair) for pair in absent} | {tuple(key.split(" ")) for key in invalid}

    def _minutes_record(self):
        receipts = self.receipts_path.read_bytes() if self.receipts_path.exists() else b"{}"
        parsed = json.loads(receipts)
        invalid = json.loads(self.invalid_path.read_text()) if self.invalid_path.exists() else {}
        absent = json.loads(self.absent_path.read_text()) if self.absent_path.exists() else []
        return {"archive_files": len(parsed),
                "monthly_files": sum("/monthly/klines/" in url for url in parsed),
                "daily_files": sum("/daily/klines/" in url for url in parsed),
                "absent_days": len(absent), "invalid_days": len(invalid),
                "receipts_sha256": sha256(receipts).hexdigest()}


def _read_env(environment_file) -> dict[str, str]:
    values = {}
    for line in Path(environment_file).read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key.strip()] = value
    return values


def telegram_chats(environment_file):
    """Senders for the journal chat and (when configured and distinct) the operator chat, stopping if Telegram refuses."""
    from operator_bot.bot_api import BotApi

    values = _read_env(environment_file)
    api = BotApi(values["TELEGRAM_BOT_TOKEN"])
    journal_chat = values["TELEGRAM_JOURNAL_CHAT_ID"]
    operator_chat = values.get("TELEGRAM_OPERATOR_CHAT_ID")
    journal = lambda text: api.send_message(journal_chat, text, html=False)
    operator = (lambda text: api.send_message(operator_chat, text, html=False)) if (
        operator_chat and operator_chat != journal_chat) else None
    return journal, operator


def telegram_journal(environment_file):
    """Send each line to the journal chat with the operator bot's token, and stop the replay if Telegram refuses it."""
    return telegram_chats(environment_file)[0]


def _log(text):
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {text}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("holdout", help="the sealed child: a request on stdin, its result on stdout")
    driver = commands.add_parser("run", help="the driver, as root on the host")
    driver.add_argument("--config", type=Path, required=True)
    options = parser.parse_args()
    if options.command == "holdout":
        print(json.dumps(finite(holdout(json.load(sys.stdin))), allow_nan=False))
        return
    from swarms.trading.store import Store

    git = ["git", "-C", str(ROOT)]
    if subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("The replay checkout has changes git doesn't know: run it from a clean checkout of a pushed commit")
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    config = json.loads(options.config.read_text())
    exploration = ExplorationData(config["exploration"], expected_sha256=config["exploration_sha256"],
                                  source_root=ROOT, data_code_override=ANALYSIS)
    confirmation = ConfirmationData(config["confirmation"], expected_sha256=config["confirmation_sha256"],
                                    source_root=ROOT, data_code_override=ANALYSIS)
    minutes = Path(config["minutes"])
    journal, notify = telegram_chats(config["bot_environment"])
    store = Store.postgres(config["ledger"])
    try:
        replay = Replay(store=store, exploration=exploration, confirmation=confirmation,
                        archives=BinanceArchives(minutes), log=_log,
                        child=sealed_child(ROOT, [config["storage_root"], str(minutes)]),
                        journal=journal, notify=notify, commit=commit,
                        on_prefetch=lambda: subprocess.run(["chown", "-R", "schwarma-confirm:schwarma-confirm",
                                                            str(minutes)], check=True))
        results = replay.run()
    finally:
        store.close()
    Path(config["results"]).write_text(
        json.dumps(finite(results), indent=2, sort_keys=True, default=str, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
