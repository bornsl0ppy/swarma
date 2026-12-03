from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import io
from pathlib import Path
import tempfile
import time
from typing import NamedTuple
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile

import numpy as np
import pandas as pd


_BASE_URL = "https://data.binance.vision/data/futures/um"
_KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                  "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
_FLOWS = ("volume", "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume")
_INTERVALS = {"1m": "1min", "1h": "1h", "4h": "4h", "1d": "1D"}
_METRIC_COLUMNS = {"sum_open_interest": "open_interest", "sum_open_interest_value": "open_interest_value",
                   "count_toptrader_long_short_ratio": "top_trader_account_ratio",
                   "sum_toptrader_long_short_ratio": "top_trader_position_ratio",
                   "count_long_short_ratio": "global_account_ratio",
                   "sum_taker_long_short_vol_ratio": "taker_long_short_ratio"}
_DAY_SLOTS = 288


def _valid_symbol(symbol):
    return (isinstance(symbol, str) and len(symbol) > 4 and symbol.endswith("USDT")
            and all(character.isalnum() or character == "_" for character in symbol))


def settled_symbol(symbol):
    """The directory holding a contract's final day once Binance gave its symbol to a relaunch."""
    return symbol + "SETTLED"


def _valid_directory(symbol):
    return _valid_symbol(symbol) or (isinstance(symbol, str) and symbol.endswith("SETTLED")
                                     and _valid_symbol(symbol.removesuffix("SETTLED")))


class ArchiveDataError(ValueError):
    """Archives that break a reading rule for one symbol and kind over one requested range.

    A window build collects these and fails once at the end; download, checksum and cache errors stop it at once.
    """

    def __init__(self, symbol, kind, interval, start, end, findings, *, closed=False):
        self.symbol, self.kind, self.interval, self.start, self.end = symbol, kind, interval, start, end
        self.findings = tuple(findings)
        scope = f"{symbol} {kind}" + (f" {interval}" if interval else "")
        super().__init__(f"{scope} [{start.isoformat()}, {end.isoformat()}{']' if closed else ')'}: " + "; ".join(self.findings))


class _InvalidArchive(ValueError):
    """A verified archive file whose content breaks a reading rule."""


def _listed(name, values, limit=20):
    """How many values there are and the first `limit` of them in full, or every one without a limit."""
    limit = len(values) if limit is None else limit
    shown = [value.isoformat() if isinstance(value, pd.Timestamp) else value for value in list(values)[:limit]]
    return f"{name} ({len(values)}): {', '.join(shown)}" + (f" and {len(values) - limit} more" if len(values) > limit else "")


class _MetricsFile(NamedTuple):
    day: pd.Timestamp
    rows: pd.DataFrame
    convention: str | None
    quality: dict


def _metric_file(raw, symbol, period):
    """One daily metrics file with one row per label, the last in file order.

    A label at the file's own midnight marks period starts and one at the next midnight period ends. Every other
    label fits both, so a file showing neither midnight takes its convention from its neighbours. Rows labelled off
    the five-minute grid are dropped, which leaves their slots missing.
    """
    if raw.empty or raw.iloc[0].tolist() != ["create_time", "symbol", *_METRIC_COLUMNS]:
        raise ValueError("Unexpected metrics columns")
    raw.columns = raw.iloc[0]
    raw = raw.iloc[1:].reset_index(drop=True).rename(columns=_METRIC_COLUMNS)
    if raw.empty or not raw.symbol.eq(symbol).all():
        raise ValueError("Missing metrics or wrong source symbol")
    labels = pd.to_datetime(raw.create_time, utc=True, errors="raise").astype("datetime64[ns, UTC]")
    if labels.isna().any():
        raise ValueError("Every metrics row needs a label")
    off_grid = labels.ne(labels.dt.floor("5min"))
    day = pd.Timestamp(period, tz="UTC")
    following = day + pd.Timedelta(days=1)
    kept = labels[~off_grid]
    starts, ends = kept.eq(day).any(), kept.eq(following).any()
    if kept.lt(day).any() or kept.gt(following).any() or starts and ends:
        raise ValueError("Metrics labels must lie within their file's day")
    values = raw.loc[~off_grid, list(_METRIC_COLUMNS.values())].apply(pd.to_numeric, errors="raise").astype("float64")
    if np.isinf(values.to_numpy()).any() or values.lt(0).any().any():
        raise ValueError("Metrics require nonnegative finite values or missing observations")
    rows = values.assign(label=kept)
    duplicates = rows.duplicated(keep="last")
    rows = rows[~duplicates]
    conflicts = rows.duplicated("label", keep="last")
    rows = rows[~conflicts].sort_values("label", ignore_index=True)
    quality = {"file_missing": False, "rows": len(raw), "missing_slots": _DAY_SLOTS - len(rows),
               "duplicates": int(duplicates.sum()), "conflicts": int(conflicts.sum()), "off_grid": int(off_grid.sum())}
    return _MetricsFile(day, rows, "start" if starts else "end" if ends else None, quality)


def _missing_metric_file(period):
    """A day whose file the archive lacks: every slot missing and nothing filled."""
    rows = pd.DataFrame({**{column: pd.Series(dtype="float64") for column in _METRIC_COLUMNS.values()},
                         "label": pd.Series(dtype="datetime64[ns, UTC]")})
    quality = {"file_missing": True, "rows": 0, "missing_slots": _DAY_SLOTS, "duplicates": 0, "conflicts": 0, "off_grid": 0}
    return _MetricsFile(pd.Timestamp(period, tz="UTC"), rows, None, quality)


def _metric_observations(files):
    """Rows of daily files at their period ends, with each file's convention and quality.

    A file without a midnight label takes the nearest regular file's convention, or period starts on a tie or when no
    file is regular: a file of period ends read as starts is one period late, never early.
    """
    regular = [(file.day, file.convention) for file in files if file.convention]
    frames, qualities = [], []
    for file in files:
        convention, found = file.convention, "labels"
        if file.quality["file_missing"]:
            found = None
        elif convention is None and regular:
            nearest = min(regular, key=lambda item: (abs(item[0] - file.day), item[1] != "start"))
            convention, found = nearest[1], "neighbour"
        elif convention is None:
            convention, found = "start", "default"
        shift = pd.Timedelta(minutes=5 if convention == "start" else 0)
        frames.append(file.rows.assign(observed_at=file.rows.label + shift).drop(columns="label"))
        qualities.append({"convention": convention, "convention_from": found, **file.quality})
    return pd.concat(frames, ignore_index=True), qualities


def _funding_frame(raw, symbol):
    expected = ["calc_time", "funding_interval_hours", "last_funding_rate"]
    if raw.empty or raw.iloc[0].tolist() != expected:
        raise ValueError("Expected recorded funding timestamps, intervals and rates")
    raw = raw.iloc[1:].reset_index(drop=True)
    raw.columns = expected
    raw = raw.apply(pd.to_numeric, errors="raise")
    if (raw.empty or not np.isfinite(raw.to_numpy()).all() or raw.calc_time.mod(1).ne(0).any()
            or raw.funding_interval_hours.le(0).any()):
        raise ValueError("Funding requires finite rates and positive recorded intervals")
    # Binance records some settlements a few milliseconds late; joins key on the settlement second.
    raw["settlement_time"] = pd.to_datetime(raw.calc_time.astype("int64"), unit="ms", utc=True).dt.round("s").astype("datetime64[ns, UTC]")
    findings = _settlement_order(pd.DatetimeIndex(raw.settlement_time))
    if findings:
        raise ValueError("; ".join(findings))
    raw["symbol"] = symbol
    return raw.rename(columns={"last_funding_rate": "rate", "funding_interval_hours": "interval_hours"}).drop(columns="calc_time")


def _settlement_order(times):
    """Duplicate settlement times, else the settlements out of time order."""
    if times.duplicated().any():
        return [_listed("duplicate settlements", times[times.duplicated()].unique())]
    if not times.is_monotonic_increasing:
        return [_listed("settlements out of time order", times[1:][times[1:] < times[:-1]])]
    return []


def _funding_coverage(frame, start, end, previous):
    """Where recorded settlements leave the range uncovered under their own recorded intervals, then what is tolerated.

    A gap longer than the recorded interval is tolerated up to a day, and a first settlement up to one recorded interval
    after the read start: only the recorded settlements are booked.
    """
    if frame.empty:
        if previous.empty:
            return ["no funding settlements in range"], []
        last = previous.iloc[-1]
        due = last.settlement_time + pd.Timedelta(hours=last.interval_hours)
        return ([] if due >= end else [f"no funding settlements in range, the next due at {due.isoformat()} after "
                                       f"{last.settlement_time.isoformat()} ({last.interval_hours:g}h)"]), []
    findings, tolerated = [], []

    def gaps(mask):
        return [f"{before.isoformat()} to {after.isoformat()} ({recorded:g}h recorded)" for before, after, recorded in
                zip(frame.settlement_time.shift()[mask], frame.settlement_time[mask], frame.interval_hours[mask])]
    gap_hours = frame.settlement_time.diff() / pd.Timedelta(hours=1)
    long_gaps = gap_hours.gt(frame.interval_hours)
    if (long_gaps & gap_hours.gt(24)).any():
        findings.append(_listed("gaps over 24h", gaps(long_gaps & gap_hours.gt(24))))
    if (long_gaps & gap_hours.le(24)).any():
        tolerated.append(_listed("gaps longer than the recorded interval", gaps(long_gaps & gap_hours.le(24)), limit=None))
    first, last = frame.iloc[0], frame.iloc[-1]
    interval = pd.Timedelta(hours=first.interval_hours)
    if first.settlement_time > start + interval:
        findings.append(f"first settlement {first.settlement_time.isoformat()} is more than its {first.interval_hours:g}h "
                        f"interval after the read start {start.isoformat()}")
    elif first.settlement_time > start.ceil(interval):
        late = (first.settlement_time - start) / pd.Timedelta(hours=1)
        tolerated.append(f"first settlement {first.settlement_time.isoformat()} is {late:g}h after the read start "
                         f"{start.isoformat()}, within its {first.interval_hours:g}h interval; no funding before it")
    boundary = (end - pd.Timedelta(nanoseconds=1)).floor(pd.Timedelta(hours=last.interval_hours))
    if last.settlement_time < boundary:
        findings.append(f"last settlement {last.settlement_time.isoformat()} is earlier than {boundary.isoformat()} "
                        f"under its {last.interval_hours:g}h interval")
    return findings, tolerated


def _kline_frame(raw, symbol, kind, interval):
    """Bars with valid OHLC and nonnegative trade flows. A taker buy above its total leaves no way to tell which of
    the two is wrong, so both become unknown."""
    if raw.empty:
        raise ValueError("Empty archive")
    if raw.iloc[0, 0] == "open_time":
        raw = raw.iloc[1:].reset_index(drop=True)
    if len(raw.columns) != len(_KLINE_COLUMNS):
        raise ValueError("Expected all twelve kline columns")
    raw.columns = _KLINE_COLUMNS
    raw = raw.apply(pd.to_numeric, errors="raise")
    if raw.empty or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Klines require finite observations")
    for field in ("open_time", "close_time", "trade_count"):
        if (raw[field] % 1).ne(0).any():
            raise ValueError(f"Kline {field} must be integral")
    raw["open_time"] = pd.to_datetime(raw.open_time.astype("int64"), unit="ms", utc=True).astype("datetime64[ns, UTC]")
    raw["close_time"] = pd.to_datetime(raw.close_time.astype("int64") + 1, unit="ms", utc=True).astype("datetime64[ns, UTC]")
    duration = pd.Timedelta(_INTERVALS[interval])
    times = pd.DatetimeIndex(raw.open_time)
    findings = [_listed(name, times[mask]) for name, mask in (
        ("duplicate bars", times.duplicated()), ("bars off the UTC interval grid", times != times.floor(duration)),
        ("bars closing other than one interval after their open", (raw.close_time - raw.open_time).ne(duration).to_numpy())) if mask.any()]
    if not findings and not times.is_monotonic_increasing:
        findings.append(_listed("bars out of time order", times[1:][times[1:] < times[:-1]]))
    if findings:
        raise ValueError("; ".join(findings))
    prices = raw[["open", "high", "low", "close"]]
    invalid = raw.high.lt(prices.max(axis=1)) | raw.low.gt(prices.min(axis=1))
    if kind != "premiumIndexKlines":
        invalid |= prices.le(0).any(axis=1)
    negative = raw[list(_FLOWS)].lt(0).any(axis=1)
    findings = [_listed(name, times[mask.to_numpy()]) for name, mask in (("bars with invalid OHLC", invalid),
                                                                         ("bars with negative trade flows", negative)) if mask.any()]
    if findings:
        raise ValueError("; ".join(findings))
    for total, bought in (("volume", "taker_buy_volume"), ("quote_volume", "taker_buy_quote_volume")):
        raw.loc[raw[bought].gt(raw[total]), [total, bought]] = np.nan
    raw["symbol"] = symbol
    return raw


def _bar_findings(times, expected):
    """Missing and duplicate bar open times against the requested grid, else the times out of order."""
    missing, duplicates = expected.difference(times), times[times.duplicated()].unique()
    findings = [_listed(name, values) for name, values in (("missing bars", missing), ("duplicate bars", duplicates)) if len(values)]
    if not findings and times.tolist() != expected.tolist():
        findings.append(_listed("bars out of time order", times[1:][times[1:] < times[:-1]]))
    return findings


class RetryingHttp:
    """GETs that retry throttling, server errors and transport failures with backoff, each on a new connection.

    Any other status raises urllib.error.HTTPError at once, so the reader still reads only a 404 as an absent file.
    Kept-alive connections to data.binance.vision measured about a third slower on 2026-10-13.
    """

    def __init__(self, *, retries=6, backoff_seconds=2., sleep=time.sleep):
        self.retries, self.backoff_seconds, self.sleep = retries, backoff_seconds, sleep

    def get(self, url, timeout):
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code != 429 and error.code < 500 or attempt == self.retries:
                    raise
            except (OSError, http.client.HTTPException):
                if attempt == self.retries:
                    raise
            self.sleep(self.backoff_seconds * 2 ** attempt)


class BinanceArchives:
    def __init__(self, cache_dir, http_get=None, *, concurrency=8):
        if concurrency < 1:
            raise ValueError("Downloads need a concurrency of at least one")
        self.cache_dir = Path(cache_dir).absolute()
        self.http_get = http_get or RetryingHttp().get
        self.concurrency = concurrency

    def archive_symbols(self):
        prefix = "data/futures/um/daily/klines/"
        params = {"list-type": "2", "delimiter": "/", "prefix": prefix}
        symbols, tokens = set(), set()
        while True:
            url = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?" + urllib.parse.urlencode(params)
            payload = self._request(url)
            if payload is None:
                raise ValueError("Archive symbol listing is unavailable")
            page = ElementTree.fromstring(payload)
            for item in page.findall("{*}CommonPrefixes/{*}Prefix"):
                value = item.text or ""
                if not value.startswith(prefix):
                    raise ValueError("Unexpected archive listing prefix")
                symbol = value[len(prefix):].rstrip("/")
                if _valid_symbol(symbol):
                    symbols.add(symbol)
            if page.findtext("{*}IsTruncated") == "false":
                return tuple(sorted(symbols))
            token = page.findtext("{*}NextContinuationToken")
            if not token or token in tokens:
                raise ValueError("Archive listing pagination did not advance")
            tokens.add(token)
            params["continuation-token"] = token

    def _request(self, url):
        try:
            return self.http_get(url, timeout=30)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise

    def _write(self, path, payload):
        directories = [self.cache_dir, *(self.cache_dir.joinpath(*path.parent.relative_to(self.cache_dir).parts[:count])
                                       for count in range(1, len(path.parent.relative_to(self.cache_dir).parts) + 1))]
        for directory in directories:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            directory.chmod(0o700)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)
        path.chmod(0o600)

    def _location(self, symbol, kind, period, frequency, interval):
        is_bars = kind not in ("fundingRate", "metrics")
        relative = Path(frequency) / kind / symbol
        if is_bars:
            relative /= interval
        relative /= f"{symbol}-{interval if is_bars else kind}-{period}.zip"
        return self.cache_dir / relative, f"{_BASE_URL}/{urllib.parse.quote(relative.as_posix(), safe='/')}"

    def _archive(self, symbol, kind, period, frequency, interval):
        path, url = self._location(symbol, kind, period, frequency, interval)
        checksum_path = path.with_suffix(".zip.CHECKSUM")
        if any(candidate.is_symlink() for candidate in (path, checksum_path, *path.parents)):
            raise ValueError("Archive cache cannot traverse symlinks")
        if path.exists() != checksum_path.exists():
            raise ValueError(f"Incomplete archive checksum cache: {url}")
        payload = path.read_bytes() if path.exists() else self._request(url)
        if payload is None:
            return None
        checksum = checksum_path.read_bytes() if checksum_path.exists() else self._request(url + ".CHECKSUM")
        digest = hashlib.sha256(payload).hexdigest()
        if checksum is None or not checksum.split() or checksum.split()[0] != digest.encode():
            raise ValueError(f"Archive checksum mismatch: {url}")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            try:
                if len(archive.namelist()) != 1:
                    raise ValueError("Unexpected archive contents")
                raw = pd.read_csv(io.BytesIO(archive.read(archive.namelist()[0])), header=None)
                if kind == "fundingRate":
                    raw = _funding_frame(raw, symbol)
                elif kind == "metrics":
                    raw = _metric_file(raw, symbol, period)
                else:
                    raw = _kline_frame(raw, symbol, kind, interval)
            except ValueError as error:
                raise _InvalidArchive(f"{url}: {error}") from error
        if not path.exists():
            self._write(path, payload)
            self._write(checksum_path, checksum)
        period_start = pd.Timestamp(period, tz="UTC")
        period_end = period_start + (pd.DateOffset(months=1) if frequency == "monthly" else pd.Timedelta(days=1))
        return raw, {"url": url, "sha256": digest, "start": period_start.isoformat(), "end": period_end.isoformat()}

    def read(self, symbol, kind, start, end, *, settings, interval="1h", terminal_time=None):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if (not _valid_directory(symbol)
                or kind not in ("klines", "markPriceKlines", "premiumIndexKlines", "fundingRate", "metrics")
                or interval not in _INTERVALS):
            raise ValueError("Unsupported archive symbol, kind or interval")
        if terminal_time is not None:
            terminal_time = pd.Timestamp(terminal_time)
            if (kind != "fundingRate" or terminal_time.tzinfo is None or pd.isna(terminal_time)
                    or terminal_time != end):
                raise ValueError("A terminal funding boundary must be timezone-aware and equal the end")
        if (start.tzinfo is None or end.tzinfo is None or pd.isna(start) or pd.isna(end)
                or start > end or (start == end and terminal_time is None)):
            raise ValueError("Archive bounds require increasing timezone-aware timestamps")
        start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
        is_bars = kind not in ("fundingRate", "metrics")
        if is_bars:
            duration = pd.Timedelta(_INTERVALS[interval])
            if start != start.floor(duration) or end != end.floor(duration):
                raise ValueError("Archive bounds must align to complete source bars")
        try:
            if kind == "metrics":
                return self._metrics(symbol, start, end, settings)
            if kind == "fundingRate":
                return self._funding(symbol, start, end, settings, terminal_time)
            return self._bars(symbol, kind, interval, start, end, settings)
        except _InvalidArchive as error:
            raise ArchiveDataError(symbol, kind, interval if is_bars else None, start, end, [str(error)],
                                   closed=terminal_time is not None) from error

    def minute_bars(self, symbol, day):
        """One UTC day of an archive directory's 1-minute klines as the archive holds them, gaps included, with the
        file's receipt; None where the archive has no file for the day. The live-timing replay prices fills after
        funding stamps from these, and a missing minute is its own fallback there, never an error."""
        day = pd.Timestamp(day)
        if not _valid_directory(symbol) or day.tzinfo is None or day != day.normalize():
            raise ValueError("Minute bars are read for one UTC day of a valid archive directory")
        period = f"{day.tz_convert('UTC'):%Y-%m-%d}"
        try:
            return self._archive(symbol, "klines", period, "daily", "1m")
        except _InvalidArchive as error:
            raise ArchiveDataError(symbol, "klines", "1m", day, day + pd.Timedelta(days=1), [str(error)]) from error

    def minute_bars_month(self, symbol, month):
        """One UTC calendar month of an archive directory's 1-minute klines as the archive holds them, gaps included,
        with the file's receipt; None where the archive has no monthly file for the month."""
        month = pd.Timestamp(month)
        if not _valid_directory(symbol) or month.tzinfo is None or month != month.normalize() or month.day != 1:
            raise ValueError("Monthly minute bars are read for the first UTC day of a month of a valid archive directory")
        period = f"{month.tz_convert('UTC'):%Y-%m}"
        try:
            return self._archive(symbol, "klines", period, "monthly", "1m")
        except _InvalidArchive as error:
            raise ArchiveDataError(symbol, "klines", "1m", month, month + pd.DateOffset(months=1),
                                   [str(error)]) from error

    def _fetch(self, symbol, kind, interval, frequency, periods):
        """Each period's archive, or None where the archive lacks it, in order, with at most `concurrency` downloads at once.

        Any other download, checksum or cache error cancels the files not yet started and raises; an invalid file raises
        only once every other file is in, so it never hides such an error.
        """
        if not periods:
            return []
        with ThreadPoolExecutor(min(self.concurrency, len(periods))) as pool:
            futures = [pool.submit(self._archive, symbol, kind, period, frequency, interval) for period in periods]
            for future in as_completed(futures):
                error = future.exception()
                if error is not None and not isinstance(error, _InvalidArchive):
                    for pending in futures:
                        pending.cancel()
                    raise error
            return [future.result() for future in futures]

    def _bars(self, symbol, kind, interval, start, end, settings):
        """Monthly files for complete months and daily files for the rest; the merged bars hold every open time once, in order.

        A monthly file the archive lacks falls back to its daily files, and every day a monthly file lacks bars on is taken
        whole from its daily file. Premium-index bars the archive lacks, in both files or with no daily file at all, stay
        missing, and trade flows a file holds inconsistently stay unknown; attrs["tolerated"] lists them.
        """
        months = pd.date_range(start.replace(day=1).normalize(), end, freq="MS", inclusive="left")
        complete = [month for month in months if start <= month and month + pd.DateOffset(months=1) <= end]
        monthly = dict(zip(complete, self._fetch(symbol, kind, interval, "monthly", [f"{month:%Y-%m}" for month in complete])))
        needed_days = {}
        for month in months:
            month_end = month + pd.DateOffset(months=1)
            if monthly.get(month) is None:
                needed_days[month] = pd.date_range(max(start, month).normalize(), min(end, month_end), freq="D", inclusive="left")
            else:
                grid = pd.date_range(month, month_end, freq=_INTERVALS[interval], inclusive="left")
                needed_days[month] = grid.difference(monthly[month][0].open_time).floor("D").unique()
        days = [day for month in months for day in needed_days[month]]
        daily = dict(zip(days, self._fetch(symbol, kind, interval, "daily", [f"{day:%Y-%m-%d}" for day in days])))
        frames, archives, absent = [], [], []
        for month in months:
            rest, receipt = monthly.get(month) or (None, None)
            if receipt is not None:
                archives.append(receipt)
            for day in needed_days[month]:
                if daily[day] is None:
                    absent.append(f"{day:%Y-%m-%d}")
                    continue
                if rest is not None:
                    frames.append(rest[rest.open_time < day])
                    rest = rest[rest.open_time >= day + pd.Timedelta(days=1)]
                frames.append(daily[day][0])
                archives.append(daily[day][1] | ({"patches": receipt["url"]} if receipt is not None else {}))
            if rest is not None:
                frames.append(rest)
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            {column: pd.Series(dtype="datetime64[ns, UTC]" if column.endswith("_time") else "float64") for column in _KLINE_COLUMNS}
        ).assign(symbol=symbol)
        result = result[(result.open_time >= start) & (result.open_time < end)].reset_index(drop=True)
        times = pd.DatetimeIndex(result.open_time)
        expected = pd.date_range(start, end, freq=_INTERVALS[interval], inclusive="left")
        tolerated = []
        missing = expected.difference(times)
        if kind == "premiumIndexKlines":
            tolerated += [_listed(name, values, limit=None) for name, values in (("missing bars", missing), ("absent daily files", absent))
                          if len(values)]
            expected, absent = expected.difference(missing), []
        if absent or times.tolist() != expected.tolist():
            raise ArchiveDataError(symbol, kind, interval, start, end,
                                   _bar_findings(times, expected) + ([_listed("absent daily files", absent)] if absent else []))
        unknown = result[list(_FLOWS)].isna()
        rows = unknown.any(axis=1).to_numpy()
        if rows.any():
            tolerated.append(_listed("taker buys above their totals, both set unknown", [
                f"{time.isoformat()} ({', '.join(unknown.columns[fields])})" for time, fields in zip(times[rows], unknown.to_numpy()[rows])],
                limit=None))
        result["available_at"] = result.close_time + pd.Timedelta(seconds=settings.bar_delay_seconds)
        result.attrs["archives"] = archives
        result.attrs["tolerated"] = tolerated
        return result

    def _funding(self, symbol, start, end, settings, terminal_time):
        """Monthly files only; a terminal month the archive lacks is excused, any other absent month fails."""
        frames, archives, absent = [], [], []
        months = pd.date_range(start.replace(day=1).normalize(), end, freq="MS", inclusive="both" if terminal_time is not None else "left")
        for month, result in zip(months, self._fetch(symbol, "fundingRate", None, "monthly", [f"{month:%Y-%m}" for month in months])):
            if result is not None:
                frames.append(result[0])
                archives.append(result[1])
            elif terminal_time is None or not (month == end or start == end):
                absent.append(f"{month:%Y-%m}")
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({
            "symbol": pd.Series(dtype="str"), "settlement_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "rate": pd.Series(dtype="float64"), "interval_hours": pd.Series(dtype="float64")})
        findings = ([_listed("absent monthly files", absent)] if absent else []) + _settlement_order(pd.DatetimeIndex(result.settlement_time))
        previous = result[result.settlement_time < start]
        terminal = result[result.settlement_time == terminal_time] if terminal_time is not None else None
        result = result[(result.settlement_time >= start) & (result.settlement_time < end)].reset_index(drop=True)
        tolerated = []
        if start < end and not findings:
            findings, tolerated = _funding_coverage(result, start, end, previous)
        if findings:
            raise ArchiveDataError(symbol, "fundingRate", None, start, end, findings, closed=terminal_time is not None)
        if terminal is not None:
            result = pd.concat([result, terminal], ignore_index=True)
        result["available_at"] = result.settlement_time + pd.Timedelta(minutes=settings.funding_delay_minutes, nanoseconds=1)
        result = result[["symbol", "settlement_time", "available_at", "rate", "interval_hours"]]
        result.attrs["archives"] = archives
        result.attrs["tolerated"] = tolerated
        return result

    def _metrics(self, symbol, start, end, settings):
        """Five-minute observations at their period ends; missing slots stay missing and nothing is filled.

        A file holds the periods ending after its own midnight through the next, so a midnight start also reads the
        previous file's last row when the archive has that file. A day whose file the archive lacks, a 404, reads as
        a day of missing slots; any other failure to fetch or verify a file raises. Rows off the five-minute grid are
        dropped and listed in attrs["tolerated"].
        """
        files, receipts = [], []
        days = pd.date_range((start - pd.Timedelta(minutes=5)).normalize(), end, freq="D", inclusive="left")
        for day, result in zip(days, self._fetch(symbol, "metrics", None, "daily", [f"{day:%Y-%m-%d}" for day in days])):
            period = day.strftime("%Y-%m-%d")
            if result is not None:
                files.append(result[0])
                receipts.append(result[1])
            elif day + pd.Timedelta(days=1) > start:
                files.append(_missing_metric_file(period))
                receipts.append({"url": self._location(symbol, "metrics", period, "daily", None)[1], "sha256": None,
                                 "start": day.isoformat(), "end": (day + pd.Timedelta(days=1)).isoformat()})
        observations, qualities = _metric_observations(files)
        result = observations[observations.observed_at.ge(start) & observations.observed_at.lt(end)].assign(symbol=symbol)
        result["available_at"] = result.observed_at + pd.Timedelta(seconds=settings.metrics_delay_seconds)
        result = result[["symbol", "observed_at", "available_at", *_METRIC_COLUMNS.values()]].reset_index(drop=True)
        result.attrs["archives"] = [receipt | {"quality": quality} for receipt, quality in zip(receipts, qualities)]
        shifted = [f"{file.day:%Y-%m-%d} ({file.quality['off_grid']} dropped)" for file in files if file.quality["off_grid"]]
        result.attrs["tolerated"] = [_listed("files with rows off the five-minute grid", shifted, limit=None)] if shifted else []
        return result
