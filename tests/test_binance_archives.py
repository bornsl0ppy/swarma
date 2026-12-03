import hashlib
import http.server
import io
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
import urllib.error
import zipfile
import zlib

import numpy as np
import pandas as pd
import pytest

from swarms.trading.binance_archives import ArchiveDataError, BinanceArchives, RetryingHttp


SETTINGS = SimpleNamespace(funding_delay_minutes=5, bar_delay_seconds=0, metrics_delay_seconds=300)
START = pd.Timestamp("2024-01-01T00:00:00Z")
FIXTURES = Path(__file__).parent / "fixtures" / "binance_archives"
HEADER = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"


def zipped(rows, header=HEADER):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        member = zipfile.ZipInfo("source.csv", date_time=(2024, 1, 1, 0, 0, 0))
        archive.writestr(member, header + "\n" + "\n".join(rows) + "\n", compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def bars(count=24):
    return [f"{time.value // 1_000_000},10,12,9,11,100,{(time + pd.Timedelta(hours=1)).value // 1_000_000 - 1},1100,5,60,660,0"
            for time in pd.date_range(START, periods=count, freq="h")]


def serve(payload, requests=None):
    def get(url, timeout):
        if requests is not None:
            requests.append(url)
        if "/monthly/" in url:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return (hashlib.sha256(payload).hexdigest() + "  source.zip").encode() if url.endswith(".CHECKSUM") else payload
    return get


def test_read_all_kline_fields_with_exclusive_close_and_cached_provenance(tmp_path):
    requests = []
    source = BinanceArchives(tmp_path, http_get=serve(zipped(bars()), requests))
    result = source.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert len(result) == 24
    assert result.symbol.eq("BTCUSDT").all()
    assert result.close_time.iloc[0] == START + pd.Timedelta(hours=1)
    assert result.close_time.iloc[-1] == START + pd.Timedelta(days=1)
    assert result.available_at.equals(result.close_time)
    assert result.iloc[0][["open", "high", "low", "close", "volume", "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]].tolist() == [10, 12, 9, 11, 100, 1100, 5, 60, 660, 0]
    assert result.attrs["archives"][0]["sha256"] == hashlib.sha256(zipped(bars())).hexdigest()
    assert result.attrs["archives"][0]["url"].endswith("BTCUSDT-1h-2024-01-01.zip")
    requests.clear()
    pd.testing.assert_frame_equal(source.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS), result)
    assert not requests


@pytest.mark.parametrize("defect", ["missing", "duplicate", "fractional_time", "wrong_close", "bad_ohlc", "nan", "negative_volume",
                                    "fractional_count", "high_below_close", "low_above_open", "zero_low", "negative_taker"])
@pytest.mark.parametrize("cached", [False, True])
def test_corrupt_kline_sources_fail_equally_fresh_and_cached(tmp_path, defect, cached):
    rows = bars()
    fields = rows[4].split(",")
    if defect == "missing":
        rows.pop(4)
    elif defect == "duplicate":
        rows.append(rows[4])
    else:
        position, value = {"fractional_time": (0, str(START.value / 1_000_000 + .5)),
                           "wrong_close": (6, str(START.value // 1_000_000)),
                           "bad_ohlc": (2, "8"), "nan": (4, "nan"), "negative_volume": (5, "-1"),
                           "fractional_count": (8, "1.5"), "high_below_close": (2, "10.5"),
                           "low_above_open": (3, "10.5"), "zero_low": (3, "0"), "negative_taker": (9, "-1")}[defect]
        fields[position] = value
        rows[4] = ",".join(fields)
    payload = zipped(rows)
    if cached:
        target = tmp_path / "daily/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip"
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)
        target.with_suffix(".zip.CHECKSUM").write_text(hashlib.sha256(payload).hexdigest() + "  source.zip")
    with pytest.raises(ValueError):
        BinanceArchives(tmp_path, http_get=serve(payload)).read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)


def test_a_taker_buy_above_its_total_sets_that_pair_unknown_keeps_the_prices_and_is_listed(tmp_path):
    rows = bars()
    for row, changes in ((4, {5: "41538.0", 9: "51617.3"}), (7, {10: "1101"})):
        fields = rows[row].split(",")
        for position, value in changes.items():
            fields[position] = value
        rows[row] = ",".join(fields)
    requests = []
    source = BinanceArchives(tmp_path, http_get=serve(zipped(rows), requests))
    frame = source.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    flows = ["volume", "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume"]
    assert frame[["open", "high", "low", "close"]].eq([10, 12, 9, 11]).all().all()
    assert [axis.tolist() for axis in frame[flows].isna().to_numpy().nonzero()] == [[4, 4, 7, 7], [0, 3, 1, 4]]
    assert frame.loc[4, ["quote_volume", "trade_count", "taker_buy_quote_volume"]].tolist() == [1100, 5, 660]
    assert frame.attrs["tolerated"] == ["taker buys above their totals, both set unknown (2): 2024-01-01T04:00:00+00:00 "
                                        "(volume, taker_buy_volume), 2024-01-01T07:00:00+00:00 (quote_volume, taker_buy_quote_volume)"]
    requests.clear()
    cached = source.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    pd.testing.assert_frame_equal(cached, frame)
    assert cached.attrs == frame.attrs and not requests


@pytest.mark.parametrize("kind", ["klines", "markPriceKlines"])
def test_invalid_ohlc_still_fails_for_trades_and_marks_naming_its_bars(tmp_path, kind):
    rows = bars()
    for row, position, value in ((4, 2, "10.5"), (9, 3, "0")):
        fields = rows[row].split(",")
        fields[position] = value
        rows[row] = ",".join(fields)
    with pytest.raises(ArchiveDataError, match=r"bars with invalid OHLC \(2\): 2024-01-01T04:00:00\+00:00, 2024-01-01T09:00:00\+00:00$"):
        BinanceArchives(tmp_path, http_get=serve(zipped(rows))).read("BTCUSDT", kind, START, START + pd.Timedelta(days=1), settings=SETTINGS)


def test_premium_accepts_signed_prices_and_bar_delays_are_explicit(tmp_path):
    rows = [row.replace(",10,12,9,11,", ",-0.1,0.1,-0.2,-0.05,") for row in bars()]
    configured = SimpleNamespace(**(vars(SETTINGS) | {"bar_delay_seconds": 3}))
    result = BinanceArchives(tmp_path, http_get=serve(zipped(rows))).read("BTCUSDT", "premiumIndexKlines", START, START + pd.Timedelta(days=1), settings=configured)
    assert result.close.eq(-.05).all()
    assert result.available_at.eq(result.close_time + pd.Timedelta(seconds=3)).all()


@pytest.mark.parametrize("change", [{"symbol": "../BTCUSDT"}, {"kind": "trades"}, {"interval": "bogus"},
                                    {"start": "2024-01-01"}, {"end": START},
                                    {"end": START + pd.Timedelta(minutes=90)}])
def test_requests_reject_ambiguous_bounds_or_paths_before_io(tmp_path, change):
    requests = []
    arguments = dict(symbol="BTCUSDT", kind="klines", start=START, end=START + pd.Timedelta(days=1), settings=SETTINGS)
    with pytest.raises(ValueError):
        BinanceArchives(tmp_path, http_get=serve(zipped(bars()), requests)).read(**(arguments | change))
    assert not requests


@pytest.mark.parametrize("corruption", ["payload", "checksum", "missing_checksum"])
def test_corrupted_cache_does_not_silently_redownload(tmp_path, corruption):
    payload = zipped(bars())
    requests = []
    source = BinanceArchives(tmp_path, http_get=serve(payload, requests))
    source.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    target = next(tmp_path.rglob("*.zip"))
    if corruption == "payload":
        target.write_bytes(b"corrupt")
    elif corruption == "checksum":
        target.with_suffix(".zip.CHECKSUM").write_bytes(b"")
    else:
        target.with_suffix(".zip.CHECKSUM").unlink()
    requests.clear()
    with pytest.raises(ValueError, match="checksum") as raised:
        source.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert not requests
    assert not isinstance(raised.value, ArchiveDataError)


def funding_payload(hours=(0, 8, 12, 13, 14), intervals=(8, 8, 4, 1, 1)):
    return zipped([f"{(START + pd.Timedelta(hours=hour)).value // 1_000_000},{interval},0.0001" for hour, interval in zip(hours, intervals)],
                  "calc_time,funding_interval_hours,last_funding_rate")


def serve_any(payload):
    return lambda url, timeout: (hashlib.sha256(payload).hexdigest() + "  source.zip").encode() if url.endswith(".CHECKSUM") else payload


def test_funding_preserves_recorded_intervals_and_strict_feature_publication(tmp_path):
    source = BinanceArchives(tmp_path, http_get=serve_any(funding_payload()))
    frame = source.read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=14, nanoseconds=1), settings=SETTINGS)
    assert frame.columns.tolist() == ["symbol", "settlement_time", "available_at", "rate", "interval_hours"]
    assert frame.interval_hours.tolist() == [8, 8, 4, 1, 1]
    assert frame.available_at.eq(frame.settlement_time + pd.Timedelta(minutes=5, nanoseconds=1)).all()
    assert frame.attrs["archives"][0]["url"].endswith("monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip")
    assert frame.attrs["archives"][0]["start"] == "2024-01-01T00:00:00+00:00"
    assert frame.attrs["archives"][0]["end"] == "2024-02-01T00:00:00+00:00"
    prefix = source.read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=9), settings=SETTINGS)
    pd.testing.assert_frame_equal(prefix, frame.iloc[:2].reset_index(drop=True))


@pytest.mark.parametrize("hours,intervals", [((16,), (8,)), ((0, 8, 8), (8, 8, 8)), ((0, 8), (8, 8)), ((0, 8, 16), (8, 0, 8))])
def test_funding_missing_or_duplicate_settlements_fail(tmp_path, hours, intervals):
    with pytest.raises(ValueError):
        BinanceArchives(tmp_path, http_get=serve_any(funding_payload(hours, intervals))).read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=24), settings=SETTINGS)


def test_funding_gaps_up_to_a_day_book_only_the_recorded_settlements_and_are_listed(tmp_path):
    source = BinanceArchives(tmp_path, http_get=serve_any(funding_payload((0, 8, 10, 34), (8, 8, 1, 1))))
    frame = source.read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=35), settings=SETTINGS)
    assert frame.settlement_time.tolist() == [START + pd.Timedelta(hours=hour) for hour in (0, 8, 10, 34)]
    assert frame.attrs["tolerated"] == ["gaps longer than the recorded interval (2): 2024-01-01T08:00:00+00:00 to "
                                        "2024-01-01T10:00:00+00:00 (1h recorded), 2024-01-01T10:00:00+00:00 to "
                                        "2024-01-02T10:00:00+00:00 (1h recorded)"]
    assert source.read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=9), settings=SETTINGS).attrs["tolerated"] == []


@pytest.mark.parametrize("hours,listed", [((0, 4, 8), False), ((2, 6, 8), True), ((4, 8), True), ((5, 8), None)])
def test_a_first_settlement_up_to_one_recorded_interval_after_the_read_start_is_listed_and_a_later_one_fails(tmp_path, hours, listed):
    source = BinanceArchives(tmp_path, http_get=serve_any(funding_payload(hours, (4,) * len(hours))))
    arguments = dict(symbol="BTCUSDT", kind="fundingRate", start=START, end=START + pd.Timedelta(hours=9), settings=SETTINGS)
    if listed is None:
        with pytest.raises(ArchiveDataError, match="first settlement 2024-01-01T05:00:00\\+00:00 is more than its 4h interval"):
            source.read(**arguments)
        return
    frame = source.read(**arguments)
    assert frame.settlement_time.tolist() == [START + pd.Timedelta(hours=hour) for hour in hours]
    first = START + pd.Timedelta(hours=hours[0])
    assert frame.attrs["tolerated"] == ([f"first settlement {first.isoformat()} is {hours[0]}h after the read start "
                                         "2024-01-01T00:00:00+00:00, within its 4h interval; no funding before it"] if listed else [])


@pytest.mark.parametrize("hours,intervals,start,end,finding", [
    ((0, 8, 40), (8, 8, 8), 0, 41,
     "gaps over 24h (1): 2024-01-01T08:00:00+00:00 to 2024-01-02T16:00:00+00:00 (8h recorded)"),
    ((16,), (8,), 0, 24,
     "first settlement 2024-01-01T16:00:00+00:00 is more than its 8h interval after the read start 2024-01-01T00:00:00+00:00"),
    ((0, 8), (8, 8), 0, 24,
     "last settlement 2024-01-01T08:00:00+00:00 is earlier than 2024-01-01T16:00:00+00:00 under its 8h interval"),
    ((0, 8), (8, 8), 9, 20,
     "no funding settlements in range, the next due at 2024-01-01T16:00:00+00:00 after 2024-01-01T08:00:00+00:00 (8h)"),
    ((0, 8, 8), (8, 8, 8), 0, 9,
     "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip: "
     "duplicate settlements (1): 2024-01-01T08:00:00+00:00")])
def test_funding_errors_name_the_settlements_that_break_the_recorded_schedule(tmp_path, hours, intervals, start, end, finding):
    start, end = START + pd.Timedelta(hours=start), START + pd.Timedelta(hours=end)
    with pytest.raises(ArchiveDataError) as raised:
        BinanceArchives(tmp_path, http_get=serve_any(funding_payload(hours, intervals))).read(
            "BTCUSDT", "fundingRate", start, end, settings=SETTINGS)
    assert str(raised.value) == f"BTCUSDT fundingRate [{start.isoformat()}, {end.isoformat()}): {finding}"


def test_funding_errors_name_absent_months_and_settlements_repeated_across_months(tmp_path):
    terminal = pd.Timestamp("2024-03-01T00:00Z")

    def get(url, timeout):
        if "2024-01.zip" in url:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        hours = (1439, 1440) if "2024-02.zip" in url else (1440,)
        return serve_any(funding_payload(hours, (1,) * len(hours)))(url, timeout)
    with pytest.raises(ArchiveDataError) as raised:
        BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", "fundingRate", START, terminal, terminal_time=terminal, settings=SETTINGS)
    assert str(raised.value) == ("BTCUSDT fundingRate [2024-01-01T00:00:00+00:00, 2024-03-01T00:00:00+00:00]: "
                                 "absent monthly files (1): 2024-01; duplicate settlements (1): 2024-03-01T00:00:00+00:00")


def test_interval_extension_keeps_recorded_new_schedule(tmp_path):
    source = BinanceArchives(tmp_path, http_get=serve_any(funding_payload((0, 1, 8), (1, 1, 8))))
    result = source.read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=9), settings=SETTINGS)
    assert result.interval_hours.tolist() == [1, 1, 8]


@pytest.mark.parametrize("terminal_present", [False, True])
def test_terminal_funding_is_optional_without_weakening_earlier_coverage(tmp_path, terminal_present):
    terminal = START + pd.Timedelta(hours=3)
    hours = (0, 1, 2, 3) if terminal_present else (0, 1, 2)
    reader = BinanceArchives(tmp_path, http_get=serve_any(funding_payload(hours, (1,) * len(hours))))
    result = reader.read("BTCUSDT", "fundingRate", START, terminal, terminal_time=terminal, settings=SETTINGS)
    assert result.settlement_time.tolist() == [START + pd.Timedelta(hours=hour) for hour in hours]
    assert result.available_at.eq(result.settlement_time + pd.Timedelta(minutes=5, nanoseconds=1)).all()
    assert len(reader.read("BTCUSDT", "fundingRate", START, terminal, settings=SETTINGS)) == 3


def test_terminal_boundary_does_not_excuse_an_earlier_missing_funding_row(tmp_path):
    terminal = START + pd.Timedelta(hours=27)
    reader = BinanceArchives(tmp_path, http_get=serve_any(funding_payload((0, 26), (1, 1))))
    with pytest.raises(ValueError, match=r"gaps over 24h \(1\)"):
        reader.read("BTCUSDT", "fundingRate", START, terminal, terminal_time=terminal, settings=SETTINGS)


@pytest.mark.parametrize("kind,terminal", [("klines", START + pd.Timedelta(days=1)),
                                          ("fundingRate", START + pd.Timedelta(hours=1)),
                                          ("fundingRate", "2024-01-02"), ("fundingRate", pd.NaT)])
def test_invalid_terminal_funding_boundaries_reject_before_io(tmp_path, kind, terminal):
    requests = []
    reader = BinanceArchives(tmp_path, http_get=serve(zipped(bars()), requests))
    with pytest.raises(ValueError):
        reader.read("BTCUSDT", kind, START, START + pd.Timedelta(days=1), terminal_time=terminal, settings=SETTINGS)
    assert not requests


@pytest.mark.parametrize("terminal_present", [False, True])
def test_terminal_point_probe_returns_only_an_actual_settlement(tmp_path, terminal_present):
    terminal = START + pd.Timedelta(hours=3)
    hours = (0, 1, 2, 3) if terminal_present else (0, 1, 2)
    reader = BinanceArchives(tmp_path, http_get=serve_any(funding_payload(hours, (1,) * len(hours))))
    result = reader.read("BTCUSDT", "fundingRate", terminal, terminal, terminal_time=terminal, settings=SETTINGS)
    assert result.settlement_time.tolist() == ([terminal] if terminal_present else [])
    assert result.columns.tolist() == ["symbol", "settlement_time", "available_at", "rate", "interval_hours"]


@pytest.mark.parametrize("terminal_archive", [False, True])
@pytest.mark.parametrize("point_probe", [False, True])
def test_month_boundary_terminal_archive_is_optional(tmp_path, terminal_archive, point_probe):
    terminal = pd.Timestamp("2024-02-01T00:00Z")
    requests = []
    def get(url, timeout):
        requests.append(url)
        if "2024-02.zip" in url:
            if not terminal_archive:
                raise urllib.error.HTTPError(url, 404, "missing", None, None)
            payload = funding_payload((744,), (1,))
        else:
            payload = funding_payload((742, 743), (1, 1))
        return serve_any(payload)(url, timeout)
    start = terminal if point_probe else terminal - pd.Timedelta(hours=2)
    result = BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", "fundingRate", start, terminal, terminal_time=terminal, settings=SETTINGS)
    expected = ([] if point_probe else [terminal - pd.Timedelta(hours=2), terminal - pd.Timedelta(hours=1)])
    if terminal_archive:
        expected.append(terminal)
    assert result.settlement_time.tolist() == expected
    assert any("2024-02.zip" in url for url in requests)


def test_terminal_settlement_duplicated_across_months_fails(tmp_path):
    terminal = pd.Timestamp("2024-02-01T00:00Z")
    def get(url, timeout):
        payload = funding_payload((744,), (1,)) if "2024-02.zip" in url else funding_payload((742, 743, 744), (1, 1, 1))
        return serve_any(payload)(url, timeout)
    with pytest.raises(ValueError, match="duplicate settlements"):
        BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", "fundingRate", terminal - pd.Timedelta(hours=2), terminal, terminal_time=terminal, settings=SETTINGS)


METRIC_HEADER = "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio"
METRIC_FIELDS = ["open_interest", "open_interest_value", "top_trader_account_ratio", "top_trader_position_ratio", "global_account_ratio", "taker_long_short_ratio"]
EPOCH = pd.Timestamp("2020-01-01T00:00Z")


def labelled(day, convention):
    """A complete day's labels: period starts 00:00 .. 23:55 or period ends 00:05 .. next 00:00."""
    first = pd.Timestamp(day).normalize() + pd.Timedelta(minutes=5 if convention == "end" else 0)
    return list(pd.date_range(first, periods=288, freq="5min"))


def metric_rows(labels, convention, symbol="BTCUSDT"):
    """Rows whose open interest is the minute their period ends, so every reading can be checked against the truth."""
    shift = pd.Timedelta(minutes=5 if convention == "start" else 0)
    return [f"{label:%Y-%m-%d %H:%M:%S},{symbol},{(label + shift - EPOCH) // pd.Timedelta(minutes=1)},1000,1.1,1.2,1.3,1.4"
            for label in labels]


def period_ends(open_interest):
    return EPOCH + pd.to_timedelta(open_interest, unit="min")


def serve_metrics(files):
    """files maps an archive day to its rows; every other day is missing from the archive."""
    def get(url, timeout):
        day = url.split("-metrics-")[-1][:10]
        if day not in files:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return serve_any(zipped(files[day], METRIC_HEADER))(url, timeout)
    return get


def read_metrics(tmp_path, files, start, end):
    return BinanceArchives(tmp_path, http_get=serve_metrics(files)).read(
        "BTCUSDT", "metrics", pd.Timestamp(start), pd.Timestamp(end), settings=SETTINGS)


def hourly_market(start, end):
    from swarms.trading.execution import MarketData

    opened = pd.date_range(start, end, freq="h", inclusive="left")
    bars = pd.DataFrame({"symbol": "BTCUSDT", "open_time": opened, "close_time": opened + pd.Timedelta(hours=1),
                         "available_at": opened + pd.Timedelta(hours=1), "open": 100., "high": 101., "low": 99., "close": 100.})
    days = pd.date_range(start, end, freq="D", inclusive="left")
    return MarketData(klines=bars, mark_prices=bars.copy(), funding=pd.DataFrame(),
                      eligibility=pd.DataFrame({"symbol": "BTCUSDT", "day": days, "eligible": True}), metadata={})


def quality(convention, found="labels", rows=288, missing_slots=0, duplicates=0, conflicts=0, off_grid=0):
    return {"convention": convention, "convention_from": found, "file_missing": False, "rows": rows,
            "missing_slots": missing_slots, "duplicates": duplicates, "conflicts": conflicts, "off_grid": off_grid}


ABSENT = {"convention": None, "convention_from": None, "file_missing": True, "rows": 0, "missing_slots": 288,
          "duplicates": 0, "conflicts": 0, "off_grid": 0}


@pytest.mark.parametrize("day", ["2024-01-01", "2026-07-01"])
@pytest.mark.parametrize("convention", ["start", "end"])
def test_each_metrics_file_shows_its_label_convention_at_its_day_boundaries(tmp_path, day, convention):
    days = pd.date_range(pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1), periods=2, freq="D")
    frame = read_metrics(tmp_path, {f"{item:%Y-%m-%d}": metric_rows(labelled(item, convention), convention) for item in days},
                         days[1], days[1] + pd.Timedelta(days=1))
    assert frame.columns.tolist() == ["symbol", "observed_at", "available_at", *METRIC_FIELDS]
    assert frame.observed_at.tolist() == list(pd.date_range(days[1], periods=288, freq="5min"))
    assert period_ends(frame.open_interest).tolist() == frame.observed_at.tolist()
    assert frame.available_at.eq(frame.observed_at + pd.Timedelta(minutes=5)).all()
    assert frame.iloc[0][METRIC_FIELDS[1:]].tolist() == [1000, 1.1, 1.2, 1.3, 1.4]
    assert [receipt["quality"] for receipt in frame.attrs["archives"]] == [quality(convention)] * 2


def test_missing_metric_slots_stay_missing_until_the_staleness_limit_makes_the_last_value_unknown(tmp_path):
    from swarms.trading.protocol_settings import ProtocolSettings
    from swarms.trading.strategy_inputs import hourly_metrics, prepare_inputs

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    gap = (pd.Timestamp("2024-01-01T10:00Z"), pd.Timestamp("2024-01-01T12:00Z"))
    labels = [label for label in labelled(START, "start") if not gap[0] <= label < gap[1]]
    frame = read_metrics(tmp_path, {"2024-01-01": metric_rows(labels, "start")}, START, START + pd.Timedelta(days=1))
    assert frame.observed_at.tolist() == [label + pd.Timedelta(minutes=5) for label in labels[:-1]]
    assert frame.attrs["archives"][0]["quality"] == quality("start", rows=264, missing_slots=24)
    known = prepare_inputs(hourly_market(START, START + pd.Timedelta(days=1)), timeframe_hours=1, settings=settings,
                           metrics=hourly_metrics(frame, settings=settings))[1]["open_interest"].BTCUSDT
    assert known[known.isna()].index.tolist() == [gap[1]]
    latest = known.index - pd.Timedelta(minutes=5)
    expected = latest.where((latest <= gap[0]) | (latest > gap[1]), gap[0])
    assert period_ends(known.dropna()).tolist() == expected[known.notna().to_numpy()].tolist()


def test_exact_duplicate_metric_rows_drop_and_conflicting_rows_keep_the_last_in_file_order(tmp_path):
    rows = metric_rows(labelled(START, "start"), "start")
    rows += [rows[10], rows[10], rows[20].replace(",1.3,", ",9.0,"), rows[40].replace(",1.3,", ",5.0,"), rows[40]]
    rows.insert(0, rows[30].replace(",1.3,", ",7.0,"))
    frame = read_metrics(tmp_path, {"2024-01-01": rows}, START, START + pd.Timedelta(days=1))
    assert frame.observed_at.tolist() == list(pd.date_range(START + pd.Timedelta(minutes=5), periods=287, freq="5min"))
    ratios = frame.set_index("observed_at").global_account_ratio
    assert [ratios[START + pd.Timedelta(minutes=minutes)] for minutes in (55, 105, 155, 205)] == [1.3, 9.0, 1.3, 1.3]
    assert frame.attrs["archives"][0]["quality"] == quality("start", rows=294, duplicates=3, conflicts=3)


def test_rows_out_of_time_order_read_as_their_complete_day(tmp_path):
    rows = metric_rows(labelled(START, "start"), "start")
    shuffled = [rows[index] for index in np.random.default_rng(0).permutation(len(rows))]
    frame = read_metrics(tmp_path, {"2024-01-01": shuffled}, START, START + pd.Timedelta(days=1))
    assert frame.observed_at.tolist() == list(pd.date_range(START + pd.Timedelta(minutes=5), periods=287, freq="5min"))
    assert period_ends(frame.open_interest).tolist() == frame.observed_at.tolist()
    assert frame.attrs["archives"][0]["quality"] == quality("start")


def boundless(day, convention):
    """A day whose labels show neither midnight: its first two and last slots are missing."""
    return labelled(day, convention)[2:-1]


@pytest.mark.parametrize("conventions,expected", [
    (("end", None, None, "start"), [quality("end"), quality("end", "neighbour", 285, 3), quality("start", "neighbour", 285, 3), quality("start")]),
    (("start", None, "end"), [quality("start"), quality("start", "neighbour", 285, 3), quality("end")]),
    (("end", None, "start"), [quality("end"), quality("start", "neighbour", 285, 3), quality("start")]),
    ((None, None), [quality("start", "default", 285, 3)] * 2)])
def test_a_file_without_a_midnight_label_takes_the_nearest_regular_files_convention_or_else_period_starts(tmp_path, conventions, expected):
    days = pd.date_range(START, periods=len(conventions), freq="D")
    files = {}
    for day, own, read_as in zip(days, conventions, [item["convention"] for item in expected]):
        files[f"{day:%Y-%m-%d}"] = metric_rows(labelled(day, own) if own else boundless(day, read_as), read_as)
    frame = read_metrics(tmp_path, files, START + pd.Timedelta(minutes=5), days[-1] + pd.Timedelta(days=1))
    assert [receipt["quality"] for receipt in frame.attrs["archives"]] == expected
    assert period_ends(frame.open_interest).tolist() == frame.observed_at.tolist()


@pytest.mark.parametrize("defect", ["previous_day", "next_day", "both_midnights", "missing_time", "symbol", "negative", "header"])
def test_metrics_reject_rows_outside_their_day_a_wrong_symbol_a_missing_time_or_invalid_values(tmp_path, defect):
    rows = metric_rows(labelled(START, "start"), "start")
    header = METRIC_HEADER
    if defect in ("previous_day", "next_day", "both_midnights"):
        stray = {"previous_day": "2023-12-31 23:55:00", "next_day": "2024-01-02 00:05:00", "both_midnights": "2024-01-02 00:00:00"}[defect]
        rows.append(stray + rows[0][len(stray):])
    elif defect == "missing_time":
        rows[4] = rows[4][rows[4].index(","):]
    elif defect == "symbol":
        rows[4] = rows[4].replace("BTCUSDT", "ETHUSDT")
    elif defect == "negative":
        rows[4] = rows[4].replace(",1.3,", ",-1.3,")
    else:
        header = METRIC_HEADER.replace("count_long_short_ratio", "long_short_ratio")
    reason = {"missing_time": "needs a label", "symbol": "symbol", "negative": "nonnegative",
              "header": "columns"}.get(defect, "within their file's day")
    with pytest.raises(ArchiveDataError, match=reason) as raised:
        BinanceArchives(tmp_path, http_get=serve_any(zipped(rows, header))).read(
            "BTCUSDT", "metrics", START + pd.Timedelta(minutes=5), START + pd.Timedelta(days=1), settings=SETTINGS)
    assert str(raised.value).startswith("BTCUSDT metrics [2024-01-01T00:05:00+00:00, 2024-01-02T00:00:00+00:00): "
                                        "https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip: ")


def test_metrics_rows_off_the_five_minute_grid_drop_as_missing_slots_and_the_rest_of_the_file_stays(tmp_path):
    rows = metric_rows(labelled(START, "start"), "start")
    rows[4] = rows[4].replace("00:20:00", "00:22:00")
    rows.insert(10, rows[11].replace("00:55:00", "00:57:13"))
    frame = read_metrics(tmp_path, {"2024-01-01": rows}, START + pd.Timedelta(minutes=5), START + pd.Timedelta(days=1))
    slots = pd.date_range(START + pd.Timedelta(minutes=5), periods=287, freq="5min")
    assert frame.observed_at.tolist() == list(slots.drop(START + pd.Timedelta(minutes=25)))
    assert period_ends(frame.open_interest).tolist() == frame.observed_at.tolist()
    assert frame.attrs["archives"][0]["quality"] == quality("start", rows=289, missing_slots=1, off_grid=2)
    assert frame.attrs["tolerated"] == ["files with rows off the five-minute grid (1): 2024-01-01 (2 dropped)"]
    assert read_metrics(tmp_path / "clean", {"2024-01-01": metric_rows(labelled(START, "start"), "start")},
                        START, START + pd.Timedelta(days=1)).attrs["tolerated"] == []


def test_a_final_period_end_stamped_a_second_after_midnight_drops_and_its_file_takes_its_neighbours_convention(tmp_path):
    following = START + pd.Timedelta(days=1)
    rows = metric_rows(labelled(following, "end"), "end")
    rows[-1] = rows[-1].replace("2024-01-03 00:00:00", "2024-01-03 00:00:01")
    frame = read_metrics(tmp_path, {"2024-01-01": metric_rows(labelled(START, "end"), "end"), "2024-01-02": rows},
                         START + pd.Timedelta(minutes=5), following + pd.Timedelta(days=1))
    assert frame.observed_at.tolist() == list(pd.date_range(START + pd.Timedelta(minutes=5), periods=575, freq="5min"))
    assert [receipt["quality"] for receipt in frame.attrs["archives"]] == [
        quality("end"), quality("end", "neighbour", missing_slots=1, off_grid=1)]
    assert frame.attrs["tolerated"] == ["files with rows off the five-minute grid (1): 2024-01-02 (1 dropped)"]


def test_a_day_whose_every_label_is_off_the_grid_reads_as_a_day_of_missing_slots(tmp_path):
    following = START + pd.Timedelta(days=1)
    late = [f"{label + pd.Timedelta(seconds=47):%Y-%m-%d %H:%M:%S}" + row[19:]
            for label, row in zip(labelled(following, "end"), metric_rows(labelled(following, "end"), "end"))]
    frame = read_metrics(tmp_path, {"2024-01-01": metric_rows(labelled(START, "end"), "end"), "2024-01-02": late},
                         START + pd.Timedelta(minutes=5), following + pd.Timedelta(days=1))
    assert frame.observed_at.tolist() == list(pd.date_range(START + pd.Timedelta(minutes=5), periods=288, freq="5min"))
    assert frame[METRIC_FIELDS].dtypes.eq("float64").all()
    assert [receipt["quality"] for receipt in frame.attrs["archives"]] == [
        quality("end"), quality("end", "neighbour", missing_slots=288, off_grid=288)]
    assert frame.attrs["tolerated"] == ["files with rows off the five-minute grid (1): 2024-01-02 (288 dropped)"]


def test_missing_metric_values_stay_unavailable(tmp_path):
    rows = metric_rows(labelled(START, "start"), "start")
    rows[4] = rows[4].replace(",1.3,", ",,")
    frame = read_metrics(tmp_path, {"2024-01-01": rows}, START + pd.Timedelta(minutes=5), START + pd.Timedelta(days=1))
    assert pd.isna(frame.global_account_ratio.iloc[4]) and frame.global_account_ratio.drop(index=4).eq(1.3).all()


@pytest.mark.parametrize("convention", ["start", "end"])
@pytest.mark.parametrize("previous", [True, False])
def test_the_slot_at_a_midnight_start_ends_the_previous_files_last_period_when_that_file_exists(tmp_path, convention, previous):
    days = pd.date_range(START - pd.Timedelta(days=1), periods=2, freq="D")[0 if previous else 1:]
    frame = read_metrics(tmp_path, {f"{day:%Y-%m-%d}": metric_rows(labelled(day, convention), convention) for day in days},
                         START, START + pd.Timedelta(minutes=15))
    assert frame.observed_at.tolist() == list(pd.date_range(START, periods=3, freq="5min"))[0 if previous else 1:]
    assert period_ends(frame.open_interest).tolist() == frame.observed_at.tolist()
    assert len(frame.attrs["archives"]) == len(days)


def test_a_metrics_file_the_archive_lacks_reads_as_a_day_of_missing_slots_until_staleness_makes_values_unknown(tmp_path):
    from swarms.trading.protocol_settings import ProtocolSettings
    from swarms.trading.strategy_inputs import hourly_metrics, prepare_inputs

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    days = pd.date_range(START, periods=3, freq="D")
    frame = read_metrics(tmp_path, {f"{day:%Y-%m-%d}": metric_rows(labelled(day, "start"), "start") for day in days[[0, 2]]},
                         START, START + pd.Timedelta(days=3))
    slots = pd.date_range(START + pd.Timedelta(minutes=5), START + pd.Timedelta(days=3), freq="5min", inclusive="left")
    assert frame.observed_at.tolist() == [slot for slot in slots if not days[1] < slot <= days[2]]
    receipts = frame.attrs["archives"]
    assert [receipt["quality"] for receipt in receipts] == [quality("start"), ABSENT, quality("start")]
    assert receipts[1]["url"].endswith("/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-02.zip") and receipts[1]["sha256"] is None
    assert (receipts[1]["start"], receipts[1]["end"]) == ("2024-01-02T00:00:00+00:00", "2024-01-03T00:00:00+00:00")
    known = prepare_inputs(hourly_market(START, START + pd.Timedelta(days=3)), timeframe_hours=1, settings=settings,
                           metrics=hourly_metrics(frame, settings=settings))[1]["open_interest"].BTCUSDT
    assert known[known.isna()].index.tolist() == list(pd.date_range(days[1] + pd.Timedelta(hours=2), days[2], freq="h"))


@pytest.mark.parametrize("failure", ["server_error", "forbidden", "timeout", "unreachable", "checksum_mismatch",
                                     "checksum_absent", "corrupt_zip"])
def test_only_a_404_reads_as_a_missing_metrics_file_and_every_other_failure_still_fails(tmp_path, failure):
    payloads = {f"{day:%Y-%m-%d}": zipped(metric_rows(labelled(day, "start"), "start"), METRIC_HEADER)
                for day in pd.date_range(START, periods=3, freq="D")}

    def get(url, timeout):
        day = url.split("-metrics-")[-1][:10]
        if day not in payloads:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        payload, checksum = payloads[day], url.endswith(".CHECKSUM")
        if day == "2024-01-02":
            if failure in ("server_error", "forbidden"):
                raise urllib.error.HTTPError(url, 500 if failure == "server_error" else 403, failure, None, None)
            if failure == "timeout":
                raise TimeoutError("timed out")
            if failure == "unreachable":
                raise urllib.error.URLError("connection refused")
            if failure == "checksum_mismatch" and checksum:
                return b"0" * 64 + b"  file.zip"
            if failure == "checksum_absent" and checksum:
                raise urllib.error.HTTPError(url, 404, "missing", None, None)
            if failure == "corrupt_zip":
                payload = b"not a zip archive"
        return serve_any(payload)(url, timeout)
    expected = {"server_error": urllib.error.HTTPError, "forbidden": urllib.error.HTTPError, "timeout": TimeoutError,
                "unreachable": urllib.error.URLError, "checksum_mismatch": ValueError, "checksum_absent": ValueError,
                "corrupt_zip": zipfile.BadZipFile}[failure]
    with pytest.raises(expected) as raised:
        BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", "metrics", START, START + pd.Timedelta(days=3), settings=SETTINGS)
    assert not list(tmp_path.rglob("*2024-01-02*"))
    assert not isinstance(raised.value, ArchiveDataError)


@pytest.mark.parametrize("concurrency", [1, 8])
def test_a_transport_error_wins_over_an_invalid_file_in_the_same_read(tmp_path, concurrency):
    def get(url, timeout):
        day = url.split("-metrics-")[-1][:10]
        if day == "2024-01-03":
            raise urllib.error.URLError("connection reset")
        rows = metric_rows(labelled(pd.Timestamp(day, tz="UTC"), "start"), "start")
        if day == "2024-01-01":
            rows[4] = rows[4].replace("BTCUSDT", "ETHUSDT")
        return serve_any(zipped(rows, METRIC_HEADER))(url, timeout)
    with pytest.raises(urllib.error.URLError):
        BinanceArchives(tmp_path, http_get=get, concurrency=concurrency).read(
            "BTCUSDT", "metrics", START + pd.Timedelta(minutes=5), START + pd.Timedelta(days=3), settings=SETTINGS)


def test_the_real_january_2024_metrics_file_labels_period_starts(tmp_path):
    frame = BinanceArchives(tmp_path, http_get=real_archive_get).read("BTCUSDT", "metrics", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert frame.observed_at.tolist() == list(pd.date_range(START + pd.Timedelta(minutes=5), periods=287, freq="5min"))
    assert [receipt["quality"] for receipt in frame.attrs["archives"]] == [quality("start")]


def test_no_metric_value_is_usable_before_its_period_end_plus_the_publication_buffer(tmp_path):
    from swarms.trading.protocol_settings import ProtocolSettings
    from swarms.trading.strategy_inputs import hourly_metrics, prepare_inputs

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    buffer = pd.Timedelta(seconds=settings.metrics_delay_seconds)
    days = pd.date_range("2024-03-01", periods=8, freq="D", tz="UTC")
    files = {}
    for day, convention, shape in zip(days, ["start", "end", "start", "end", "start", "start", "end", "end"],
                                      ["complete", "complete", "repeated", "gap", "boundless", "shuffled", "boundless", "complete"]):
        labels = boundless(day, convention) if shape == "boundless" else labelled(day, convention)
        if shape == "gap":
            labels = labels[:100] + labels[130:]
        rows = metric_rows(labels, convention)
        if shape == "repeated":
            rows += [rows[50], rows[60].replace(",1.3,", ",8.0,")]
        if shape == "shuffled":
            rows = [rows[index] for index in np.random.default_rng(1).permutation(len(rows))]
        files[f"{day:%Y-%m-%d}"] = rows
    frame = read_metrics(tmp_path, files, days[0], days[-1] + pd.Timedelta(days=1))
    assert [receipt["quality"]["convention"] for receipt in frame.attrs["archives"]] == ["start", "end", "start", "end", "start", "start", "start", "end"]
    assert frame.available_at.ge(period_ends(frame.open_interest) + buffer).all()
    hourly = hourly_metrics(frame, settings=settings)
    for timeframe in (1, 4, 24):
        _, inputs, _ = prepare_inputs(hourly_market(days[0], days[-1] + pd.Timedelta(days=1)), timeframe_hours=timeframe,
                                      settings=settings, metrics=hourly)
        known = inputs["open_interest"].BTCUSDT.dropna()
        assert len(known) and known.index.to_series().ge(period_ends(known) + buffer).all()


@pytest.mark.parametrize("monthly_available", [True, False])
def test_complete_month_uses_monthly_archive_or_all_daily_files(tmp_path, monthly_available):
    requests = []
    def get(url, timeout):
        requests.append(url)
        if "/monthly/" in url:
            if not monthly_available:
                raise urllib.error.HTTPError(url, 404, "missing", None, None)
            payload = zipped(bars(31 * 24))
        else:
            day = pd.Timestamp(url.split("BTCUSDT-1h-")[-1][:10], tz="UTC")
            offset = int((day - START) / pd.Timedelta(days=1)) * 24
            payload = zipped(bars(31 * 24)[offset:offset + 24])
        return serve_any(payload)(url, timeout)
    frame = BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", "klines", START, pd.Timestamp("2024-02-01T00:00Z"), settings=SETTINGS)
    assert len(frame) == 31 * 24
    assert len(frame.attrs["archives"]) == (1 if monthly_available else 31)
    assert requests[0].endswith("monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip")


FEBRUARY = pd.Timestamp("2024-02-01T00:00Z")
JANUARY = pd.date_range(START, FEBRUARY, freq="h", inclusive="left")


def hourly_rows(times, volume=100):
    return [f"{time.value // 1_000_000},10,12,9,11,{volume},{(time + pd.Timedelta(hours=1)).value // 1_000_000 - 1},1100,5,60,660,0"
            for time in times]


def january_site(monthly, daily, requests=None):
    """Serves monthly as the January 2024 file and daily as day -> rows; every other file is absent from the archive."""
    def get(url, timeout):
        if requests is not None:
            requests.append(url)
        period = url.split("-1h-")[-1].removesuffix(".CHECKSUM").removesuffix(".zip")
        rows = monthly if period == "2024-01" else daily.get(period)
        if rows is None:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return serve_any(zipped(rows))(url, timeout)
    return get


@pytest.mark.parametrize("kind", ["klines", "markPriceKlines", "premiumIndexKlines"])
@pytest.mark.parametrize("lacking", [range(24, 48), range(34, 37)])
def test_a_monthly_bar_file_lacking_hours_takes_those_whole_days_from_the_daily_file(tmp_path, kind, lacking):
    monthly = [row for hour, row in enumerate(hourly_rows(JANUARY)) if hour not in lacking]
    requests = []
    frame = BinanceArchives(tmp_path, http_get=january_site(monthly, {"2024-01-02": hourly_rows(JANUARY[24:48], volume=200)}, requests)).read(
        "BTCUSDT", kind, START, FEBRUARY, settings=SETTINGS)
    assert frame.open_time.tolist() == JANUARY.tolist()
    assert frame.volume.tolist() == [200. if 24 <= hour < 48 else 100. for hour in range(len(JANUARY))]
    month, day = frame.attrs["archives"]
    assert month["url"].endswith(f"/monthly/{kind}/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip") and "patches" not in month
    assert day["url"].endswith(f"/daily/{kind}/BTCUSDT/1h/BTCUSDT-1h-2024-01-02.zip") and day["patches"] == month["url"]
    assert (day["start"], day["end"]) == ("2024-01-02T00:00:00+00:00", "2024-01-03T00:00:00+00:00")
    assert sorted({url.split("-1h-")[-1] for url in requests}) == ["2024-01-02.zip", "2024-01-02.zip.CHECKSUM", "2024-01.zip",
                                                                  "2024-01.zip.CHECKSUM"]


def archive_site(lacking=(), absent=(), holes=()):
    """Complete synthetic archives for any symbol, except monthly files without the bars of each (kind, symbol, day) in
    lacking, the files of each (kind, symbol, period) in absent and every file without the bar or settlement of each
    (kind, symbol, time) in holes."""
    def get(url, timeout):
        kind = url.split("/um/")[1].split("/")[1]
        symbol, _, period = url.rsplit("/", 1)[-1].removesuffix(".CHECKSUM").removesuffix(".zip").split("-", 2)
        if (kind, symbol, period) in absent:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        monthly = len(period) == 7
        start = pd.Timestamp(period + ("-01" if monthly else ""), tz="UTC")
        end = start + (pd.DateOffset(months=1) if monthly else pd.Timedelta(days=1))
        lost = [pd.Timestamp(time) for item, name, time in holes if (item, name) == (kind, symbol)]
        if kind == "metrics":
            payload = zipped(metric_rows(labelled(start, "start"), "start", symbol), METRIC_HEADER)
        elif kind == "fundingRate":
            payload = zipped([f"{time.value // 1_000_000},8,0.0001" for time in pd.date_range(start, end, freq="8h", inclusive="left")
                              if time not in lost], "calc_time,funding_interval_hours,last_funding_rate")
        else:
            hours = pd.date_range(start, end, freq="h", inclusive="left")
            gaps = [pd.Timestamp(day, tz="UTC") for item, name, day in lacking if (item, name) == (kind, symbol) and monthly]
            payload = zipped(hourly_rows([hour for hour in hours if hour.normalize() not in gaps and hour not in lost]))
        return serve_any(payload)(url, timeout)
    return get


def listed(times):
    return ", ".join(time.isoformat() for time in times)


@pytest.mark.parametrize("daily,findings", [
    ({}, [f"missing bars (24): {listed(JANUARY[24:44])} and 4 more", "absent daily files (1): 2024-01-02"]),
    ({"2024-01-02": hourly_rows(JANUARY[24:34]) + hourly_rows(JANUARY[37:48])}, [f"missing bars (3): {listed(JANUARY[34:37])}"])])
def test_a_day_missing_from_both_the_monthly_and_the_daily_file_still_fails_naming_its_times(tmp_path, daily, findings):
    monthly = hourly_rows(JANUARY[:24]) + hourly_rows(JANUARY[48:])
    with pytest.raises(ArchiveDataError) as raised:
        BinanceArchives(tmp_path, http_get=january_site(monthly, daily)).read("BTCUSDT", "markPriceKlines", START, FEBRUARY, settings=SETTINGS)
    assert str(raised.value) == ("BTCUSDT markPriceKlines 1h [2024-01-01T00:00:00+00:00, 2024-02-01T00:00:00+00:00): "
                                 + "; ".join(findings))


@pytest.mark.parametrize("daily_published", [True, False])
@pytest.mark.parametrize("kind", ["premiumIndexKlines", "klines", "markPriceKlines"])
def test_premium_bars_the_archive_lacks_stay_missing_and_are_listed_while_prices_still_fail(tmp_path, kind, daily_published):
    hole = [JANUARY[34], JANUARY[100]]
    daily = {f"{time:%Y-%m-%d}": hourly_rows(JANUARY[JANUARY.floor("D") == time.floor("D")].difference(hole)) for time in hole}
    reader = BinanceArchives(tmp_path, http_get=january_site(hourly_rows(JANUARY.difference(hole)), daily if daily_published else {}))
    if kind != "premiumIndexKlines":
        with pytest.raises(ArchiveDataError, match=r"missing bars \(2\)"):
            reader.read("BTCUSDT", kind, START, FEBRUARY, settings=SETTINGS)
        return
    frame = reader.read("BTCUSDT", kind, START, FEBRUARY, settings=SETTINGS)
    assert frame.open_time.tolist() == JANUARY.difference(hole).tolist()
    absent = [] if daily_published else ["absent daily files (2): 2024-01-02, 2024-01-05"]
    assert frame.attrs["tolerated"] == [f"missing bars (2): {listed(hole)}"] + absent
    patched = [receipt.get("patches") is not None for receipt in frame.attrs["archives"]]
    assert patched == ([False, True, True] if daily_published else [False])


def test_a_premium_range_without_any_archive_file_reads_as_every_bar_missing(tmp_path):
    frame = BinanceArchives(tmp_path, http_get=january_site(None, {})).read(
        "BTCUSDT", "premiumIndexKlines", START, START + pd.Timedelta(days=2), settings=SETTINGS)
    assert frame.empty and {"open", "close", "close_time", "available_at"} <= set(frame.columns)
    assert frame.attrs["tolerated"] == [f"missing bars (48): {listed(JANUARY[:48])}", "absent daily files (2): 2024-01-01, 2024-01-02"]


@pytest.mark.parametrize("days,finding", [
    ({"2024-01-01": hourly_rows(JANUARY[:25]), "2024-01-02": hourly_rows(JANUARY[24:48])},
     "duplicate bars (1): 2024-01-02T00:00:00+00:00"),
    ({"2024-01-01": hourly_rows(JANUARY[:6]) + hourly_rows(JANUARY[5:24]), "2024-01-02": hourly_rows(JANUARY[24:48])},
     "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip: "
     "duplicate bars (1): 2024-01-01T05:00:00+00:00")])
def test_duplicate_bars_across_files_or_within_one_are_named_with_their_times(tmp_path, days, finding):
    with pytest.raises(ArchiveDataError) as raised:
        BinanceArchives(tmp_path, http_get=january_site(None, days)).read(
            "BTCUSDT", "klines", START, START + pd.Timedelta(days=2), settings=SETTINGS)
    assert str(raised.value) == f"BTCUSDT klines 1h [2024-01-01T00:00:00+00:00, 2024-01-03T00:00:00+00:00): {finding}"


def test_parallel_downloads_leave_byte_identical_caches_and_results(tmp_path):
    site = archive_site(lacking=[("klines", "BTCUSDT", "2024-01-02")], absent=[("klines", "BTCUSDT", "2024-02")])
    lock, flight = threading.Lock(), {"now": 0, "peak": 0}

    def get(url, timeout):
        with lock:
            flight["now"] += 1
            flight["peak"] = max(flight["peak"], flight["now"])
        try:
            time.sleep(zlib.crc32(url.encode()) % 7 / 1000)
            return site(url, timeout)
        finally:
            with lock:
                flight["now"] -= 1

    reads = [("klines", "2023-12-15", "2024-03-01"), ("fundingRate", "2023-12-01", "2024-03-01"), ("metrics", "2024-01-01", "2024-01-15")]
    outcomes = {}
    for concurrency in (1, 8):
        flight["peak"] = 0
        cache = tmp_path / str(concurrency)
        reader = BinanceArchives(cache, http_get=get, concurrency=concurrency)
        frames = [reader.read("BTCUSDT", kind, pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), settings=SETTINGS)
                  for kind, start, end in reads]
        files = {path.relative_to(cache): (path.stat().st_mode, path.read_bytes() if path.is_file() else None) for path in cache.rglob("*")}
        outcomes[concurrency] = frames, files, flight["peak"]
    (serial, serial_files, serial_peak), (parallel, parallel_files, parallel_peak) = outcomes[1], outcomes[8]
    assert serial_peak == 1 and 1 < parallel_peak <= 8
    assert parallel_files == serial_files and len(serial_files) > 100
    for one, other in zip(serial, parallel):
        pd.testing.assert_frame_equal(one, other)
        assert one.attrs == other.attrs
    assert any(receipt.get("patches") for receipt in parallel[0].attrs["archives"])


def test_window_between_funding_settlements_is_empty_without_invented_rows(tmp_path):
    result = BinanceArchives(tmp_path, http_get=serve_any(funding_payload())).read("BTCUSDT", "fundingRate", START + pd.Timedelta(hours=1), START + pd.Timedelta(hours=2), settings=SETTINGS)
    assert result.empty
    assert result.columns.tolist() == ["symbol", "settlement_time", "available_at", "rate", "interval_hours"]


def test_archive_cache_is_private_through_every_created_directory(tmp_path):
    cache = tmp_path / "archives"
    BinanceArchives(cache, http_get=serve(zipped(bars()))).read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert cache.stat().st_mode & 0o777 == 0o700
    for path in cache.rglob("*"):
        assert path.stat().st_mode & 0o777 == (0o700 if path.is_dir() else 0o600)


def test_cache_symlinks_cannot_redirect_private_data(tmp_path):
    cache = tmp_path / "archives"
    cache.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (cache / "daily").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        BinanceArchives(cache, http_get=serve(zipped(bars()))).read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert not list(outside.iterdir())


def test_archived_symbols_include_delisted_contracts_across_listing_pages(tmp_path):
    requests = []
    def get(url, timeout):
        requests.append(url)
        assert "exchangeInfo" not in url
        if "continuation-token=page2" in url:
            return b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>data/futures/um/daily/klines/LUNAUSDT/</Prefix></CommonPrefixes></ListBucketResult>'
        return b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>true</IsTruncated><NextContinuationToken>page2</NextContinuationToken><CommonPrefixes><Prefix>data/futures/um/daily/klines/BTCUSDT/</Prefix></CommonPrefixes><CommonPrefixes><Prefix>data/futures/um/daily/klines/FTTUSDT/</Prefix></CommonPrefixes></ListBucketResult>'
    assert BinanceArchives(tmp_path, http_get=get).archive_symbols() == ("BTCUSDT", "FTTUSDT", "LUNAUSDT")
    assert len(requests) == 2


def test_unicode_contract_names_use_encoded_urls_without_changing_symbols(tmp_path):
    requests = []
    result = BinanceArchives(tmp_path, http_get=serve(zipped(bars()), requests)).read("币安人生USDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert result.symbol.eq("币安人生USDT").all()
    assert all(url.isascii() for url in requests)
    payload = '<ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>data/futures/um/daily/klines/币安人生USDT/</Prefix></CommonPrefixes></ListBucketResult>'.encode()
    assert BinanceArchives(tmp_path, http_get=lambda url, timeout: payload).archive_symbols() == ("币安人生USDT",)


def real_archive_get(url, timeout):
    provenance = json.loads((FIXTURES / "provenance.json").read_text())
    for source in provenance["sources"]:
        if url in (source["url"], source["url"] + ".CHECKSUM"):
            return (FIXTURES / (source["file"] + (".CHECKSUM" if url.endswith(".CHECKSUM") else ""))).read_bytes()
    raise urllib.error.HTTPError(url, 404, "missing fixture", None, None)


@pytest.mark.parametrize("interval,hours", [("4h", 4), ("1d", 24)])
def test_real_hourly_bars_resample_to_binance_own_archives(tmp_path, interval, hours):
    from swarms.trading.execution import MarketData
    from swarms.trading.protocol_settings import ProtocolSettings
    from swarms.trading.strategy_inputs import prepare_inputs

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    reader = BinanceArchives(tmp_path, http_get=real_archive_get)
    hourly = reader.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=settings)
    official = reader.read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=settings, interval=interval)
    market = MarketData(klines=hourly, mark_prices=hourly.copy(), funding=pd.DataFrame(),
                        eligibility=pd.DataFrame({"symbol": ["BTCUSDT"], "day": [START], "eligible": [True]}), metadata={})
    actual, _, _ = prepare_inputs(market, timeframe_hours=hours, settings=settings)
    columns = ["open_time", "close_time", "open", "high", "low", "close", "volume", "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume"]
    pd.testing.assert_frame_equal(actual.klines[columns], official[columns], check_dtype=False, rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize("kind,rows", [("markPriceKlines", 24), ("premiumIndexKlines", 24), ("fundingRate", 3), ("metrics", 287)])
def test_all_real_exploration_archive_formats_and_checksums(tmp_path, kind, rows):
    frame = BinanceArchives(tmp_path, http_get=real_archive_get).read("BTCUSDT", kind, START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert len(frame) == rows
    assert frame.available_at.notna().all()
    receipts = frame.attrs["archives"]
    assert len(receipts) == 1
    provenance = json.loads((FIXTURES / "provenance.json").read_text())
    expected = next(item for item in provenance["sources"] if item["url"] == receipts[0]["url"])
    assert receipts[0]["sha256"] == expected["sha256"]
    assert receipts[0]["start"] == "2024-01-01T00:00:00+00:00"
    assert receipts[0]["end"] == ("2024-02-01T00:00:00+00:00" if kind == "fundingRate" else "2024-01-02T00:00:00+00:00")


def test_real_funding_month_settles_on_exact_clocks_through_every_settlement_join(tmp_path):
    from swarms.trading.execution import MarketData, run
    from swarms.trading.protocol_settings import ProtocolSettings
    from swarms.trading.strategy_inputs import prepare_inputs
    from swarms.trading.universe import attach_settlement_marks

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    end = pd.Timestamp("2024-02-01T00:00Z")
    funding = BinanceArchives(tmp_path, http_get=real_archive_get).read("BTCUSDT", "fundingRate", START, end, settings=settings)
    assert funding.settlement_time.tolist() == list(pd.date_range(START, end, freq="8h", inclusive="left"))
    assert funding.interval_hours.eq(8).all()
    # Only the archive's clocks and intervals are real; prices and rates are synthetic.
    opened = pd.date_range(START, end, freq="h", inclusive="left")
    prices = 100 + np.arange(len(opened) + 1) * .01
    bars = pd.DataFrame({"symbol": "BTCUSDT", "open_time": opened, "close_time": opened + pd.Timedelta(hours=1),
                         "available_at": opened + pd.Timedelta(hours=1), "open": prices[:-1], "close": prices[1:],
                         "high": prices[1:] + .5, "low": prices[:-1] - .5})
    funding = attach_settlement_marks(funding.assign(rate=.0001), bars)
    assert funding.mark_price.tolist() == bars.set_index("open_time").open.loc[funding.settlement_time].tolist()
    days = pd.date_range(START, end, freq="D", inclusive="left")
    market = MarketData(klines=bars, mark_prices=bars.copy(), funding=funding,
                        eligibility=pd.DataFrame({"symbol": "BTCUSDT", "day": days, "eligible": True}),
                        metadata={"symbols": {"BTCUSDT": {}},
                                  "maintenance_margin_tiers": [{"notional_cap": None, "rate": .005, "cumulative_amount": 0}]})
    premium = bars[["symbol", "open_time", "close_time", "available_at"]].assign(close=.0002)
    _, inputs, _ = prepare_inputs(market, timeframe_hours=1, premium=premium, settings=settings)
    known = inputs["settlement_time_hours"].loc[START + pd.Timedelta(hours=1):]
    assert known.BTCUSDT.mod(8).eq(0).all()
    assert inputs["weighted_premium"].loc[START + pd.Timedelta(hours=1):].BTCUSDT.tolist() == pytest.approx([.0002] * 744)
    late = pd.Timestamp("2024-01-05T00:00Z")
    entry = pd.DataFrame({"symbol": ["BTCUSDT"], "decision_time": [late], "side": [1]})
    result = run(market, entry, start=START.date(), end=end.date(), horizon=24, settings=settings)
    trade, = result.trades
    held = funding[(funding.settlement_time > trade.entry_time) & (funding.settlement_time <= trade.exit_time)]
    expected = -(held.mark_price * held.rate).sum() * trade.stake / trade.entry_price
    assert sum(piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(expected)
    assert len(held) == 3


def test_funding_records_written_a_few_milliseconds_early_or_late_key_on_the_settlement_second(tmp_path):
    times = [START - pd.Timedelta(milliseconds=2), START + pd.Timedelta(hours=8, milliseconds=3)]
    payload = zipped([f"{time.value // 1_000_000},8,0.0001" for time in times], "calc_time,funding_interval_hours,last_funding_rate")
    frame = BinanceArchives(tmp_path, http_get=serve_any(payload)).read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=9), settings=SETTINGS)
    assert frame.settlement_time.tolist() == [START, START + pd.Timedelta(hours=8)]


def test_funding_calc_times_must_be_whole_milliseconds(tmp_path):
    payload = zipped([f"{START.value / 1_000_000 + .5},8,0.0001"], "calc_time,funding_interval_hours,last_funding_rate")
    with pytest.raises(ValueError, match="Funding"):
        BinanceArchives(tmp_path, http_get=serve_any(payload)).read("BTCUSDT", "fundingRate", START, START + pd.Timedelta(hours=1), settings=SETTINGS)


@pytest.mark.parametrize("end_hour,due", [(16, False), (20, True)])
def test_an_empty_funding_window_is_valid_only_before_the_next_recorded_settlement(tmp_path, end_hour, due):
    reader = BinanceArchives(tmp_path, http_get=serve_any(funding_payload((0, 8), (8, 8))))
    arguments = dict(symbol="BTCUSDT", kind="fundingRate", start=START + pd.Timedelta(hours=9),
                     end=START + pd.Timedelta(hours=end_hour), settings=SETTINGS)
    if due:
        with pytest.raises(ValueError, match="no funding settlements in range"):
            reader.read(**arguments)
    else:
        assert reader.read(**arguments).empty


def test_archives_with_more_than_one_member_are_rejected(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("first.csv", HEADER + "\n" + "\n".join(bars()) + "\n")
        archive.writestr("second.csv", HEADER + "\n")
    with pytest.raises(ValueError, match="contents"):
        BinanceArchives(tmp_path, http_get=serve_any(buffer.getvalue())).read("BTCUSDT", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)


@pytest.mark.parametrize("kind", ["klines", "markPriceKlines", "fundingRate"])
def test_prices_and_funding_still_fail_on_a_file_the_archive_lacks(tmp_path, kind):
    def get(url, timeout):
        if "/monthly/" in url or "2024-01-02" in url:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        offset = int((pd.Timestamp(url.split("-1h-")[-1][:10], tz="UTC") - START) / pd.Timedelta(days=1)) * 24
        return serve_any(zipped(bars(72)[offset:offset + 24]))(url, timeout)
    with pytest.raises(ValueError, match=r"absent (daily files \(1\): 2024-01-02|monthly files \(1\): 2024-01)$"):
        BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", kind, START, START + pd.Timedelta(days=3), settings=SETTINGS)


def test_a_terminal_boundary_excuses_only_its_own_missing_month(tmp_path):
    terminal = pd.Timestamp("2024-02-01T00:00Z")

    def get(url, timeout):
        if "2024-01.zip" in url:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return serve_any(funding_payload((744,), (1,)))(url, timeout)
    with pytest.raises(ValueError, match=r"absent monthly files \(1\): 2024-01"):
        BinanceArchives(tmp_path, http_get=get).read("BTCUSDT", "fundingRate", terminal - pd.Timedelta(hours=2), terminal,
                                                     terminal_time=terminal, settings=SETTINGS)


@pytest.mark.parametrize("defect", ["repeated_token", "foreign_prefix"])
def test_symbol_listing_rejects_stuck_pages_and_foreign_prefixes(tmp_path, defect):
    page = (b'<ListBucketResult><IsTruncated>true</IsTruncated><NextContinuationToken>again</NextContinuationToken>'
            b'<CommonPrefixes><Prefix>data/futures/um/daily/klines/BTCUSDT/</Prefix></CommonPrefixes></ListBucketResult>')
    if defect == "foreign_prefix":
        page = (b'<ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>data/spot/daily/klines/BTCUSDT/</Prefix>'
                b'</CommonPrefixes></ListBucketResult>')
    requests = []

    def get(url, timeout):
        requests.append(url)
        assert len(requests) < 5, "listing pagination repeated"
        return page
    with pytest.raises(ValueError, match="pagination|prefix"):
        BinanceArchives(tmp_path, http_get=get).archive_symbols()


def test_only_usdt_contracts_are_listed_or_read(tmp_path):
    page = (b'<ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>data/futures/um/daily/klines/BTCUSDT/</Prefix>'
            b'</CommonPrefixes><CommonPrefixes><Prefix>data/futures/um/daily/klines/BTCBUSD/</Prefix></CommonPrefixes></ListBucketResult>')
    assert BinanceArchives(tmp_path, http_get=lambda url, timeout: page).archive_symbols() == ("BTCUSDT",)
    requests = []
    with pytest.raises(ValueError, match="Unsupported"):
        BinanceArchives(tmp_path, http_get=serve(zipped(bars()), requests)).read("BTCBUSD", "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert not requests


def test_a_contracts_final_day_reads_from_its_settled_directory_while_listings_name_contracts_only(tmp_path):
    from swarms.trading.binance_archives import settled_symbol

    requests = []
    reader = BinanceArchives(tmp_path, http_get=serve(zipped(bars()), requests))
    result = reader.read(settled_symbol("BTCUSDT"), "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    assert result.symbol.eq("BTCUSDTSETTLED").all() and len(result) == 24
    assert requests[0].endswith("/daily/klines/BTCUSDTSETTLED/1h/BTCUSDTSETTLED-1h-2024-01-01.zip")
    for symbol in ("BTCUSDTSETTLEDSETTLED", "SETTLED", "BTCBUSDSETTLED"):
        with pytest.raises(ValueError, match="Unsupported"):
            reader.read(symbol, "klines", START, START + pd.Timedelta(days=1), settings=SETTINGS)
    page = (b'<ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>data/futures/um/daily/klines/BTCUSDT/</Prefix>'
            b'</CommonPrefixes><CommonPrefixes><Prefix>data/futures/um/daily/klines/BTCUSDTSETTLED/</Prefix></CommonPrefixes>'
            b'</ListBucketResult>')
    assert BinanceArchives(tmp_path, http_get=lambda url, timeout: page).archive_symbols() == ("BTCUSDT",)


def test_recorded_funding_intervals_must_be_positive_even_at_a_terminal_point(tmp_path):
    terminal = START + pd.Timedelta(hours=3)
    reader = BinanceArchives(tmp_path, http_get=serve_any(funding_payload((3,), (0,))))
    with pytest.raises(ValueError, match="positive recorded intervals"):
        reader.read("BTCUSDT", "fundingRate", terminal, terminal, terminal_time=terminal, settings=SETTINGS)


class ScriptedHandler(http.server.BaseHTTPRequestHandler):
    """Answers each path with its scripted statuses in turn, repeating the last; "drop" closes the connection unanswered."""
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        with self.server.lock:
            script = self.server.script[self.path]
            status = script.pop(0) if len(script) > 1 else script[0]
            self.server.requests.append(self.path)
        if status == "drop":
            self.close_connection = True
            return
        body = b"payload" if status == 200 else b"refused"
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *arguments):
        pass


@pytest.fixture
def scripted_server():
    servers = []

    def start(script):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ScriptedHandler)
        server.daemon_threads, server.lock, server.script, server.requests = True, threading.Lock(), script, []
        server.url = f"http://127.0.0.1:{server.server_address[1]}"
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        servers.append(server)
        return server
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_downloads_retry_throttling_and_server_errors_with_backoff(scripted_server):
    server = scripted_server({"/a.zip": [429, 503, 200]})
    sleeps = []
    assert RetryingHttp(retries=6, backoff_seconds=2, sleep=sleeps.append).get(f"{server.url}/a.zip", timeout=5) == b"payload"
    assert sleeps == [2, 4] and len(server.requests) == 3


@pytest.mark.parametrize("status,error", [(503, urllib.error.HTTPError), (500, urllib.error.HTTPError), ("drop", ConnectionError)])
def test_server_and_transport_failures_raise_once_retries_run_out(scripted_server, status, error):
    server = scripted_server({"/a.zip": [status]})
    sleeps = []
    with pytest.raises(error):
        RetryingHttp(retries=3, backoff_seconds=1, sleep=sleeps.append).get(f"{server.url}/a.zip", timeout=5)
    assert sleeps == [1, 2, 4] and len(server.requests) == 4


@pytest.mark.parametrize("status", [404, 403])
def test_other_statuses_raise_at_once_so_only_a_404_reads_as_an_absent_file(scripted_server, status):
    server = scripted_server({"/a.zip": [status]})
    sleeps = []
    with pytest.raises(urllib.error.HTTPError) as raised:
        RetryingHttp(sleep=sleeps.append).get(f"{server.url}/a.zip", timeout=5)
    assert raised.value.code == status and not sleeps and len(server.requests) == 1


def test_a_refused_connection_is_retried_with_backoff_then_raised():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sleeps = []
    with pytest.raises(urllib.error.URLError) as raised:
        RetryingHttp(retries=2, backoff_seconds=1, sleep=sleeps.append).get(f"http://127.0.0.1:{port}/a.zip", timeout=5)
    assert isinstance(raised.value.reason, ConnectionRefusedError) and sleeps == [1, 2]


def minutes(missing=()):
    times = [time for number, time in enumerate(pd.date_range(START, periods=1440, freq="min")) if number not in missing]
    return [f"{time.value // 1_000_000},10,12,9,11,100,{(time + pd.Timedelta(minutes=1)).value // 1_000_000 - 1},1100,5,60,660,0"
            for time in times]


def test_minute_bars_keep_a_day_with_its_gaps_and_its_receipt(tmp_path):
    source = BinanceArchives(tmp_path, http_get=serve(zipped(minutes(missing=(61,)))))
    frame, receipt = source.minute_bars("BTCUSDT", START)
    assert len(frame) == 1439
    assert pd.Timestamp("2024-01-01T01:01Z") not in set(frame.open_time)
    assert receipt["url"].endswith("/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01-01.zip")
    assert len(receipt["sha256"]) == 64


def test_minute_bars_of_a_day_the_archive_lacks_are_none(tmp_path):
    def absent(url, timeout):
        raise urllib.error.HTTPError(url, 404, "missing", None, None)

    assert BinanceArchives(tmp_path, http_get=absent).minute_bars("BTCUSDT", START) is None


@pytest.mark.parametrize("symbol,day", [("BTCUSDT", START + pd.Timedelta(hours=1)), ("../BTCUSDT", START),
                                        ("BTCUSDT", pd.Timestamp("2024-01-01"))])
def test_minute_bars_read_one_utc_day_of_a_valid_directory(tmp_path, symbol, day):
    with pytest.raises(ValueError):
        BinanceArchives(tmp_path, http_get=serve(zipped(minutes()))).minute_bars(symbol, day)


def test_minute_bars_month_keeps_a_month_with_its_gaps_and_receipt(tmp_path):
    source = BinanceArchives(tmp_path, http_get=serve_any(zipped(minutes(missing=(61,)))))
    frame, receipt = source.minute_bars_month("BTCUSDT", START)
    assert len(frame) == 1439
    assert pd.Timestamp("2024-01-01T01:01Z") not in set(frame.open_time)
    assert receipt["url"].endswith("/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip")
    assert len(receipt["sha256"]) == 64


def test_minute_bars_month_absent_is_none(tmp_path):
    def absent(url, timeout):
        raise urllib.error.HTTPError(url, 404, "missing", None, None)

    assert BinanceArchives(tmp_path, http_get=absent).minute_bars_month("BTCUSDT", START) is None


@pytest.mark.parametrize("symbol,month", [("BTCUSDT", pd.Timestamp("2024-01-02T00:00Z")),
                                          ("BTCUSDT", START + pd.Timedelta(hours=1)),
                                          ("../BTCUSDT", START), ("BTCUSDT", pd.Timestamp("2024-01-01"))])
def test_minute_bars_month_requires_first_utc_day_of_a_month(tmp_path, symbol, month):
    with pytest.raises(ValueError):
        BinanceArchives(tmp_path, http_get=serve(zipped(minutes()))).minute_bars_month(symbol, month)
