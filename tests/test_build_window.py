import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from swarms.trading.window_manifest import WindowDefinition
from tests.test_window_manifest import data_checkout, definition_data


class ArchiveFixture:
    def __init__(self, drift_per_hour=0., wave=0.):
        self.calls = []
        self.drift_per_hour = drift_per_hour
        self.wave = wave

    def price(self, clock):
        hours = ((clock - pd.Timestamp("2024-01-01T00:00Z")) / pd.Timedelta(hours=1)).to_numpy()
        return 100. + self.drift_per_hour * hours + self.wave * np.sin(hours * 37.)

    def read(self, symbol, kind, start, end, *, settings, interval="1h", terminal_time=None):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        self.calls.append((symbol, kind, start, end, interval))
        if start > end or start == end and terminal_time is None:
            raise ValueError("Archive bounds require increasing timezone-aware timestamps")
        step = pd.Timedelta(interval.replace("m", "min"))
        if kind not in ("fundingRate", "metrics") and (start != start.floor(step) or end != end.floor(step)):
            raise ValueError("Archive bounds must align to complete source bars")
        if kind == "fundingRate":
            clock = pd.date_range(start.ceil("8h"), end, freq="8h", inclusive="both" if terminal_time is not None else "left")
            return pd.DataFrame({"symbol": symbol, "settlement_time": clock,
                                 "available_at": clock + pd.Timedelta(minutes=settings.funding_delay_minutes, nanoseconds=1),
                                 "rate": .0001, "interval_hours": 8.})
        if kind == "metrics":
            clock = pd.date_range(start.ceil("5min"), end, freq="5min", inclusive="left")
            return pd.DataFrame({"symbol": symbol, "observed_at": clock,
                                 "available_at": clock + pd.Timedelta(seconds=settings.metrics_delay_seconds),
                                 "open_interest": 1., "open_interest_value": 100., "top_trader_account_ratio": 1.,
                                 "top_trader_position_ratio": 1., "global_account_ratio": 1., "taker_long_short_ratio": 1.})
        clock = pd.date_range(start, end, freq=interval.replace("m", "min"), inclusive="left")
        close = clock + pd.Timedelta(interval.replace("m", "min"))
        opening, closing = self.price(clock), self.price(close)
        varied = np.arange(len(clock)) if interval == "1m" else np.zeros(len(clock))
        return pd.DataFrame({"symbol": symbol, "open_time": clock, "close_time": close,
                             "available_at": close + pd.Timedelta(seconds=settings.bar_delay_seconds),
                             "open": opening, "high": np.maximum(opening, closing) + 1 + varied % 3,
                             "low": np.minimum(opening, closing) - 1 - varied % 5, "close": closing,
                             "volume": 10000. + varied, "quote_volume": 1000000. + 7 * varied, "trade_count": 10 + varied,
                             "taker_buy_volume": 5000. + varied / 2, "taker_buy_quote_volume": 500000. + 3 * varied})


def window(tmp_path, **overrides):
    data_checkout(tmp_path)
    return WindowDefinition.model_validate(definition_data() | {"search_start": "2024-12-01T00:00Z", **overrides})


def test_builder_fetches_prior_volume_and_seals_inputs_for_execution(tmp_path):
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData

    definition, source = window(tmp_path), ArchiveFixture()
    manifest = build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    assert min(call[2] for call in source.calls) == pd.Timestamp("2024-11-01T00:00Z")
    assert max(call[3] for call in source.calls) <= definition.holdout_start
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    market, inputs, eligible = data.prepare(timeframe_hours=4)
    from swarms.trading.execution import validate_market
    validate_market(market)
    assert market.eligibility.eligible.all()
    assert market.klines.open_time.min() == definition.search_start
    assert len(market.klines) == 31 * 6
    assert market.funding.mark_price.eq(100.).all()
    assert "funding_rate" in inputs and "open_interest" in inputs
    assert eligible.iloc[0].all()
    assert market.metadata["maintenance_margin_tiers"][0]["notional_cap"] == .5


def test_builder_keeps_final_partial_hour_out_of_strategy_bars(tmp_path):
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData

    records = definition_data()["symbol_map"]
    records[0]["delisted_at"] = "2024-12-12T15:30Z"
    definition, source = window(tmp_path, symbol_map=records), ArchiveFixture()
    manifest = build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    assert data.table("klines").close_time.max() == pd.Timestamp("2024-12-12T15:00Z")
    tail = data.table("lifecycle_bars")
    assert tail.open_time.tolist() == [pd.Timestamp("2024-12-12T15:00Z")]
    assert tail.close_time.tolist() == [pd.Timestamp("2024-12-12T15:30Z")]
    assert any(call[4] == "1m" for call in source.calls)


def test_builder_refuses_changed_frozen_data_code_before_downloading(tmp_path):
    from swarms.trading.window_builder import build_window

    definition, source = window(tmp_path), ArchiveFixture()
    (tmp_path / "swarms/trading/window_builder.py").write_text("changed")
    with pytest.raises(ValueError, match="data code hash"):
        build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    assert not source.calls


@pytest.mark.parametrize("stopped,stage", [("2024-12-12T16:00Z", "exploration"), ("2025-01-01T00:00Z", "confirmation")])
@pytest.mark.parametrize("first_settlement_at_stop", [False, True])
def test_builder_keeps_actual_terminal_funding_and_uses_the_last_closed_mark(tmp_path, stopped, stage, first_settlement_at_stop):
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.confirmation_data import ConfirmationData

    records = definition_data()["symbol_map"]
    records[0]["delisted_at"] = stopped
    starts = definition_data()["input_starts"]
    if first_settlement_at_stop:
        next(item for item in starts if item["input"] == "funding")["start"] = stopped
    definition = window(tmp_path, symbol_map=records, input_starts=starts)
    source = ArchiveFixture()
    manifest = build_window(tmp_path / stage, definition, source, stage=stage, source_root=tmp_path)
    accessor = ExplorationData if stage == "exploration" else ConfirmationData
    data = accessor(tmp_path / stage, expected_sha256=manifest.sha256, source_root=tmp_path)
    funding = data.table("funding") if stage == "exploration" else data.holdout("funding")
    assert funding.settlement_time.iloc[-1] == pd.Timestamp(stopped)
    assert funding.mark_price.iloc[-1] == 100.


def real_archive_window(tmp_path):
    record = definition_data()["symbol_map"][0] | {"symbol": "BTCUSDT", "base_asset": "BTC", "listed_at": "2024-01-01T00:00Z"}
    return window(tmp_path, search_start="2024-01-01T00:00Z", holdout_start="2024-01-02T00:00Z",
                  cutoff="2025-01-02T00:00Z", symbol_map=[record], input_starts=[
                      {"symbol": "BTCUSDT", "input": name, "start": "2024-01-01T00:00Z"}
                      for name in ("klines", "mark_prices", "funding", "metrics", "premium_index")])


def test_real_archive_snapshot_prepares_the_same_four_hour_closes(tmp_path):
    from swarms.trading.binance_archives import BinanceArchives
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData
    from tests.test_binance_archives import real_archive_get

    definition = real_archive_window(tmp_path)
    reader = BinanceArchives(tmp_path / "cache", http_get=real_archive_get)
    manifest = build_window(tmp_path / "search", definition, reader, stage="exploration", source_root=tmp_path)
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    market, inputs, eligible = data.prepare(timeframe_hours=4)
    official = reader.read("BTCUSDT", "klines", definition.search_start, definition.holdout_start,
                           settings=definition.settings, interval="4h")
    pd.testing.assert_series_equal(market.klines.close, official.close, check_names=False)
    assert len(manifest.source_archives) == 4
    assert "ignore" in data.table("klines")
    assert not eligible.any().any()
    assert inputs["open_interest"].notna().all().all()


def test_the_snapshot_manifest_reports_each_metrics_files_convention_rows_missing_slots_duplicates_and_conflicts(tmp_path):
    from swarms.trading.binance_archives import BinanceArchives
    from swarms.trading.window_builder import build_window
    from tests.test_binance_archives import METRIC_HEADER, START, labelled, metric_rows, real_archive_get, serve_any, zipped

    rows = metric_rows(labelled(START, "start")[:-3], "start")
    rows += [rows[0], rows[1].replace(",1.3,", ",2.0,")]

    def get(url, timeout):
        if "/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip" in url:
            return serve_any(zipped(rows, METRIC_HEADER))(url, timeout)
        return real_archive_get(url, timeout)
    manifest = build_window(tmp_path / "search", real_archive_window(tmp_path), BinanceArchives(tmp_path / "cache", http_get=get),
                            stage="exploration", source_root=tmp_path)
    reports = {item.url.removeprefix("https://data.binance.vision/data/futures/um/daily/"): item.quality
               for item in manifest.source_archives}
    assert reports.pop("metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip").model_dump() == {
        "convention": "start", "convention_from": "labels", "file_missing": False, "rows": 287, "missing_slots": 3,
        "duplicates": 1, "conflicts": 1, "off_grid": 0}
    assert reports == dict.fromkeys([f"{kind}/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip"
                                     for kind in ("klines", "markPriceKlines", "premiumIndexKlines")])


def test_a_metrics_day_the_archive_lacks_builds_as_missing_and_is_reported_without_a_hash(tmp_path):
    from swarms.trading.binance_archives import BinanceArchives
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.window_builder import build_window
    from tests.test_binance_archives import real_archive_get

    def get(url, timeout):
        if "/metrics/" in url:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        return real_archive_get(url, timeout)
    manifest = build_window(tmp_path / "search", real_archive_window(tmp_path), BinanceArchives(tmp_path / "cache", http_get=get),
                            stage="exploration", source_root=tmp_path)
    receipt, = [item for item in manifest.source_archives if "/metrics/" in item.url]
    assert receipt.url.endswith("/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip") and receipt.sha256 is None
    assert receipt.quality.model_dump() == {"convention": None, "convention_from": None, "file_missing": True, "rows": 0,
                                            "missing_slots": 288, "duplicates": 0, "conflicts": 0, "off_grid": 0}
    assert ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path).table("metrics").empty


def two_coin_window(tmp_path):
    template = definition_data()["symbol_map"][0]
    starts = [item | {"symbol": symbol} for symbol in ("AAAUSDT", "BBBUSDT") for item in definition_data()["input_starts"]]
    return window(tmp_path, symbol_map=[template, template | {"symbol": "BBBUSDT", "instrument_id": "bbb-perp"}], input_starts=starts)


def test_the_build_collects_every_data_problem_into_one_report_and_writes_no_snapshot(tmp_path):
    from swarms.trading.binance_archives import BinanceArchives
    from swarms.trading.window_builder import build_window
    from tests.test_binance_archives import archive_site

    site = archive_site(lacking=[("premiumIndexKlines", "AAAUSDT", "2024-12-05"), ("markPriceKlines", "BBBUSDT", "2024-12-24")],
                        absent=[("premiumIndexKlines", "AAAUSDT", "2024-12-05"), ("markPriceKlines", "BBBUSDT", "2024-12-24"),
                                ("fundingRate", "BBBUSDT", "2024-12")],
                        holes=[("premiumIndexKlines", "BBBUSDT", pd.Timestamp("2024-12-01T23:00Z"))])
    definition = two_coin_window(tmp_path)
    with pytest.raises(ValueError) as raised:
        build_window(tmp_path / "search", definition, BinanceArchives(tmp_path / "cache", http_get=site), stage="exploration",
                     source_root=tmp_path)
    report_path = tmp_path / "search.build-report.json"
    report = json.loads(report_path.read_text())
    gap = pd.date_range("2024-12-24T00:00Z", periods=20, freq="h")
    assert report["problems"][0] == {
        "symbol": "BBBUSDT", "input": "mark_prices", "kind": "markPriceKlines", "interval": "1h",
        "start": "2024-12-01T00:00:00+00:00", "end": "2025-01-01T00:00:00+00:00",
        "findings": [f"missing bars (24): {', '.join(time.isoformat() for time in gap)} and 4 more", "absent daily files (1): 2024-12-24"]}
    assert [(item["symbol"], item["input"]) for item in report["problems"]] == [("BBBUSDT", "mark_prices"), ("BBBUSDT", "funding")]
    assert report["problems"][1]["findings"] == ["absent monthly files (1): 2024-12"]
    premium_day = ", ".join(time.isoformat() for time in pd.date_range("2024-12-05T00:00Z", periods=24, freq="h"))
    assert [(item["symbol"], item["input"], item["findings"]) for item in report["tolerated"]] == [
        ("AAAUSDT", "premium_index", [f"missing bars (24): {premium_day}", "absent daily files (1): 2024-12-05"]),
        ("BBBUSDT", "premium_index", ["missing bars (1): 2024-12-01T23:00:00+00:00"])]
    assert (report["window_id"], report["stage"], report["definition_sha256"]) == ("fixture-2026", "exploration", definition.sha256)
    assert str(raised.value).startswith(f"Data problems (2), reported in {report_path}:\n")
    assert "BBBUSDT fundingRate [2024-12-01T00:00:00+00:00, 2025-01-01T00:00:00+00:00): absent monthly files (1): 2024-12" in str(raised.value)
    assert report_path.stat().st_mode & 0o777 == 0o640
    assert not (tmp_path / "search").exists()
    assert len(list((tmp_path / "cache/daily/metrics/BBBUSDT").iterdir())) == 2 * 32


def test_the_snapshot_receipts_record_which_daily_files_patched_which_monthly_files(tmp_path):
    from swarms.trading.binance_archives import BinanceArchives
    from swarms.trading.window_builder import build_window
    from tests.test_binance_archives import archive_site

    site = archive_site(lacking=[("markPriceKlines", "AAAUSDT", "2024-12-05"), ("premiumIndexKlines", "AAAUSDT", "2024-12-31")])
    manifest = build_window(tmp_path / "search", window(tmp_path), BinanceArchives(tmp_path / "cache", http_get=site),
                            stage="exploration", source_root=tmp_path)
    base = "https://data.binance.vision/data/futures/um"
    assert {(item.url, item.patches) for item in manifest.source_archives if item.patches} == {
        (f"{base}/daily/{kind}/AAAUSDT/1h/AAAUSDT-1h-{day}.zip", f"{base}/monthly/{kind}/AAAUSDT/1h/AAAUSDT-1h-2024-12.zip")
        for kind, day in (("markPriceKlines", "2024-12-05"), ("premiumIndexKlines", "2024-12-31"))}


def test_every_tolerated_archive_defect_builds_as_unknown_and_is_listed_in_the_report_and_manifest(tmp_path):
    from swarms.trading.binance_archives import BinanceArchives
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.window_builder import build_window
    from tests.test_binance_archives import METRIC_HEADER, archive_site, hourly_rows, labelled, metric_rows, serve_any, zipped

    definition = window(tmp_path)
    clock = pd.date_range(definition.search_start, definition.holdout_start, freq="h", inclusive="left")
    hour, corrupt, settlements = clock[23], clock[468], (clock[0], clock[224])
    site = archive_site(holes=[("premiumIndexKlines", "AAAUSDT", hour), *(("fundingRate", "AAAUSDT", time) for time in settlements)])
    klines = hourly_rows(clock[:468]) + hourly_rows([corrupt], volume=50) + hourly_rows(clock[469:])
    shifted = metric_rows(labelled(pd.Timestamp("2024-12-15T00:00Z"), "start"), "start", "AAAUSDT")
    shifted[4] = shifted[4].replace("00:20:00", "00:22:00")

    def get(url, timeout):
        if "/monthly/klines/AAAUSDT/1h/AAAUSDT-1h-2024-12.zip" in url:
            return serve_any(zipped(klines))(url, timeout)
        if "/AAAUSDT-metrics-2024-12-15.zip" in url:
            return serve_any(zipped(shifted, METRIC_HEADER))(url, timeout)
        return site(url, timeout)
    manifest = build_window(tmp_path / "search", definition, BinanceArchives(tmp_path / "cache", http_get=get),
                            stage="exploration", source_root=tmp_path)
    read = {"symbol": "AAAUSDT", "start": "2024-12-01T00:00:00+00:00", "end": "2025-01-01T00:00:00+00:00"}
    entries = [read | {"input": "klines", "kind": "klines", "interval": "1h", "start": "2024-11-01T00:00:00+00:00",
                       "findings": ["taker buys above their totals, both set unknown (1): 2024-12-20T12:00:00+00:00 "
                                    "(volume, taker_buy_volume)"]},
               read | {"input": "premium_index", "kind": "premiumIndexKlines", "interval": "1h",
                       "findings": ["missing bars (1): 2024-12-01T23:00:00+00:00"]},
               read | {"input": "funding", "kind": "fundingRate", "interval": None,
                       "findings": ["gaps longer than the recorded interval (1): 2024-12-10T00:00:00+00:00 to "
                                    "2024-12-10T16:00:00+00:00 (8h recorded)",
                                    "first settlement 2024-12-01T08:00:00+00:00 is 8h after the read start "
                                    "2024-12-01T00:00:00+00:00, within its 8h interval; no funding before it"]},
               read | {"input": "metrics", "kind": "metrics", "interval": None,
                       "findings": ["files with rows off the five-minute grid (1): 2024-12-15 (1 dropped)"]}]
    assert [item.model_dump(mode="json") | {"start": item.start.isoformat(), "end": item.end.isoformat()}
            for item in manifest.tolerated] == entries
    report = json.loads((tmp_path / "search.build-report.json").read_text())
    assert report == {"window_id": "fixture-2026", "definition_sha256": definition.sha256, "stage": "exploration",
                      "problems": [], "tolerated": entries}
    shifted_file, = [item.quality for item in manifest.source_archives if item.url.endswith("/AAAUSDT-metrics-2024-12-15.zip")]
    assert (shifted_file.off_grid, shifted_file.missing_slots) == (1, 1)
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    bar = data.table("klines").set_index("open_time").loc[corrupt]
    assert (bar.open, bar.close, bar.quote_volume) == (10, 11, 1100) and np.isnan(bar.volume) and np.isnan(bar.taker_buy_volume)
    assert data.table("premium_index").open_time.tolist() == list(clock.drop(hour))
    assert data.table("funding").settlement_time.tolist() == list(clock[::8].drop(list(settlements)))


class FailingArchives(ArchiveFixture):
    """Raises the given error when reading the given archive kind, after recording the call."""

    def __init__(self, kind, error):
        super().__init__()
        self.kind, self.error = kind, error

    def read(self, symbol, kind, start, end, **arguments):
        frame = super().read(symbol, kind, start, end, **arguments)
        if kind == self.kind:
            raise self.error
        return frame


@pytest.mark.parametrize("error", [urllib.error.URLError("connection reset"),
                                   ValueError("Archive checksum mismatch: https://data.binance.vision/data/futures/um/a.zip")])
def test_a_transport_or_checksum_error_stops_the_build_at_once_and_leaves_no_report(tmp_path, error):
    from swarms.trading.window_builder import build_window

    report = tmp_path / "search.build-report.json"
    report.write_text("an earlier attempt's report")
    source = FailingArchives("markPriceKlines", error)
    with pytest.raises(type(error)) as raised:
        build_window(tmp_path / "search", window(tmp_path), source, stage="exploration", source_root=tmp_path)
    assert raised.value is error
    assert [call[1] for call in source.calls] == ["klines", "markPriceKlines"]
    assert not report.exists() and not (tmp_path / "search").exists()


@pytest.mark.parametrize("stage,mode", [("exploration", 0o640), ("confirmation", 0o600)])
def test_the_build_report_is_as_private_as_its_stage(tmp_path, stage, mode):
    from swarms.trading.binance_archives import ArchiveDataError
    from swarms.trading.window_builder import build_window

    problem = ArchiveDataError("AAAUSDT", "fundingRate", None, pd.Timestamp("2024-12-01T00:00Z"), pd.Timestamp("2025-01-01T00:00Z"),
                               ["absent monthly files (1): 2024-12"])
    with pytest.raises(ValueError, match=r"Data problems \(1\)"):
        build_window(tmp_path / stage, window(tmp_path), FailingArchives("fundingRate", problem), stage=stage, source_root=tmp_path)
    assert (tmp_path / f"{stage}.build-report.json").stat().st_mode & 0o777 == mode


def test_a_successful_build_leaves_no_earlier_report_behind(tmp_path):
    from swarms.trading.window_builder import build_window

    (tmp_path / "search.build-report.json").write_text("an earlier attempt's report")
    build_window(tmp_path / "search", window(tmp_path), ArchiveFixture(), stage="exploration", source_root=tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pyproject.toml", "scripts", "search", "swarms", "uv.lock"]


def test_funding_notional_marks_use_the_settlement_hour_open_and_the_final_close_at_a_stop(tmp_path):
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData

    records = definition_data()["symbol_map"]
    records[0]["delisted_at"] = "2024-12-12T16:00Z"
    definition, source = window(tmp_path, symbol_map=records), ArchiveFixture(drift_per_hour=.01)
    manifest = build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    funding = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path).table("funding")
    assert funding.settlement_time.iloc[-1] == pd.Timestamp("2024-12-12T16:00Z")
    assert funding.mark_price.tolist() == pytest.approx(source.price(pd.DatetimeIndex(funding.settlement_time)).tolist())


def test_final_partial_segment_combines_its_minute_bars_and_their_marks(tmp_path):
    from swarms.trading.execution import validate_market
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData

    records = definition_data()["symbol_map"]
    records[0]["delisted_at"] = "2024-12-12T15:30Z"
    definition, source = window(tmp_path, symbol_map=records), ArchiveFixture(drift_per_hour=.5, wave=3.)
    manifest = build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    minutes = source.read("AAAUSDT", "klines", pd.Timestamp("2024-12-12T15:00Z"), pd.Timestamp("2024-12-12T15:30Z"),
                          settings=definition.settings, interval="1m")
    tail = data.table("lifecycle_bars").iloc[0]
    assert (tail.open_time, tail.close_time) == (minutes.open_time.iloc[0], minutes.close_time.iloc[-1])
    assert tail.available_at == minutes.available_at.max()
    assert (tail.open, tail.high, tail.low, tail.close) == (minutes.open.iloc[0], minutes.high.max(),
                                                            minutes.low.min(), minutes.close.iloc[-1])
    for field in ("volume", "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume"):
        assert tail[field] == pytest.approx(minutes[field].sum()), field
    assert len({minutes.open.iloc[0], minutes.high.max(), minutes.low.min(), minutes.close.iloc[-1],
                minutes.high.iloc[0], minutes.low.iloc[0]}) == 6
    market, inputs, _ = data.prepare(timeframe_hours=1)
    validate_market(market)
    assert market.lifecycle_bars.close_time.tolist() == [pd.Timestamp("2024-12-12T15:30Z")]
    assert inputs["premium_close"].notna().any().any() and inputs["weighted_premium"].notna().any().any()


def test_an_unknown_minute_flow_stays_unknown_in_the_final_partial_segment(tmp_path):
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData

    class UnknownMinuteFlow(ArchiveFixture):
        def read(self, symbol, kind, start, end, **arguments):
            frame = super().read(symbol, kind, start, end, **arguments)
            if kind == "klines" and arguments["interval"] == "1m":
                frame.loc[3, ["volume", "taker_buy_volume"]] = np.nan
            return frame

    records = definition_data()["symbol_map"]
    records[0]["delisted_at"] = "2024-12-12T15:30Z"
    definition, source = window(tmp_path, symbol_map=records), UnknownMinuteFlow()
    manifest = build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    tail = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path).table("lifecycle_bars").iloc[0]
    minutes = ArchiveFixture().read("AAAUSDT", "klines", pd.Timestamp("2024-12-12T15:00Z"), pd.Timestamp("2024-12-12T15:30Z"),
                                    settings=definition.settings, interval="1m")
    assert np.isnan(tail.volume) and np.isnan(tail.taker_buy_volume)
    assert (tail.quote_volume, tail.trade_count) == (minutes.quote_volume.sum(), minutes.trade_count.sum())


def test_every_frozen_price_and_funding_input_start_is_required(tmp_path):
    from swarms.trading.window_builder import build_window

    starts = [item for item in definition_data()["input_starts"] if item["input"] != "premium_index"]
    definition, source = window(tmp_path, input_starts=starts), ArchiveFixture()
    with pytest.raises(ValueError, match="Missing frozen input start: AAAUSDT premium_index"):
        build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)


def test_reads_begin_at_listing_declared_input_start_and_liquidity_history(tmp_path):
    from swarms.trading.window_builder import build_window

    template = definition_data()["symbol_map"][0]
    records = [template,
               template | {"symbol": "BBBUSDT", "instrument_id": "bbb", "listed_at": "2024-12-10T10:30Z"},
               template | {"symbol": "CCCUSDT", "instrument_id": "ccc", "listed_at": "2024-12-15T10:30Z",
                           "delisted_at": "2024-12-15T11:00Z"}]
    starts = definition_data()["input_starts"]
    starts += [{"symbol": "BBBUSDT", "input": name, "start": "2024-11-15T00:00Z" if name != "metrics" else "2024-12-20T00:00Z"}
               for name in ("klines", "mark_prices", "premium_index", "funding", "metrics")]
    starts += [{"symbol": "CCCUSDT", "input": name, "start": "2024-11-15T00:00Z"}
               for name in ("klines", "mark_prices", "premium_index", "funding")]
    definition, source = window(tmp_path, symbol_map=records, input_starts=starts), ArchiveFixture()
    build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    first = {}
    for symbol, kind, start, _, interval in source.calls:
        first.setdefault((symbol, kind), start)
    assert first[("AAAUSDT", "klines")] == pd.Timestamp("2024-11-01T00:00Z")
    assert {first[("AAAUSDT", kind)] for kind in ("markPriceKlines", "premiumIndexKlines", "fundingRate", "metrics")} == {
        pd.Timestamp("2024-12-01T00:00Z")}
    assert {first[("BBBUSDT", kind)] for kind in ("klines", "markPriceKlines", "premiumIndexKlines")} == {
        pd.Timestamp("2024-12-10T11:00Z")}
    assert first[("BBBUSDT", "fundingRate")] == pd.Timestamp("2024-12-10T10:30Z")
    assert first[("BBBUSDT", "metrics")] == pd.Timestamp("2024-12-20T00:00Z")
    assert {kind for symbol, kind, *_ in source.calls if symbol == "CCCUSDT"} == {"fundingRate"}


def test_confirmation_history_covers_the_longest_publication_delay(tmp_path):
    from swarms.trading.window_builder import build_window

    settings = definition_data()["settings"] | {"funding_delay_minutes": 2160.}
    definition, source = window(tmp_path, settings=settings), ArchiveFixture()
    build_window(tmp_path / "sealed", definition, source, stage="confirmation", source_root=tmp_path)
    starts = {kind: start for _, kind, start, *_ in reversed(source.calls)}
    assert starts["klines"] == pd.Timestamp("2024-12-02T00:00Z")
    assert {starts[kind] for kind in ("markPriceKlines", "premiumIndexKlines", "fundingRate", "metrics")} == {
        pd.Timestamp("2024-12-30T00:00Z")}


def test_a_data_code_change_during_the_build_writes_nothing(tmp_path):
    from swarms.trading.window_builder import build_window

    class ChangingSources(ArchiveFixture):
        def read(self, *args, **kwargs):
            (tmp_path / "uv.lock").write_text("changed mid-build")
            return super().read(*args, **kwargs)

    definition, source = window(tmp_path), ChangingSources()
    with pytest.raises(ValueError, match="data code hash"):
        build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    assert not (tmp_path / "search").exists()


@pytest.mark.parametrize("stage,forward_end", [("confirmation", "2026-01-01T00:00Z"), ("confirmation", "2026-01-02T01:00Z"),
                                               ("confirmation", "2026-01-02T00:00"), ("exploration", "2026-01-02T00:00Z")])
def test_forward_bounds_must_extend_confirmation_through_a_utc_midnight(tmp_path, stage, forward_end):
    from swarms.trading.window_builder import build_window

    definition, source = window(tmp_path), ArchiveFixture()
    with pytest.raises(ValueError, match="Forward snapshot bounds"):
        build_window(tmp_path / stage, definition, source, stage=stage, source_root=tmp_path, forward_end=forward_end)
    assert not source.calls


def test_the_archive_builder_refuses_other_venues_and_existing_destinations_before_downloading(tmp_path):
    from swarms.trading.window_builder import build_window

    source = ArchiveFixture()
    with pytest.raises(ValueError, match="Binance"):
        build_window(tmp_path / "search", window(tmp_path, venue="hyperliquid"), source, stage="exploration", source_root=tmp_path)
    (tmp_path / "search").mkdir()
    with pytest.raises(FileExistsError):
        build_window(tmp_path / "search", window(tmp_path), source, stage="exploration", source_root=tmp_path)
    assert not source.calls


def test_confirmation_preparation_starts_from_the_matching_search_history(tmp_path):
    from swarms.trading.window_builder import build_window
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.confirmation_data import ConfirmationData

    definition = window(tmp_path)
    public = build_window(tmp_path / "search", definition, ArchiveFixture(), stage="exploration", source_root=tmp_path)
    private = build_window(tmp_path / "sealed", definition, ArchiveFixture(), stage="confirmation", source_root=tmp_path)
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    sealed = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    market, _, eligible = sealed.prepare(timeframe_hours=24, exploration=search, end=definition.cutoff)
    assert market.klines.open_time.min() == definition.search_start
    assert eligible.index[0] == definition.search_start + pd.Timedelta(days=1)


RELAUNCH_DAY = pd.Timestamp("2025-01-10T00:00Z")


class RelaunchedArchives(ArchiveFixture):
    """AAAUSDT's directory holds the first contract until the relaunch day and the relaunch, at a tenth of its price,
    from then; the first contract's final day is under AAAUSDTSETTLED."""

    def read(self, symbol, kind, start, end, **arguments):
        frame = super().read(symbol, kind, start, end, **arguments)
        if symbol == "AAAUSDT" and kind not in ("fundingRate", "metrics"):
            frame.loc[frame.open_time >= RELAUNCH_DAY, ["open", "high", "low", "close"]] /= 10
        return frame


def relaunched_window(tmp_path):
    """AAAUSDT stops inside the holdout on its final archive day, when Binance relaunches the coin under its symbol."""
    template = definition_data()["symbol_map"][0]
    records = [template | {"delisted_at": "2025-01-10T09:00Z", "final_archive_day": RELAUNCH_DAY.isoformat()},
               template | {"symbol": "AAAUSDT-20250110", "instrument_id": "aaa-perp-2025", "archive_symbol": "AAAUSDT",
                           "listed_at": "2025-01-10T12:00Z"}]
    starts = [item | {"symbol": record["symbol"]} for record in records for item in definition_data()["input_starts"]
              if item["input"] != "metrics"]
    return window(tmp_path, symbol_map=records, input_starts=starts)


def test_a_relaunch_builds_as_its_own_instrument_and_its_predecessors_final_day_comes_from_the_settled_archive(tmp_path):
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.window_builder import build_window

    definition, source = relaunched_window(tmp_path), RelaunchedArchives()
    manifest = build_window(tmp_path / "sealed", definition, source, stage="confirmation", source_root=tmp_path)
    stop = pd.Timestamp("2025-01-10T09:00Z")
    assert [(kind, start, end) for symbol, kind, start, end, _ in source.calls if symbol == "AAAUSDTSETTLED"] == [
        (kind, RELAUNCH_DAY, stop) for kind in ("klines", "markPriceKlines", "premiumIndexKlines", "fundingRate")]
    shared = [(start, end) for symbol, _, start, end, _ in source.calls if symbol == "AAAUSDT"]
    assert all(end <= RELAUNCH_DAY or start >= pd.Timestamp("2025-01-10T12:00Z") for start, end in shared)
    sealed = ConfirmationData(tmp_path / "sealed", expected_sha256=manifest.sha256, source_root=tmp_path)
    klines = sealed.holdout("klines")
    first, relaunch = (klines[klines.symbol == symbol] for symbol in ("AAAUSDT", "AAAUSDT-20250110"))
    assert first.close_time.max() == stop and first.close.min() == 100.
    assert relaunch.open_time.min() == pd.Timestamp("2025-01-10T12:00Z") and relaunch.close.max() == 10.
    funding = sealed.holdout("funding")
    assert funding[funding.symbol == "AAAUSDT"].mark_price.eq(100.).all()
    assert funding[funding.symbol == "AAAUSDT-20250110"].mark_price.eq(10.).all()
    assert {record.symbol: record.instrument_id for record in sealed.manifest.definition.symbol_map} == {
        "AAAUSDT": "aaa-perp", "AAAUSDT-20250110": "aaa-perp-2025"}


def test_the_search_snapshot_of_a_coin_relaunched_inside_the_holdout_shows_one_open_contract(tmp_path):
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.window_builder import build_window

    definition, source = relaunched_window(tmp_path), RelaunchedArchives()
    manifest = build_window(tmp_path / "search", definition, source, stage="exploration", source_root=tmp_path)
    assert {symbol for symbol, *_ in source.calls} == {"AAAUSDT"}
    assert max(end for _, _, _, end, _ in source.calls) == definition.holdout_start
    record, = manifest.definition.symbol_map
    assert (record.symbol, record.delisted_at, record.final_archive_day, record.archive_symbol) == ("AAAUSDT", None, None, None)
    assert not any("SETTLED" in receipt.url for receipt in manifest.source_archives)
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    assert {symbol for name in ("klines", "mark_prices", "funding", "eligibility") for symbol in data.table(name).symbol} == {"AAAUSDT"}


def test_no_indicator_reads_history_across_the_contracts_of_a_reused_archive_symbol(tmp_path):
    from swarms.trading.blocks import registry
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.window_builder import build_window

    definition = relaunched_window(tmp_path)
    public = build_window(tmp_path / "search", definition, RelaunchedArchives(), stage="exploration", source_root=tmp_path)
    private = build_window(tmp_path / "sealed", definition, RelaunchedArchives(), stage="confirmation", source_root=tmp_path)
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    sealed = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    _, inputs, eligible = sealed.prepare(timeframe_hours=1, exploration=search, end=definition.cutoff)
    close = inputs["close"]
    lagged = registry()["lag"].evaluate({"x": close}, {"hours": 24}, eligible, 1)
    first, relaunch = close["AAAUSDT"].dropna(), close["AAAUSDT-20250110"].dropna()
    assert (first.index[-1], relaunch.index[0]) == (pd.Timestamp("2025-01-10T09:00Z"), pd.Timestamp("2025-01-10T13:00Z"))
    assert lagged["AAAUSDT-20250110"].loc[:relaunch.index[23]].isna().all()
    assert lagged["AAAUSDT-20250110"].loc[relaunch.index[24]] == relaunch.iloc[0] == 10.
    assert lagged["AAAUSDT"].loc[first.index[-1]] == first.iloc[-25] == 100.


@pytest.mark.parametrize("arguments,concurrency", [([], 8), (["--download-concurrency", "3"], 3)])
def test_the_build_command_downloads_with_the_chosen_concurrency(tmp_path, monkeypatch, capsys, arguments, concurrency):
    from types import SimpleNamespace
    import scripts.build_window as command
    from swarms.trading.window_manifest import canonical_bytes

    definition = window(tmp_path)
    (tmp_path / "window.json").write_bytes(canonical_bytes(definition))
    built = []
    monkeypatch.setattr(command, "build_window", lambda destination, definition, archives, **_: built.append(archives) or SimpleNamespace(sha256="f" * 64))
    command.main(["--definition", str(tmp_path / "window.json"), "--definition-sha256", definition.sha256, "--source-root", str(tmp_path),
                  "--stage", "exploration", "--storage-root", str(tmp_path / "storage"), *arguments])
    archives, = built
    assert (archives.concurrency, archives.cache_dir) == (concurrency, tmp_path / "storage" / "cache")
    assert capsys.readouterr().out == f"{tmp_path / 'storage/exploration/fixture-2026/manifest.json'} {'f' * 64}\n"
