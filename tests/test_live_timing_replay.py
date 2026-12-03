import json
import re
import threading
import urllib.error

import pandas as pd
import pytest

from scripts import live_timing_replay as replay
from swarms.trading.binance_archives import BinanceArchives
from tests.test_binance_archives import zipped

STAMP = pd.Timestamp("2024-01-02T08:00Z")
_DAY = re.compile(r"/daily/klines/([A-Z0-9]+)/1m/\1-1m-(\d{4}-\d{2}-\d{2})\.zip")
_MONTH = re.compile(r"/monthly/klines/([A-Z0-9]+)/1m/\1-1m-(\d{4}-\d{2})\.zip")


def minute_archive(open_at, absent=lambda directory, day: False, *, monthly=False,
                   absent_month=lambda directory, month: False, invalid_month=lambda directory, month: False,
                   omit_in_month=lambda directory, day: False, requests=None):
    """A stub of Binance's 1-minute archive (daily and optionally monthly): each minute opens at
    `open_at(directory, minute)`. Caches built zips by URL so `.zip` and `.CHECKSUM` share one build."""
    import hashlib

    built, lock = {}, threading.Lock()

    def build_rows(directory, minutes):
        return [f"{minute.value // 1_000_000},{price},{price * 2},{price / 2},{price},1,"
                f"{minute.value // 1_000_000 + 59_999},1,1,1,1,0"
                for minute in minutes for price in (open_at(directory, minute),)]

    def get(url, timeout):
        if requests is not None:
            requests.append(url)
        base = url.removesuffix(".CHECKSUM")
        if match := _MONTH.search(base):
            directory, month = match.groups()
            if not monthly or absent_month(directory, month):
                raise urllib.error.HTTPError(url, 404, "missing", None, None)
            with lock:
                cached = built.get(base)
            if cached is None:
                if invalid_month(directory, month):
                    start = pd.Timestamp(f"{month}-01", tz="UTC")
                    payload = zipped([f"{start.value // 1_000_000},10,5,9,11,1,{start.value // 1_000_000 + 59_999},1,1,1,1,0"])
                else:
                    start = pd.Timestamp(f"{month}-01", tz="UTC")
                    end = start + pd.DateOffset(months=1)
                    rows = []
                    for day_ts in pd.date_range(start, end, freq="D", inclusive="left"):
                        day_str = f"{day_ts:%Y-%m-%d}"
                        if absent(directory, day_str) or omit_in_month(directory, day_str):
                            continue
                        rows.extend(build_rows(directory, pd.date_range(day_ts, periods=1440, freq="min")))
                    payload = zipped(rows)
                cached = (payload, (hashlib.sha256(payload).hexdigest() + "  x.zip").encode())
                with lock:
                    built[base] = cached
            return cached[1] if url.endswith(".CHECKSUM") else cached[0]
        match = _DAY.search(base)
        if match is None:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        directory, day = match.groups()
        if absent(directory, day):
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        with lock:
            cached = built.get(base)
        if cached is None:
            payload = zipped(build_rows(directory, pd.date_range(pd.Timestamp(day, tz="UTC"), periods=1440, freq="min")))
            cached = (payload, (hashlib.sha256(payload).hexdigest() + "  x.zip").encode())
            with lock:
                built[base] = cached
        return cached[1] if url.endswith(".CHECKSUM") else cached[0]
    return get


class Hourly:
    def at(self, symbol, stamp):
        return 50., 60.


def symbol_map(*symbols):
    from types import SimpleNamespace

    return [SimpleNamespace(symbol=symbol, archive_symbol=None, final_archive_day=None) for symbol in symbols]


def test_a_stamp_fills_at_the_open_of_the_minute_60_seconds_after_it(tmp_path):
    archives = BinanceArchives(tmp_path, http_get=minute_archive(
        lambda directory, minute: 1000 + minute.hour * 100 + minute.minute))
    prices = replay.StampPrices(archives, symbol_map("AAAUSDT"), Hourly())
    assert prices("AAAUSDT", STAMP) == 1801
    assert (prices.fills, prices.fallbacks, len(prices.receipts)) == (1, 0, 1)


def test_a_day_the_archive_lacks_falls_back_to_the_hourly_close(tmp_path):
    archives = BinanceArchives(tmp_path, http_get=minute_archive(lambda directory, minute: 1,
                                                                 lambda directory, day: day == "2024-01-02"))
    prices = replay.StampPrices(archives, symbol_map("AAAUSDT"), Hourly())
    assert prices("AAAUSDT", STAMP) == 60
    assert (prices.fills, prices.fallbacks) == (1, 1)
    assert prices.absent == {("AAAUSDT", "2024-01-02")}


def test_a_dry_pass_lists_the_archive_days_and_answers_the_hourly_open(tmp_path):
    archives = BinanceArchives(tmp_path, http_get=pytest.fail)
    prices = replay.StampPrices(archives, symbol_map("AAAUSDT"), Hourly(), record=True)
    assert prices("AAAUSDT", STAMP) == 50
    assert prices.needed == {("AAAUSDT", "2024-01-02")} and prices.fills == 0


def test_the_sealed_child_never_downloads_a_day_its_cache_lacks(tmp_path):
    archives = BinanceArchives(tmp_path, http_get=pytest.fail)
    prices = replay.StampPrices(archives, symbol_map("AAAUSDT"), Hourly(), cached_only=True)
    with pytest.raises(replay.MissingMinutes):
        prices("AAAUSDT", STAMP)


def test_a_collecting_pass_lists_every_missing_day_and_prices_it_at_the_hourly_open(tmp_path):
    archives = BinanceArchives(tmp_path, http_get=pytest.fail)
    prices = replay.StampPrices(archives, symbol_map("AAAUSDT", "BBBUSDT"), Hourly(), cached_only=True, collect=True)
    assert prices("AAAUSDT", STAMP) == prices("BBBUSDT", STAMP + pd.Timedelta(days=1)) == 50
    assert prices.missing == {("AAAUSDT", "2024-01-02"), ("BBBUSDT", "2024-01-03")}


def test_an_invalid_archive_day_falls_back_to_the_hourly_close_and_is_recorded(tmp_path):
    def invalid(url, timeout):
        import hashlib

        payload = zipped([f"{STAMP.value // 1_000_000},10,5,9,11,1,{STAMP.value // 1_000_000 + 59_999},1,1,1,1,0"])
        return (hashlib.sha256(payload).hexdigest() + "  x.zip").encode() if url.endswith(".CHECKSUM") else payload

    prices = replay.StampPrices(BinanceArchives(tmp_path, http_get=invalid), symbol_map("AAAUSDT"), Hourly())
    assert prices("AAAUSDT", STAMP) == 60
    assert list(prices.invalid) == ["AAAUSDT 2024-01-02"] and prices.fallbacks == 1


def test_a_checksum_mismatch_stops_the_replay_instead_of_failing_a_trial(tmp_path):
    def tampered(url, timeout):
        return b"0" * 64 + b"  x.zip" if url.endswith(".CHECKSUM") else zipped(["1,1,1,1,1,1,1,1,1,1,1,0"])

    prices = replay.StampPrices(BinanceArchives(tmp_path, http_get=tampered), symbol_map("AAAUSDT"), Hourly())
    with pytest.raises(replay.ReplayDataError) as raised:
        prices("AAAUSDT", STAMP)
    assert not isinstance(raised.value, ValueError)


@pytest.mark.parametrize("search,holdout,expected", [
    ({f"G{number}": True for number in range(1, 10)}, {"G2": True, "G5": True, "G7": True, "G9": True}, "works"),
    ({"G1": False} | {f"G{number}": True for number in range(2, 10)}, {"G2": True, "G5": True, "G7": True, "G9": True},
     "unproven_candidate"),
    ({f"G{number}": True for number in range(1, 10)}, {"G2": False, "G5": True, "G7": True, "G9": True}, "dead"),
    ({f"G{number}": number != 8 for number in range(1, 10)}, {"G2": True, "G5": True, "G7": True, "G9": True}, "dead"),
    ({f"G{number}": True for number in range(1, 10)}, None, "dead"),
])
def test_each_strategy_s_outcome_follows_mechanically(search, holdout, expected):
    assert replay.outcome(search, holdout) == expected


class ReplayCase:
    """The fixture window's snapshots, a local ledger holding two batches of a 4h momentum spec as the sniper's and the
    spark's, a stub minute archive whose minutes open 0.1% above their hour and which lacks a whole day in the search
    period and one in the holdout, and the replay's pre-registered constants patched to them."""

    def __init__(self, tmp_path, monkeypatch):
        from swarms.trading.confirmation_data import ConfirmationData
        from swarms.trading.exploration_data import ExplorationData
        from swarms.trading.store import RunDeclaration
        from tests.confirmation_harness import HOLDOUT_START, SEARCH_START, WINDOW_ID, momentum, write_snapshots
        from tests.journal_bot import local_with_bot

        searched, sealed = write_snapshots(tmp_path / "snapshots")
        self.exploration = ExplorationData(searched.root, expected_sha256=searched.manifest.sha256,
                                           source_root=replay.ROOT, data_code_override=replay.ANALYSIS)
        self.confirmation = ConfirmationData(sealed.root, expected_sha256=sealed.manifest.sha256,
                                             source_root=replay.ROOT, data_code_override=replay.ANALYSIS)
        opens = {(row.symbol, row.open_time.value): row.open
                 for table in (self.exploration.table("klines"), self.confirmation.holdout("klines"))
                 for row in table.itertuples()}
        self.archive = minute_archive(
            lambda directory, minute: opens[directory, minute.value - (minute.value % 3_600_000_000_000)] * 1.001,
            absent=lambda directory, day: day in ("2024-02-10", "2024-03-01"))
        self.minutes = tmp_path / "minutes"
        self.store = local_with_bot(tmp_path / "ledger.sqlite3")
        self.store.bind_window(WINDOW_ID, self.exploration.manifest.definition.sha256)
        campaign = self.store.declare_campaign(window_id=WINDOW_ID, kind="exploration", search_start=SEARCH_START,
                                               search_end=HOLDOUT_START,
                                               declaration={"input_sets": ["P"], "number": 1})
        sets = {}
        for sequence, name in enumerate(("sniper", "spark"), 1):
            batch = self.store.declare_batch(campaign, sequence=sequence, hypothesis={"mechanism": name}, runs=[
                RunDeclaration(spec=momentum(lookback, horizon=8)) for lookback in (24, 48)])
            ids = tuple(trial.id for trial in batch.pending)
            sets[name] = {"frozen": ids[0], "batch": ids}
        self.span = (SEARCH_START, HOLDOUT_START)
        self.counted = self.store.overlapping_trial_count(*self.span)
        self.window_id = WINDOW_ID
        monkeypatch.setattr(replay, "SETS", sets)
        monkeypatch.setattr(replay, "ALWAYS_READ", ("sniper",))
        monkeypatch.setattr(replay, "TRIAL_COUNT", self.counted + 4 + len(replay.ASTRAEUS))

    def replay(self, journal):
        return replay.Replay(store=self.store, exploration=self.exploration, confirmation=self.confirmation,
                             archives=BinanceArchives(self.minutes, http_get=self.archive), child=replay.holdout,
                             journal=journal, window_id=self.window_id, commit="c" * 40)


def test_the_replay_declares_runs_before_running_them_and_records_every_result(tmp_path, monkeypatch):
    case = ReplayCase(tmp_path, monkeypatch)
    lines = []
    results = case.replay(lambda text: lines.append((text, case.store.overlapping_trial_count(*case.span)))).run()

    assert lines[0][1] == case.counted and "4 search-period runs declared" in lines[0][0]
    assert case.store.overlapping_trial_count(*case.span) == replay.TRIAL_COUNT
    sniper = results["strategies"]["sniper"]
    assert sniper["outcome"] in ("works", "unproven_candidate", "dead")
    assert sniper["search"]["frozen"]["fills"]["stamp"] > 0
    assert set(sniper["holdout"]["gates"]) == {"G2", "G5", "G7", "G9"}
    assert {"returns_sha256", "receipts_sha256"} <= set(sniper["holdout"])
    assert not {"daily_returns", "receipts"} & set(sniper["holdout"])
    assert all(isinstance(count, int) for count in sniper["holdout"]["flags"].values())
    assert set(results["data_code"]) == {"frozen", "running", "changed"} and results["commit"] == "c" * 40
    assert set(sniper["holdout"]["diagnostics"]) >= {"by_month", "by_coin", "by_interval", "by_leg"}
    diag = sniper["holdout"]["diagnostics"]
    net_total = diag["price"] + diag["funding"] - diag["fees"]
    for split in ("by_month", "by_coin", "by_interval", "by_leg"):
        assert sum(diag[split].values()) == pytest.approx(net_total)
    stats = sniper["search"]["frozen"]["stats"]
    assert {"total_return", "stressed_return", "numbers", "raw", "alpha"} <= set(stats)
    assert {"annual_sharpe", "standard_error", "luck_sharpe", "dsr", "skewness", "kurtosis", "exposures"} <= set(
        stats["alpha"])
    spark = results["strategies"]["spark"]
    read = all(spark["search"]["frozen"]["gates"][f"G{number}"] for number in range(2, 10))
    assert (spark["holdout"] is not None) == read
    recorded = case.store.outside_results(replay.ANALYSIS)
    assert len(recorded) == 4 + 1 + read and all(status == "completed" for status, _ in recorded.values())
    assert results["minutes"]["absent_days"] > 0
    assert any(run["fills"]["fallback"] for name in ("sniper", "spark")
               for run in results["strategies"][name]["search"]["batch"].values())
    json.dumps(results, default=str, allow_nan=False)


def test_a_stopped_replay_resumes_on_its_own_trials_and_never_runs_a_holdout_read_again(tmp_path, monkeypatch):
    case = ReplayCase(tmp_path, monkeypatch)

    def telegram_down(text):
        if "holdout run" in text:
            raise RuntimeError("Telegram is down")

    with pytest.raises(RuntimeError, match="Telegram is down"):
        case.replay(telegram_down).run()
    first = case.replay(lambda text: None).run()
    assert case.store.overlapping_trial_count(*case.span) == replay.TRIAL_COUNT
    recorded = case.store.outside_results(replay.ANALYSIS)
    holdout = replay.outside_id(replay.SETS["sniper"]["frozen"], "holdout")
    assert recorded[holdout][1]["gates"] == first["strategies"]["sniper"]["holdout"]["gates"]
    lines = []
    second = case.replay(lines.append).run()
    assert second["strategies"]["sniper"]["holdout"] == recorded[holdout][1]
    assert len(lines) == 1 and lines[0].startswith("Live-timing replay ended")
    assert len(case.store.outside_results(replay.ANALYSIS)) == len(recorded)


def test_a_holdout_run_declared_without_a_result_never_runs_again(tmp_path, monkeypatch):
    case = ReplayCase(tmp_path, monkeypatch)
    frozen = replay.SETS["sniper"]["frozen"]
    case.store.declare_outside_trials([{
        "id": replay.outside_id(frozen, "holdout"), "symbol": None, "spec": {"analysis": replay.ANALYSIS},
        "period_start": "2024-02-20T00:00:00+00:00", "period_end": "2024-03-20T00:00:00+00:00",
        "declared_at": "2026-12-01T00:00:00+00:00"}])
    with pytest.raises(RuntimeError, match="may have run"):
        case.replay(lambda text: None).run()


def test_collecting_passes_download_what_a_holdout_run_reaches_before_it_is_declared(tmp_path, monkeypatch):
    case = ReplayCase(tmp_path, monkeypatch)
    frozen = replay.SETS["sniper"]["frozen"]
    sniper = case.store.trial_records([frozen])[0].spec
    calls = []

    def child(request):
        if request["spec"] == sniper:
            calls.append((request["mode"], case.store.has_trial(replay.outside_id(frozen, "holdout"))))
            if request["mode"] == "collect" and len(calls) <= 2:
                return {"missing": [["SYN001USDT", f"2024-03-0{len(calls) + 4}"]]}
        return replay.holdout(request)

    replayer = case.replay(lambda text: None)
    replayer.child = child
    read = replayer.run()["strategies"]["sniper"]["holdout"]
    modes = [mode for mode, _ in calls]
    assert len(modes) >= 4 and set(modes[:-1]) == {"collect"} and modes[-1] == "read"
    assert not any(declared for mode, declared in calls if mode == "collect")
    assert calls[-1] == ("read", True) and "gates" in read
    received = json.loads((case.minutes / "receipts.json").read_text())
    assert any("SYN001USDT-1m-2024-03-05" in url for url in received)
    assert any("SYN001USDT-1m-2024-03-06" in url for url in received)


def test_a_refused_preflight_declares_and_records_nothing_so_a_repaired_one_can_still_read(tmp_path, monkeypatch):
    case = ReplayCase(tmp_path, monkeypatch)
    frozen = replay.SETS["sniper"]["frozen"]
    replayer = case.replay(lambda text: None)
    replayer.child = lambda request: {"refused": ["coverage"]}
    results = replayer.run()
    assert results["strategies"]["sniper"]["outcome"] == "refused"
    assert not case.store.has_trial(replay.outside_id(frozen, "holdout"))
    assert replay.outside_id(frozen, "holdout") not in case.store.outside_results(replay.ANALYSIS)
    repaired = case.replay(lambda text: None).run()
    assert "gates" in repaired["strategies"]["sniper"]["holdout"]


def test_prefetch_uses_monthly_archives_for_heavy_months_and_cached_only_reads_them(tmp_path):
    requests = []
    archive = minute_archive(
        lambda directory, minute: 1000 + minute.day * 10 + minute.minute, monthly=True, requests=requests)
    archives = BinanceArchives(tmp_path, http_get=archive)
    pairs = {("AAAUSDT", f"2024-01-0{day}") for day in range(1, 5)} | {("BBBUSDT", "2024-01-02")}
    cache = replay.MinuteCache(archives)

    absent, invalid, receipts = replay.prefetch(archives, pairs, cache=cache)

    assert not absent and not invalid
    assert any("/monthly/klines/AAAUSDT/1m/AAAUSDT-1m-2024-01.zip" in url for url in receipts)
    assert not any("/daily/klines/AAAUSDT/" in url for url in requests)
    assert any("/daily/klines/BBBUSDT/1m/BBBUSDT-1m-2024-01-02.zip" in url for url in receipts)

    # A sealed child with no network reads directly from the cached monthly and daily zips.
    sealed = replay.StampPrices(BinanceArchives(tmp_path, http_get=pytest.fail),
                                symbol_map("AAAUSDT", "BBBUSDT"), Hourly(), cached_only=True)
    assert sealed("AAAUSDT", pd.Timestamp("2024-01-03T08:00Z")) == 1031
    assert sealed("BBBUSDT", pd.Timestamp("2024-01-02T08:00Z")) == 1021
    assert len(sealed.receipts) == 2


def test_monthly_prefetch_falls_back_to_daily_when_monthly_is_absent_invalid_or_omits_a_day(tmp_path):
    archive = minute_archive(
        lambda directory, minute: 500 + minute.day,
        monthly=True,
        absent=lambda directory, day: directory == "AAAUSDT" and day == "2024-01-02",
        absent_month=lambda directory, month: directory == "AAAUSDT",
        invalid_month=lambda directory, month: directory == "BBBUSDT",
        omit_in_month=lambda directory, day: directory == "CCCUSDT" and day == "2024-01-03")
    archives = BinanceArchives(tmp_path, http_get=archive)
    pairs = {(sym, f"2024-01-0{day}") for sym in ("AAAUSDT", "BBBUSDT", "CCCUSDT") for day in (1, 2, 3)}

    absent, invalid, receipts = replay.prefetch(archives, pairs)

    assert absent == {("AAAUSDT", "2024-01-02")}
    assert not invalid
    assert any("/daily/klines/AAAUSDT/1m/AAAUSDT-1m-2024-01-01.zip" in url for url in receipts)
    assert any("/daily/klines/BBBUSDT/1m/BBBUSDT-1m-2024-01-03.zip" in url for url in receipts)
    assert any("/monthly/klines/CCCUSDT/1m/CCCUSDT-1m-2024-01.zip" in url for url in receipts)
    assert any("/daily/klines/CCCUSDT/1m/CCCUSDT-1m-2024-01-03.zip" in url for url in receipts)

    sealed = replay.StampPrices(BinanceArchives(tmp_path, http_get=pytest.fail),
                                symbol_map("AAAUSDT", "BBBUSDT", "CCCUSDT"), Hourly(),
                                fallback_days=absent, cached_only=True)
    assert sealed("AAAUSDT", pd.Timestamp("2024-01-02T08:00Z")) == 60
    assert sealed("BBBUSDT", pd.Timestamp("2024-01-03T08:00Z")) == 503
    assert sealed("CCCUSDT", pd.Timestamp("2024-01-01T08:00Z")) == 501
    assert sealed("CCCUSDT", pd.Timestamp("2024-01-03T08:00Z")) == 503


def test_shared_minute_cache_parses_each_archive_once_across_trials(tmp_path, monkeypatch):
    archives = BinanceArchives(tmp_path, http_get=minute_archive(lambda directory, minute: 2000 + minute.minute))
    calls = 0
    real = archives.minute_bars

    def counted(symbol, day):
        nonlocal calls
        calls += 1
        return real(symbol, day)

    monkeypatch.setattr(archives, "minute_bars", counted)
    cache = replay.MinuteCache(archives)
    replay.prefetch(archives, {("AAAUSDT", "2024-01-02")}, cache=cache)
    for _ in range(3):
        prices = replay.StampPrices(archives, symbol_map("AAAUSDT"), Hourly(), cache=cache)
        assert prices("AAAUSDT", STAMP) == 2001
        assert len(prices.receipts) == 1
    assert calls == 1


def test_diagnostics_by_month_is_net_of_fees_and_reconciles_with_all_other_splits():
    from datetime import date
    from swarms.trading.protocol_settings import ProtocolSettings
    from swarms.trading.results import CostLeg, DailyPnl, RunResult, Trade

    settings = ProtocolSettings.load("plans/protocol-settings.json").model_copy(update={"base_fee_per_side": 0.001})
    result = RunResult(
        start=date(2025, 10, 1), end=date(2025, 12, 1),
        trades=(
            Trade(id="t1", symbol="AAAUSDT", side=-1, stake=1.0,
                  entry_time=pd.Timestamp("2025-10-15T07:00Z"), exit_time=pd.Timestamp("2025-10-15T08:00Z"),
                  entry_price=100.0, exit_price=99.0, exit_reason="horizon"),
            Trade(id="t2", symbol="BBBUSDT", side=1, stake=1.0,
                  entry_time=pd.Timestamp("2025-11-10T07:00Z"), exit_time=pd.Timestamp("2025-11-10T08:00Z"),
                  entry_price=50.0, exit_price=51.0, exit_reason="horizon"),
        ),
        daily_pnl=(
            DailyPnl(trade_id="t1", day=date(2025, 10, 15), gross_pnl=0.01, funding_pnl=0.005),
            DailyPnl(trade_id="t2", day=date(2025, 11, 10), gross_pnl=0.02, funding_pnl=-0.002),
        ),
        cost_legs=(
            CostLeg(trade_id="t1", kind="entry", time=pd.Timestamp("2025-10-15T07:00Z"), notional=1.0),
            CostLeg(trade_id="t1", kind="exit", time=pd.Timestamp("2025-10-15T08:00Z"), notional=0.99),
            CostLeg(trade_id="t2", kind="entry", time=pd.Timestamp("2025-11-10T07:00Z"), notional=1.0),
            CostLeg(trade_id="t2", kind="exit", time=pd.Timestamp("2025-11-10T08:00Z"), notional=1.02),
        ),
        eligible_coin_counts=(2,) * 61,
    )
    funding = pd.DataFrame([
        {"symbol": "AAAUSDT", "settlement_time": pd.Timestamp("2025-10-15T04:00Z"), "interval_hours": 4},
        {"symbol": "BBBUSDT", "settlement_time": pd.Timestamp("2025-11-10T00:00Z"), "interval_hours": 8},
    ])
    diag = replay.diagnostics(result, settings, funding=funding)
    assert diag["by_month"]["2025-10"] == pytest.approx(0.01 + 0.005 - 0.001 * 1.99)
    assert diag["by_month"]["2025-11"] == pytest.approx(0.02 - 0.002 - 0.001 * 2.02)
    net_total = diag["price"] + diag["funding"] - diag["fees"]
    for split in ("by_month", "by_coin", "by_interval", "by_leg"):
        assert sum(diag[split].values()) == pytest.approx(net_total)


def test_on_prefetch_runs_again_when_live_search_downloads_an_unprefetched_day(tmp_path, monkeypatch):
    case = ReplayCase(tmp_path, monkeypatch)
    events = []
    replayer = case.replay(lambda text: None)
    replayer.on_prefetch = lambda: events.append("chown")
    original = replayer._prefetch
    skipped = False

    def skip_once(pairs):
        nonlocal skipped
        ordered = sorted(pairs)
        events.append("prefetch")
        if not skipped and ordered:
            skipped = True
            original(ordered[1:])
        else:
            original(ordered)

    monkeypatch.setattr(replayer, "_prefetch", skip_once)
    replayer.run()
    # First search prefetch triggers one chown; the skipped day downloaded during live search triggers a second chown
    # immediately after, before the next prefetch runs.
    assert events[:3] == ["prefetch", "chown", "chown"]


def test_read_env_strips_quotes_and_notify_receives_only_the_final_summary(tmp_path, monkeypatch):
    env = tmp_path / "bot.env"
    env.write_text('# comment\nTELEGRAM_BOT_TOKEN="tok-123"\nTELEGRAM_JOURNAL_CHAT_ID=\'-1001\'\n'
                   'TELEGRAM_OPERATOR_CHAT_ID="2002"\n')
    parsed = replay._read_env(env)
    assert parsed == {"TELEGRAM_BOT_TOKEN": "tok-123", "TELEGRAM_JOURNAL_CHAT_ID": "-1001",
                      "TELEGRAM_OPERATOR_CHAT_ID": "2002"}

    case = ReplayCase(tmp_path, monkeypatch)
    journal_lines, operator_lines = [], []
    replayer = case.replay(journal_lines.append)
    replayer.notify = operator_lines.append
    replayer.run()
    assert len(journal_lines) >= 2
    assert len(operator_lines) == 1 and operator_lines[0].startswith("Live-timing replay ended:")


def test_a_cached_monthly_file_that_omits_a_day_leaves_that_day_to_its_own_file(tmp_path):
    archive = minute_archive(lambda directory, minute: 700 + minute.day, monthly=True,
                             omit_in_month=lambda directory, day: day == "2024-01-03")
    archives = BinanceArchives(tmp_path, http_get=archive)
    replay.prefetch(archives, {("AAAUSDT", f"2024-01-0{day}") for day in (1, 2, 4)})
    assert replay.monthly_minute_path(archives, "AAAUSDT", "2024-01").exists()
    assert not replay.minute_path(archives, "AAAUSDT", "2024-01-03").exists()
    sealed = replay.StampPrices(BinanceArchives(tmp_path, http_get=pytest.fail), symbol_map("AAAUSDT"), Hourly(),
                                cached_only=True, collect=True)
    assert sealed("AAAUSDT", pd.Timestamp("2024-01-02T08:00Z")) == 702
    assert sealed("AAAUSDT", pd.Timestamp("2024-01-03T08:00Z")) == 50
    assert sealed.missing == {("AAAUSDT", "2024-01-03")} and sealed.fallbacks == 0


def test_a_non_finite_statistic_becomes_null_instead_of_stopping_the_replay():
    assert replay.finite({"dsr": float("nan"), "runs": [1.0, float("inf")], "name": "x"}) == {
        "dsr": None, "runs": [1.0, None], "name": "x"}
