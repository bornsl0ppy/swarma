import pandas as pd
import pytest

from swarms.trading.window_manifest import WindowDefinition
from tests.test_window_manifest import data_checkout, definition_data


def snapshot_inputs(tmp_path):
    data_checkout(tmp_path)
    definition = WindowDefinition.model_validate(definition_data())
    opened = pd.to_datetime(["2024-12-31T23:00Z", "2025-01-01T00:00Z", "2026-01-01T00:00Z"])
    bars = pd.DataFrame({"symbol": "AAAUSDT", "open_time": opened,
                         "close_time": opened + pd.Timedelta(hours=1),
                         "available_at": opened + pd.Timedelta(hours=1),
                         "open": 100., "high": 101., "low": 99., "close": [100., 150., 300.],
                         "volume": 1., "quote_volume": 100., "trade_count": 1,
                         "taker_buy_volume": .5, "taker_buy_quote_volume": 50., "future_truth": 99.})
    return definition, {"klines": bars}


def test_search_snapshot_contains_only_search_rows_and_rejects_tampering(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    destination = tmp_path / "exploration"
    manifest = write_snapshot(destination, definition, tables, stage="exploration")
    data = ExplorationData(destination, expected_sha256=manifest.sha256, source_root=tmp_path)
    prices = data.table("klines")
    assert prices.close.tolist() == [100.]
    assert "future_truth" not in prices
    assert data.settings == definition.settings
    with pytest.raises(ValueError, match="outside"):
        data.table("klines", end="2025-01-02T00:00Z")
    with pytest.raises(FileExistsError):
        write_snapshot(destination, definition, tables, stage="exploration")
    (destination / "klines.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact hash"):
        data.table("klines")


def test_confirmation_reads_holdout_and_forward_separately(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    destination = tmp_path / "confirmation"
    manifest = write_snapshot(destination, definition, tables, stage="confirmation", endbound="2026-01-02T00:00Z")
    data = ConfirmationData(destination, expected_sha256=manifest.sha256, source_root=tmp_path)
    assert data.holdout("klines").close.tolist() == [150.]
    assert data.forward("klines", end="2026-01-02T00:00Z").close.tolist() == [300.]
    with pytest.raises(ValueError, match="stage"):
        ExplorationData(destination, expected_sha256=manifest.sha256, source_root=tmp_path)


def test_default_confirmation_snapshot_does_not_claim_unbuilt_forward_coverage(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData

    definition, tables = snapshot_inputs(tmp_path)
    manifest = write_snapshot(tmp_path / "sealed", definition, tables, stage="confirmation")
    assert manifest.period_start == definition.holdout_start
    assert manifest.period_end == definition.cutoff
    assert pd.read_parquet(tmp_path / "sealed/klines.parquet").close.tolist() == [150.]
    data = ConfirmationData(tmp_path / "sealed", expected_sha256=manifest.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match="coverage"):
        data.forward("klines", end="2026-01-02T00:00Z")


@pytest.mark.parametrize('stage,endbound', [('confirmation', '2026-01-02'), ('confirmation', '2025-01-01T00:00Z'),
                                          ('confirmation', '2026-01-02T00:00+01:00'),
                                          ('exploration', '2025-01-02T00:00Z')])
def test_snapshot_coverage_bounds_must_be_valid_utc_stage_intervals(tmp_path, stage, endbound):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    with pytest.raises(ValueError, match='coverage'):
        write_snapshot(tmp_path / 'invalid', definition, tables, stage=stage, endbound=endbound)
    assert not (tmp_path / 'invalid').exists()


def test_partial_snapshot_rejects_full_holdout_and_history_overreads(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    public = write_snapshot(tmp_path / 'search', definition, tables, stage='exploration')
    private = write_snapshot(tmp_path / 'sealed', definition, tables, stage='confirmation', endbound='2025-06-01T00:00Z')
    search = ExplorationData(tmp_path / 'search', expected_sha256=public.sha256, source_root=tmp_path)
    confirmation = ConfirmationData(tmp_path / 'sealed', expected_sha256=private.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match='coverage'):
        confirmation.holdout('klines')
    with pytest.raises(ValueError, match='coverage'):
        confirmation.history('klines', exploration=search, end=definition.cutoff)
    assert confirmation.history('klines', exploration=search, end='2025-06-01T00:00Z').close.tolist() == [100., 150.]


def test_snapshot_preserves_optional_exchange_ignore_column_without_requiring_it(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    tables['klines']['ignore'] = [7, 8, 9]
    tables['lifecycle_bars'] = tables['klines'].iloc[[0]].copy()
    tables['lifecycle_bars']['close_time'] -= pd.Timedelta(minutes=30)
    tables['lifecycle_bars']['available_at'] = tables['lifecycle_bars'].close_time
    manifest = write_snapshot(tmp_path / 'search', definition, tables, stage='exploration')
    data = ExplorationData(tmp_path / 'search', expected_sha256=manifest.sha256, source_root=tmp_path)
    assert data.table('klines')['ignore'].tolist() == [7]
    assert data.table('lifecycle_bars')['ignore'].tolist() == [7]
    assert 'future_truth' not in data.table('klines')


def test_confirmation_keeps_recorded_funding_cashflows_even_when_publication_follows_end(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    definition, tables = snapshot_inputs(tmp_path)
    settlement = pd.Timestamp('2025-12-31T23:00Z')
    tables['funding'] = pd.DataFrame(dict(symbol=['AAAUSDT'], settlement_time=[settlement],
                                         available_at=[pd.Timestamp('2026-01-01T00:05Z')],
                                         rate=[.001], interval_hours=[8.], mark_price=[100.]))
    private = write_snapshot(tmp_path / 'sealed', definition, tables, stage='confirmation')
    confirmation = ConfirmationData(tmp_path / 'sealed', expected_sha256=private.sha256, source_root=tmp_path)
    assert confirmation.holdout('funding').settlement_time.tolist() == [settlement]


def test_confirmation_read_bounds_require_explicit_utc(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    public = write_snapshot(tmp_path / 'search', definition, tables, stage='exploration')
    private = write_snapshot(tmp_path / 'sealed', definition, tables, stage='confirmation', endbound='2026-01-02T00:00Z')
    search = ExplorationData(tmp_path / 'search', expected_sha256=public.sha256, source_root=tmp_path)
    confirmation = ConfirmationData(tmp_path / 'sealed', expected_sha256=private.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match='UTC'):
        confirmation.forward('klines', end='2026-01-01T02:00+01:00')
    with pytest.raises(ValueError, match='UTC'):
        confirmation.history('klines', exploration=search, end='2025-06-01T02:00+01:00')


def test_snapshot_hash_binds_the_declared_coverage_and_partial_search_rejects_overreads(tmp_path):
    from swarms.trading.snapshots import SnapshotManifest, write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    partial = write_snapshot(tmp_path / 'partial', definition, tables, stage='exploration', endbound='2024-12-01T00:00Z')
    full = write_snapshot(tmp_path / 'full', definition, tables, stage='exploration')
    assert partial.sha256 != full.sha256
    data = ExplorationData(tmp_path / 'partial', expected_sha256=partial.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match='coverage'):
        data.table('klines')
    assert data.table('klines', end='2024-12-01T00:00Z').empty
    with pytest.raises(ValueError, match='coverage'):
        SnapshotManifest.model_validate(full.model_dump() | {'period_start': '2024-02-01T00:00Z'})


def test_exploration_metadata_and_late_publications_do_not_reveal_holdout(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    payload = definition.model_dump(mode="json")
    payload["symbol_map"][0].update(delisted_at="2025-06-01T00:00Z", settlement_price=13., settlement_source="verified")
    payload["symbol_map"].append(payload["symbol_map"][0] | {
        "symbol": "NEWUSDT", "instrument_id": "new", "listed_at": "2025-01-02T00:00Z"})
    definition = WindowDefinition.model_validate(payload)
    tables["klines"].loc[0, "available_at"] += pd.Timedelta(seconds=1)
    manifest = write_snapshot(tmp_path / "exploration", definition, tables, stage="exploration")
    assert len(manifest.definition.symbol_map) == 1
    assert manifest.definition.symbol_map[0].delisted_at is None
    assert manifest.definition.symbol_map[0].settlement_price is None
    data = ExplorationData(tmp_path / "exploration", expected_sha256=manifest.sha256, source_root=tmp_path)
    assert data.table("klines").empty


def test_snapshot_rejects_missing_prices_and_artifact_symlinks(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    with pytest.raises(ValueError, match="columns"):
        write_snapshot(tmp_path / "bad", definition, {"klines": tables["klines"].drop(columns="close")}, stage="exploration")
    manifest = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    artifact = tmp_path / "search/klines.parquet"
    artifact.rename(tmp_path / "elsewhere.parquet")
    artifact.symlink_to(tmp_path / "elsewhere.parquet")
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match="symlinks"):
        data.table("klines")


def test_confirmation_history_joins_only_matching_frozen_exploration(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    private = write_snapshot(tmp_path / "sealed", definition, tables, stage="confirmation")
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    confirmation = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    history = confirmation.history("klines", exploration=search, end=definition.cutoff)
    assert history.close.tolist() == [100., 150.]
    altered = WindowDefinition.model_validate(definition.model_dump() | {"currency_per_capital_unit": 2.})
    other = write_snapshot(tmp_path / "other", altered, tables, stage="exploration")
    other_search = ExplorationData(tmp_path / "other", expected_sha256=other.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match="matching"):
        confirmation.history("klines", exploration=other_search, end=definition.cutoff)


def test_search_provenance_rejects_unrecognized_fields_and_sealed_archives(tmp_path):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    receipt = {"url": "https://data.binance.vision/data/futures/um/a.zip", "sha256": "a" * 64,
               "start": "2024-12-31T00:00Z", "end": "2025-01-01T00:00Z"}
    with pytest.raises(ValueError):
        write_snapshot(tmp_path / "bad", definition, tables, stage="exploration", source_archives=[receipt | {"holdout_return": 42}])
    future = receipt | {"start": "2025-01-01T00:00Z", "end": "2025-01-02T00:00Z"}
    manifest = write_snapshot(tmp_path / "search", definition, tables, stage="exploration", source_archives=[receipt, future])
    assert len(manifest.source_archives) == 1


def test_only_a_metrics_file_the_archive_lacks_has_a_receipt_without_a_hash(tmp_path):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    absent = {"url": "https://data.binance.vision/data/futures/um/daily/metrics/AAAUSDT/AAAUSDT-metrics-2024-12-30.zip",
              "sha256": None, "start": "2024-12-30T00:00Z", "end": "2024-12-31T00:00Z",
              "quality": {"convention": None, "convention_from": None, "file_missing": True, "rows": 0, "missing_slots": 288,
                          "duplicates": 0, "conflicts": 0, "off_grid": 0}}
    manifest = write_snapshot(tmp_path / "search", definition, tables, stage="exploration", source_archives=[absent])
    assert manifest.source_archives[0].quality.file_missing and manifest.source_archives[0].sha256 is None
    for index, change in enumerate(({"quality": None}, {"quality": absent["quality"] | {"file_missing": False}},
                                    {"sha256": "a" * 64})):
        with pytest.raises(ValueError, match="hash"):
            write_snapshot(tmp_path / f"bad-{index}", definition, tables, stage="exploration", source_archives=[absent | change])


def test_delayed_pre_holdout_observation_survives_only_in_confirmation_history(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    tables["klines"].loc[0, "available_at"] += pd.Timedelta(seconds=1)
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    private = write_snapshot(tmp_path / "sealed", definition, tables, stage="confirmation")
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    confirmation = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    assert search.table("klines").empty
    assert confirmation.history("klines", exploration=search, end=definition.cutoff).close.tolist() == [100., 150.]


def test_exploration_tables_never_name_a_contract_listed_from_the_holdout_start(tmp_path):
    from swarms.trading.snapshots import TABLE_COLUMNS, write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    payload = definition.model_dump(mode="json")
    template = payload["symbol_map"][0]
    payload["symbol_map"] += [template | {"symbol": symbol, "instrument_id": symbol.lower(), "listed_at": listed}
                              for symbol, listed in (("EARLYUSDT", "2024-12-31T23:59:59Z"),
                                                     ("ATHOLDUSDT", "2025-01-01T00:00:00Z"),
                                                     ("LATERUSDT", "2025-03-01T00:00:00Z"))]
    definition = WindowDefinition.model_validate(payload)
    symbols = [record.symbol for record in definition.symbol_map]
    days = pd.to_datetime(["2024-12-30T00:00Z", "2024-12-31T00:00Z", "2025-01-01T00:00Z"])
    tables["eligibility"] = pd.DataFrame([{"symbol": symbol, "day": day, "eligible": symbol == "AAAUSDT"}
                                          for day in days for symbol in symbols])
    settled = pd.to_datetime(["2024-12-31T16:00Z", "2025-01-01T08:00Z"])
    tables["funding"] = pd.DataFrame([{"symbol": symbol, "settlement_time": time, "available_at": time + pd.Timedelta(minutes=5),
                                       "rate": .0001, "interval_hours": 8., "mark_price": 100.}
                                      for symbol in symbols for time in settled])
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    for name in TABLE_COLUMNS:
        if name in tables:
            assert set(search.table(name).symbol) <= {"AAAUSDT", "EARLYUSDT"}, name
    assert set(search.table("eligibility").symbol) == {"AAAUSDT", "EARLYUSDT"}
    private = write_snapshot(tmp_path / "sealed", definition, tables, stage="confirmation")
    sealed = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    assert set(sealed.holdout("eligibility").symbol) == set(symbols)


def test_exploration_metadata_hides_holdout_boundary_lifecycles_inputs_and_tiers(tmp_path):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    payload = definition.model_dump(mode="json")
    template = payload["symbol_map"][0]
    payload["symbol_map"] = [
        template | {"symbol": "AAAUSDT", "delisted_at": "2025-01-01T00:00:00Z", "settlement_price": 13.,
                    "settlement_source": "verified"},
        template | {"symbol": "STOPUSDT", "instrument_id": "stop", "delisted_at": "2024-12-31T23:00:00Z",
                    "settlement_price": 11., "settlement_source": "verified"},
        template | {"symbol": "ATHOLDUSDT", "instrument_id": "athold", "listed_at": "2025-01-01T00:00:00Z"},
    ]
    payload["input_starts"] = [
        {"symbol": "AAAUSDT", "input": "klines", "start": "2023-01-01T00:00:00Z"},
        {"symbol": "AAAUSDT", "input": "metrics", "start": "2025-01-01T00:00:00Z"},
        {"symbol": "STOPUSDT", "input": "klines", "start": "2024-12-31T23:59:59Z"},
        {"symbol": "ATHOLDUSDT", "input": "klines", "start": "2024-06-01T00:00:00Z"},
    ]
    payload["maintenance_tiers"] = [
        {"units": "USDT", "notional_cap": None, "rate": .005, "cumulative_amount": 0.},
        {"units": "USDT", "notional_cap": None, "rate": .006, "cumulative_amount": 0., "effective_at": "2024-12-31T23:59:59Z"},
        {"units": "USDT", "notional_cap": None, "rate": .007, "cumulative_amount": 0., "effective_at": "2025-01-01T00:00:00Z"},
    ]
    definition = WindowDefinition.model_validate(payload)
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration").definition
    records = {record.symbol: record for record in public.symbol_map}
    assert set(records) == {"AAAUSDT", "STOPUSDT"}
    assert (records["AAAUSDT"].delisted_at, records["AAAUSDT"].settlement_price, records["AAAUSDT"].settlement_source) == (None, None, None)
    assert records["STOPUSDT"].delisted_at == pd.Timestamp("2024-12-31T23:00:00Z")
    assert records["STOPUSDT"].settlement_price == 11.
    assert [(item.symbol, item.input) for item in public.input_starts] == [("AAAUSDT", "klines"), ("STOPUSDT", "klines")]
    assert [tier.rate for tier in public.maintenance_tiers] == [.005, .006]


def test_exploration_metadata_shows_no_relaunch_or_final_archive_day_from_the_holdout_start(tmp_path):
    from swarms.trading.snapshots import _public_definition, write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    payload = definition.model_dump(mode="json")
    template = payload["symbol_map"][0] | {"listed_at": "2023-01-01T00:00:00Z"}
    stopped_in_search = template | {"symbol": "AAAUSDT", "delisted_at": "2024-11-01T09:00:00Z"}
    stopped_in_holdout = template | {"symbol": "BBBUSDT", "instrument_id": "bbb", "delisted_at": "2025-02-01T09:00:00Z"}
    relaunched_in_search = template | {"symbol": "CCCUSDT", "instrument_id": "ccc", "delisted_at": "2024-03-01T09:00:00Z",
                                       "final_archive_day": "2024-06-01T00:00:00Z"}
    payload |= {"input_starts": [], "symbol_map": [
        stopped_in_search | {"final_archive_day": "2025-03-01T00:00:00Z"},
        template | {"symbol": "AAAUSDT-20250301", "instrument_id": "aaa-2025", "archive_symbol": "AAAUSDT",
                    "listed_at": "2025-03-02T00:00:00Z"},
        stopped_in_holdout | {"final_archive_day": "2025-02-20T00:00:00Z"},
        template | {"symbol": "BBBUSDT-20250220", "instrument_id": "bbb-2025", "archive_symbol": "BBBUSDT",
                    "listed_at": "2025-02-20T10:00:00Z"},
        relaunched_in_search,
        template | {"symbol": "CCCUSDT-20240601", "instrument_id": "ccc-2024", "archive_symbol": "CCCUSDT",
                    "listed_at": "2024-06-02T00:00:00Z"}]}
    definition = WindowDefinition.model_validate(payload)
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration").definition
    records = {record.symbol: record for record in public.symbol_map}
    assert set(records) == {"AAAUSDT", "BBBUSDT", "CCCUSDT", "CCCUSDT-20240601"}
    assert (records["AAAUSDT"].delisted_at, records["AAAUSDT"].final_archive_day) == (pd.Timestamp("2024-11-01T09:00Z"), None)
    assert (records["BBBUSDT"].delisted_at, records["BBBUSDT"].final_archive_day) == (None, None)
    assert records["CCCUSDT"].final_archive_day == pd.Timestamp("2024-06-01T00:00Z")
    assert records["CCCUSDT-20240601"].archive_symbol == "CCCUSDT"
    never_relaunched = WindowDefinition.model_validate(payload | {"symbol_map": [
        stopped_in_search, stopped_in_holdout, *payload["symbol_map"][4:]]})
    assert public == _public_definition(never_relaunched)


@pytest.mark.parametrize("stage,directory_mode,file_mode", [("exploration", 0o750, 0o640), ("confirmation", 0o700, 0o600)])
def test_snapshot_files_and_directories_stay_private_to_their_stage(tmp_path, stage, directory_mode, file_mode):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    tables["eligibility"] = pd.DataFrame({"symbol": ["AAAUSDT"], "day": [pd.Timestamp("2024-12-31T00:00Z")], "eligible": [True]})
    write_snapshot(tmp_path / stage, definition, tables, stage=stage)
    assert (tmp_path / stage).stat().st_mode & 0o777 == directory_mode
    written = sorted(path.name for path in (tmp_path / stage).iterdir())
    assert written == ["eligibility.parquet", "klines.parquet", "manifest.json"]
    for path in (tmp_path / stage).iterdir():
        assert path.stat().st_mode & 0o777 == file_mode, path.name


@pytest.mark.parametrize("defect", ["offset_clock", "missing_clock", "duplicate", "early_publication", "unknown_symbol",
                                    "unknown_table", "unknown_stage"])
def test_rejected_snapshot_rows_leave_nothing_behind(tmp_path, defect):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    bars, stage = tables["klines"], "exploration"
    if defect == "offset_clock":
        bars["available_at"] = bars.available_at.dt.tz_convert("Europe/Prague")
    elif defect == "missing_clock":
        bars.loc[0, "available_at"] = pd.NaT
    elif defect == "duplicate":
        tables["klines"] = pd.concat([bars, bars.iloc[[0]]], ignore_index=True)
    elif defect == "early_publication":
        bars.loc[0, "available_at"] = bars.loc[0, "open_time"]
    elif defect == "unknown_symbol":
        bars.loc[0, "symbol"] = "ZZZUSDT"
    elif defect == "unknown_table":
        tables["trades"] = bars
    else:
        stage = "holdout"
    with pytest.raises(ValueError):
        write_snapshot(tmp_path / "snapshot", definition, tables, stage=stage)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pyproject.toml", "scripts", "swarms", "uv.lock"]


def test_rows_on_a_stage_bound_belong_to_the_next_period(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    days = pd.to_datetime(["2024-12-31T00:00Z", "2025-01-01T00:00Z", "2025-12-31T00:00Z", "2026-01-01T00:00Z"])
    tables["eligibility"] = pd.DataFrame({"symbol": "AAAUSDT", "day": days, "eligible": True})
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    private = write_snapshot(tmp_path / "sealed", definition, tables, stage="confirmation")
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    sealed = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    assert search.table("eligibility").day.tolist() == [days[0]]
    assert sealed.holdout("eligibility").day.tolist() == days[1:3].tolist()
    assert pd.read_parquet(tmp_path / "sealed/eligibility.parquet").day.tolist() == days[1:3].tolist()


def test_a_dangling_symlink_destination_is_never_replaced(tmp_path):
    from swarms.trading.snapshots import write_snapshot

    definition, tables = snapshot_inputs(tmp_path)
    (tmp_path / "search").symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    assert not (tmp_path / "missing").exists()


def test_opening_a_snapshot_checks_its_manifest_hash_and_frozen_data_code(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    manifest = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    with pytest.raises(ValueError, match="hash mismatch"):
        ExplorationData(tmp_path / "search", expected_sha256="0" * 64, source_root=tmp_path)
    (tmp_path / "swarms/trading/block_features.py").write_text("changed runtime code")
    ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    (tmp_path / "swarms/trading/snapshots.py").write_text("changed data code")
    with pytest.raises(ValueError, match="data code hash"):
        ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)


@pytest.mark.parametrize("defect", ["duplicate_artifact", "unknown_artifact", "row_count"])
def test_a_rehashed_manifest_cannot_misdescribe_its_artifacts(tmp_path, defect):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.window_manifest import canonical_bytes

    definition, tables = snapshot_inputs(tmp_path)
    manifest = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    artifact = manifest.artifacts[0]
    artifacts = {"duplicate_artifact": (artifact, artifact),
                 "unknown_artifact": (artifact, artifact.model_copy(update={"table": "trades"})),
                 "row_count": (artifact.model_copy(update={"rows": artifact.rows + 1}),)}[defect]
    forged = manifest.model_copy(update={"artifacts": artifacts})
    (tmp_path / "search/manifest.json").write_bytes(canonical_bytes(forged))
    with pytest.raises(ValueError, match="inventory|row count"):
        ExplorationData(tmp_path / "search", expected_sha256=forged.sha256, source_root=tmp_path).table("klines")


@pytest.mark.parametrize("start,end", [("2023-12-31T00:00Z", None), (None, "2025-01-01T01:00Z"),
                                       ("2024-06-01T00:00Z", "2024-06-01T00:00Z"), ("2024-06-01T00:00", None)])
def test_exploration_reads_stay_inside_the_search_period(tmp_path, start, end):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    manifest = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    data = ExplorationData(tmp_path / "search", expected_sha256=manifest.sha256, source_root=tmp_path)
    with pytest.raises(ValueError, match="search period"):
        data.table("klines", start=start, end=end)


def test_confirmation_periods_never_reach_back_or_overlap(tmp_path):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    definition, tables = snapshot_inputs(tmp_path)
    tables["klines"].loc[0, "available_at"] += pd.Timedelta(hours=2)
    public = write_snapshot(tmp_path / "search", definition, tables, stage="exploration")
    private = write_snapshot(tmp_path / "sealed", definition, tables, stage="confirmation", endbound="2026-01-02T00:00Z")
    search = ExplorationData(tmp_path / "search", expected_sha256=public.sha256, source_root=tmp_path)
    sealed = ConfirmationData(tmp_path / "sealed", expected_sha256=private.sha256, source_root=tmp_path)
    assert sealed.holdout("klines").close.tolist() == [150.]
    assert sealed.forward("klines", end="2026-01-02T00:00Z").close.tolist() == [300.]
    with pytest.raises(ValueError, match="after the window cutoff"):
        sealed.forward("klines", end=definition.cutoff)
    with pytest.raises(ValueError, match="after holdout starts"):
        sealed.history("klines", exploration=search, end=definition.holdout_start)
    with pytest.raises(ValueError, match="matching"):
        sealed.history("klines", exploration=sealed, end=definition.cutoff)
