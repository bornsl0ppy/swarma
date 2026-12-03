"""The fixture window part F builds on the host: a definition frozen from the checkout like any window's, and an
exploration snapshot the runner loads."""
import stat

import pandas as pd
import pytest

from tests.checkouts import ROOT


def storage(tmp_path):
    for stage in ("exploration", "confirmation"):
        (tmp_path / "binance" / stage).mkdir(parents=True)
    return tmp_path / "binance"


def test_the_fixture_window_freezes_from_the_checkout_and_its_snapshot_loads_as_its_search_only_form(tmp_path, capsys):
    from scripts.build_fixture_window import WINDOW_ID, main
    from swarms.trading.code_versions import code_version
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.snapshots import _public_definition
    from swarms.trading.window_manifest import WindowDefinition

    root = storage(tmp_path)
    main(["--storage-root", str(root), "--source-root", str(ROOT)])
    printed = capsys.readouterr().out.splitlines()
    (_, definition_path, definition_sha256), (*_, version), (*_, snapshot, manifest_sha256) = (
        line.split() for line in printed)
    assert definition_path == str(root / "confirmation" / f"{WINDOW_ID}.json")
    assert snapshot == str(root / "exploration" / WINDOW_ID)
    definition = WindowDefinition.load(definition_path, expected_sha256=definition_sha256, source_root=ROOT)
    assert (definition.window_id, definition.code_version, version) == (WINDOW_ID, code_version(ROOT),
                                                                        code_version(ROOT))
    assert [bound.date().isoformat() for bound in (definition.search_start, definition.holdout_start,
                                                   definition.cutoff)] == ["2024-02-01", "2024-03-01", "2025-03-01"]
    assert len(definition.symbol_map) == 42 and not definition.settings.allocation_enabled
    exploration = ExplorationData(snapshot, expected_sha256=manifest_sha256, source_root=ROOT)
    assert exploration.manifest.definition.sha256 == _public_definition(definition).sha256
    assert stat.S_IMODE((root / "confirmation" / f"{WINDOW_ID}.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((root / "exploration" / WINDOW_ID).stat().st_mode) == 0o750
    assert {stat.S_IMODE(path.stat().st_mode) for path in (root / "exploration" / WINDOW_ID).iterdir()} == {0o640}
    with pytest.raises(FileExistsError):
        main(["--storage-root", str(root), "--source-root", str(ROOT)])


def test_the_fixture_window_relaunches_a_coin_inside_its_holdout_that_its_search_never_sees_and_has_brackets(tmp_path):
    from scripts.build_fixture_window import HOLDOUT_START, build
    from tests.fixture_window import RELAUNCH, RELAUNCHED

    _, definition, _, manifest = build(storage(tmp_path), ROOT)
    records = {record.symbol: record for record in definition.symbol_map}
    earlier, relaunch = records[RELAUNCHED], records[RELAUNCH]
    assert relaunch.archive_symbol == RELAUNCHED and relaunch.instrument_id != earlier.instrument_id
    assert pd.Timestamp(HOLDOUT_START) < earlier.delisted_at < earlier.final_archive_day <= relaunch.listed_at
    public = {record.symbol: record for record in manifest.definition.symbol_map}
    assert RELAUNCH not in public and (public[RELAUNCHED].delisted_at, public[RELAUNCHED].final_archive_day) == (None, None)
    rates = [tier.rate for tier in definition.maintenance_tiers]
    assert len(rates) > 1 and rates == sorted(rates) and definition.maintenance_tiers[0].notional_cap is not None


def test_the_fixture_windows_paper_cutoff_and_sudoers_lines_are_its_own():
    from scripts.build_fixture_window import HOLDOUT_START, WINDOW_ID

    sudoers = (ROOT / "host" / "sudoers").read_text()
    assert sudoers.count("/usr/local/bin/schwarma-ask ") == 12 and sudoers.count(f" {WINDOW_ID}\n") == 6
    assert HOLDOUT_START < "2025-10-01", "the fixture's paper cutoff stays before window 1's"
