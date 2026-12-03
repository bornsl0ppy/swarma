from hashlib import sha256
import json

import pytest

from swarms.trading.protocol_settings import ProtocolSettings
from tests.checkouts import ROOT, copy_checkout

CODE_VERSION = "c" * 64
CALIBRATION_ADMISSION = "a" * 64


def data_checkout(root):
    from swarms.trading.window_manifest import DATA_CODE

    return copy_checkout(root, DATA_CODE)


def definition_data():
    from swarms.trading.window_manifest import hash_data_code

    return {
        "window_id": "fixture-2026", "venue": "binance",
        "search_start": "2024-01-01T00:00:00Z", "holdout_start": "2025-01-01T00:00:00Z",
        "cutoff": "2026-01-01T00:00:00Z", "currency_per_capital_unit": 100000.,
        "settings": ProtocolSettings.load("plans/protocol-settings.json").model_dump(),
        "symbol_map": [{"symbol": "AAAUSDT", "instrument_id": "aaa-perp",
                        "base_asset": "AAA", "quote_asset": "USDT", "margin_asset": "USDT",
                        "contract_type": "PERPETUAL", "underlying_type": "COIN",
                        "listed_at": "2023-01-01T00:00:00Z"}],
        "input_starts": [{"symbol": "AAAUSDT", "input": name, "start": "2023-01-01T00:00Z"}
                         for name in ("klines", "mark_prices", "premium_index", "funding", "metrics")],
        "maintenance_tiers": [{"units": "USDT", "notional_cap": 50000., "rate": .005, "cumulative_amount": 0.},
                              {"units": "USDT", "notional_cap": None, "rate": .01, "cumulative_amount": 250.}],
        "data_code_hashes": hash_data_code(ROOT), "code_version": CODE_VERSION,
        "delisting_fallback": "last_mark_with_flag", "calibration_admission": CALIBRATION_ADMISSION,
    }


def test_manifest_hash_binds_protocol_code_and_capital_denomination():
    from swarms.trading.window_manifest import WindowDefinition

    definition = WindowDefinition.model_validate(definition_data())
    restored = WindowDefinition.model_validate_json(definition.model_dump_json())
    assert restored.sha256 == definition.sha256
    for field, value in (("currency_per_capital_unit", 200000.), ("data_code_hashes", {"other.py": "b" * 64}),
                         ("code_version", "d" * 64)):
        changed = WindowDefinition.model_validate(definition_data() | {field: value})
        assert changed.sha256 != definition.sha256
    metadata = definition.execution_metadata()
    assert metadata["maintenance_margin_tiers"][0]["notional_cap"] == .5
    assert metadata["maintenance_margin_tiers"][1]["cumulative_amount"] == .0025


def test_manifest_rejects_short_holdout_unsafe_paths_and_mixed_tier_units():
    from swarms.trading.window_manifest import WindowDefinition

    data = definition_data()
    for change in ({"cutoff": "2025-07-01T00:00:00Z"}, {"data_code_hashes": {"../secret": "a" * 64}},
                   {"currency_per_capital_unit": 0}, {"holdout_start": "2025-01-01"}, {"version": 1}):
        with pytest.raises(ValueError):
            WindowDefinition.model_validate(data | change)
    data["maintenance_tiers"][0]["units"] = "capital"
    with pytest.raises(ValueError):
        WindowDefinition.model_validate(data)


def test_loading_a_window_rejects_modified_data_code_and_protocol_values(tmp_path):
    from swarms.trading.window_manifest import WindowDefinition, canonical_bytes

    root = data_checkout(tmp_path / "checkout")
    data = definition_data()
    definition = WindowDefinition.model_validate(data)
    path = tmp_path / "window.json"
    path.write_bytes(canonical_bytes(definition))
    assert WindowDefinition.load(path, expected_sha256=definition.sha256, source_root=root) == definition
    (root / "swarms/trading/execution.py").write_text("modified engine")
    with pytest.raises(ValueError, match="data code hash"):
        WindowDefinition.load(path, expected_sha256=definition.sha256, source_root=root)
    data["currency_per_capital_unit"] *= 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="definition hash"):
        WindowDefinition.load(path, expected_sha256=definition.sha256, source_root=root)


def test_freezing_records_exactly_the_data_code_of_the_checkout():
    from swarms.trading.window_manifest import DATA_CODE, hash_data_code

    hashes = hash_data_code(ROOT)
    assert list(hashes) == sorted(DATA_CODE)
    assert hashes == {relative: sha256((ROOT / relative).read_bytes()).hexdigest() for relative in DATA_CODE}


@pytest.mark.parametrize("change", ["engine", "dependency", "removed", "unrecorded", "runtime_script", "ledger_schema",
                                    "blocks", "new_runtime_module"])
def test_only_data_code_changes_refuse_a_frozen_window(tmp_path, change):
    from swarms.trading.window_manifest import WindowDefinition

    root = copy_checkout(tmp_path / "checkout")
    definition = WindowDefinition.model_validate(definition_data())
    definition.verify_data_code(root)
    if change == "engine":
        (root / "swarms/trading/execution.py").write_text("changed engine")
    elif change == "dependency":
        (root / "uv.lock").write_text("changed dependencies")
    elif change == "removed":
        (root / "swarms/trading/strategy_inputs.py").unlink()
    elif change == "unrecorded":
        hashes = dict(definition.data_code_hashes)
        hashes.pop("swarms/trading/causality.py")
        definition = WindowDefinition.model_validate(definition.model_dump() | {"data_code_hashes": hashes})
    elif change == "runtime_script":
        (root / "scripts/approve.py").write_text("changed approval script")
    elif change == "ledger_schema":
        (root / "supabase/migrations/20261011000000_trial_ledger.sql").write_text("changed schema")
    elif change == "blocks":
        (root / "swarms/trading/block_features.py").write_text("changed blocks")
    else:
        (root / "swarms/trading/new_feature.py").write_text("new runtime module")
    if change in ("engine", "dependency", "removed", "unrecorded"):
        with pytest.raises(ValueError, match="data code (inventory|hash)|missing"):
            definition.verify_data_code(root)
    else:
        definition.verify_data_code(root)


def test_data_code_under_a_symlink_directory_is_refused(tmp_path):
    from swarms.trading.window_manifest import WindowDefinition

    root = data_checkout(tmp_path / "source")
    definition = WindowDefinition.model_validate(definition_data())
    outside = tmp_path / "outside"
    (root / "swarms/trading").rename(outside)
    (root / "swarms/trading").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        definition.verify_data_code(root)


@pytest.mark.parametrize("delay", [1., 60.])
def test_frozen_settings_reject_bar_publication_delays(delay):
    from swarms.trading.window_manifest import WindowDefinition

    data = definition_data()
    data["settings"] = data["settings"] | {"bar_delay_seconds": delay}
    with pytest.raises(ValueError, match="bar publication delay"):
        ProtocolSettings.model_validate(data["settings"])
    with pytest.raises(ValueError, match="bar publication delay"):
        WindowDefinition.model_validate(data)


def _with(path, value):
    data = definition_data()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


@pytest.mark.parametrize("data", [
    _with(("maintenance_tiers", 1, "effective_at"), "2024-06-01T00:00:00+01:00"),
    _with(("input_starts", 0, "start"), "2023-01-01T00:00:00+01:00"),
    definition_data() | {"search_start": "2024-01-01T01:00:00Z", "holdout_start": "2025-01-01T01:00:00Z",
                         "cutoff": "2026-01-01T01:00:00Z"},
    _with(("data_code_hashes",), {"swarms/trading/execution.py": "A" * 64}),
    _with(("data_code_hashes",), {"swarms\\trading\\execution.py": "a" * 64}),
    _with(("search_start",), "2025-01-01T00:00:00Z"),
    _with(("search_start",), "2019-12-01T00:00:00Z"),
    _with(("input_starts",), definition_data()["input_starts"] + definition_data()["input_starts"][:1]),
    _with(("input_starts",), definition_data()["input_starts"] + [{"symbol": "ZZZUSDT", "input": "klines", "start": "2023-01-01T00:00Z"}]),
    _with(("code_version",), "C" * 64),
    _with(("symbol_map",), definition_data()["symbol_map"] * 2),
], ids=["tier_offset", "input_start_offset", "bound_not_midnight", "uppercase_hash", "backslash_path", "empty_search",
        "before_archives", "duplicate_input_start", "unknown_input_symbol", "uppercase_code_version", "duplicate_symbol"])
def test_window_definitions_reject_ambiguous_clocks_hashes_and_inventories(data):
    from swarms.trading.window_manifest import WindowDefinition

    with pytest.raises(ValueError):
        WindowDefinition.model_validate(data)


def test_execution_metadata_carries_the_window_identity_and_delisting_fallback():
    from swarms.trading.window_manifest import WindowDefinition

    definition = WindowDefinition.model_validate(definition_data())
    metadata = definition.execution_metadata()
    assert metadata["window_sha256"] == definition.sha256
    assert metadata["delisting_fallback"] == "last_mark_with_flag"
    assert metadata["currency_per_capital_unit"] == 100000.


def test_allocation_at_a_forward_bound_needs_the_calibration_admission_its_freeze_recorded():
    from swarms.trading.window_manifest import WindowDefinition

    data = definition_data()
    admitted = WindowDefinition.model_validate(data)
    assert admitted.settings.allocation_enabled and admitted.calibration_admission == CALIBRATION_ADMISSION
    assert WindowDefinition.model_validate(data | {"calibration_admission": "d" * 64}).sha256 != admitted.sha256
    with pytest.raises(ValueError, match="needs a calibration admission"):
        WindowDefinition.model_validate(data | {"calibration_admission": None})
    switched_off = data["settings"] | {"allocation_enabled": False, "forward_confidence": None}
    unadmitted = WindowDefinition.model_validate(data | {"settings": switched_off, "calibration_admission": None})
    assert not unadmitted.settings.allocation_enabled and unadmitted.calibration_admission is None
    with pytest.raises(ValueError, match="calibration admission without allocation"):
        WindowDefinition.model_validate(data | {"settings": switched_off})
    with pytest.raises(ValueError):
        WindowDefinition.model_validate(data | {"calibration_admission": "D" * 64})


def test_only_the_simulation_path_reads_a_window_that_allocates_without_an_admission(tmp_path):
    from swarms.trading.window_manifest import WindowDefinition, canonical_bytes

    root = data_checkout(tmp_path / "checkout")
    simulated = WindowDefinition.model_validate(definition_data() | {"window_id": "protocol-simulation",
                                                                     "calibration_admission": None},
                                                context={"simulation": True})
    assert simulated.settings.allocation_enabled
    path = tmp_path / "simulation.json"
    path.write_bytes(canonical_bytes(simulated))
    assert WindowDefinition.load(path, expected_sha256=simulated.sha256, source_root=root, simulation=True) == simulated
    with pytest.raises(ValueError, match="needs a calibration admission"):
        WindowDefinition.load(path, expected_sha256=simulated.sha256, source_root=root)
    with pytest.raises(ValueError, match="simulation window is never admitted"):
        WindowDefinition.model_validate(definition_data(), context={"simulation": True})
