from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import pytest

from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.window_manifest import WindowDefinition, hash_data_code
from tests.checkouts import copy_checkout
from tests.test_window_manifest import definition_data


def checkout(root, allocation=False):
    """A checkout with the fixture window's inputs, whose settings declare allocation off unless `allocation`."""
    copy_checkout(root)
    (root / "plans").mkdir()
    shutil.copy("plans/protocol-settings.json", root / "plans" / "protocol-settings.json")
    if not allocation:
        settings = ProtocolSettings.load("plans/protocol-settings.json").model_dump()
        (root / "plans" / "protocol-settings.json").write_text(json.dumps(
            settings | {"allocation_enabled": False, "forward_confidence": None}))
    inputs = {key: value for key, value in definition_data().items()
              if key not in ("settings", "data_code_hashes", "code_version", "calibration_admission")}
    (root / "plans" / "window.json").write_text(json.dumps(inputs))
    return root


def test_freezing_hashes_the_checkout_and_writes_a_private_definition_that_loads(tmp_path, capsys):
    from scripts.freeze_window import main
    from swarms.trading.code_versions import code_version

    root = checkout(tmp_path / "checkout")
    output = tmp_path / "window.json"
    main(["--inputs", str(root / "plans" / "window.json"), "--source-root", str(root), "--output", str(output)])
    frozen, version = capsys.readouterr().out.splitlines()
    path, digest = frozen.split()
    assert path == str(output) and output.stat().st_mode & 0o777 == 0o600
    definition = WindowDefinition.load(output, expected_sha256=digest, source_root=root)
    assert definition.data_code_hashes == hash_data_code(root)
    assert version == f"code version 1 {code_version(root)}" == f"code version 1 {definition.code_version}"
    assert definition.settings == ProtocolSettings.load(root / "plans" / "protocol-settings.json")
    (root / "swarms/trading/strategy.py").write_text("changed runtime code")
    WindowDefinition.load(output, expected_sha256=digest, source_root=root)
    (root / "swarms/trading/execution.py").write_text("changed engine")
    with pytest.raises(ValueError, match="data code hash"):
        WindowDefinition.load(output, expected_sha256=digest, source_root=root)


def test_the_first_window_inputs_freeze_against_this_checkout_with_every_required_start_and_a_source_per_record():
    from scripts.freeze_window import freeze

    definition = freeze("plans/window-1.json", ".")
    bounds = (definition.search_start, definition.holdout_start, definition.cutoff)
    assert [bound.date().isoformat() for bound in bounds] == ["2020-01-01", "2025-10-01", "2026-10-01"]
    assert definition.currency_per_capital_unit == 100000 and not definition.settings.allocation_enabled
    records = {record.symbol: record for record in definition.symbol_map}
    starts = {(item.symbol, item.input) for item in definition.input_starts}
    assert all({(symbol, name) for name in ("klines", "mark_prices", "funding", "premium_index")} <= starts for symbol in records)
    for old, new in (("MATICUSDT", "POLUSDT"), ("RNDRUSDT", "RENDERUSDT"), ("FTMUSDT", "SUSDT"), ("LUNAUSDT", "1000LUNCUSDT")):
        assert records[new].predecessor_instrument_id == records[old].instrument_id
    assert records["1000LUNCUSDT"].multiplier == 1000 and "LUNA2USDT" in records
    sources = json.loads(Path("plans/window-1-sources.json").read_text())
    assert set(sources["records"]) == {record.instrument_id for record in definition.symbol_map}


def test_window_1_liquidates_every_contract_on_the_common_small_coin_brackets_binance_publishes():
    import pandas as pd

    from scripts.freeze_window import freeze
    from swarms.trading.execution import MarketData, _liquidation_price, run
    from tests.test_execution import market, signals

    definition = freeze("plans/window-1.json", ".")
    tiers = definition.execution_metadata()["maintenance_margin_tiers"]
    assert tiers == [{"units": "capital", "notional_cap": cap, "rate": rate, "cumulative_amount": amount}
                     for cap, rate, amount in ((.1, .05, 0.), (.6, .1, .005), (.7, .125, .02), (2.5, .1667, .04919),
                                               (25., .25, .25744), (50., .5, 6.50744))]
    full_size = definition.settings.concurrent_notional_budget
    assert full_size * definition.currency_per_capital_unit == 100_000
    stress = definition.settings.stress_fee_per_side
    for stake in (full_size / 1000, full_size / 9, full_size / 3, full_size):
        for side in (-1, 1):
            for paid_funding in (0., stake / 2, stake):
                position = {"side": side, "entry_price": 100., "stake": stake}
                _liquidation_price(position, tiers, stake)
                _liquidation_price(position, tiers, stake * (1 - stress) - paid_funding, exit_fee=stress)
    inputs = market()
    inputs["metadata"]["maintenance_margin_tiers"] = tiers
    inputs["mark_prices"].loc[inputs["mark_prices"].open_time == pd.Timestamp("2024-01-01T02:00Z"), "high"] = 180
    data = MarketData(**{key: inputs[key] for key in ("klines", "mark_prices", "funding", "eligibility", "metadata")})
    trade, = run(data, signals(("AAA", "2024-01-01T01:00Z", -1)), start=inputs["start"], end=inputs["end"], horizon=10,
                 settings=definition.settings).trades
    assert trade.stake == full_size and trade.exit_reason == "liquidation"
    assert trade.exit_price == pytest.approx(100 * (2 + .04919) / 1.1667)
    assert .7 < trade.exit_price / 100 < 2.5
    sources = json.loads(Path("plans/window-1-sources.json").read_text())
    assert "https://www.binance.com/en/futures/trading-rules/perpetual/leverage-margin" in sources["method"][10]
    assert "51 share this exact bracket list" in sources["method"][10]
    assert sources["retrieved"]["leverage_brackets"] == "2026-10-23T15:47:57Z"


def test_window_1_keeps_the_earlier_contracts_on_reused_archive_symbols_that_it_can_build_as_their_own_instruments():
    from scripts.freeze_window import freeze
    from swarms.trading.snapshots import _public_definition

    definition = freeze("plans/window-1.json", ".")
    records = {record.symbol: record for record in definition.symbol_map}
    relaunches = {record.archive_symbol: record for record in definition.symbol_map if record.archive_symbol}
    assert sorted(relaunches) == ["AERGOUSDT", "AIAUSDT", "CTKUSDT", "CVCUSDT", "CVXUSDT", "LITUSDT", "MAVIAUSDT", "SLPUSDT"]
    for symbol, relaunch in relaunches.items():
        earlier = records[symbol]
        assert relaunch.symbol == f"{symbol}-{relaunch.instrument_id.rsplit('-', 1)[1]}"
        assert earlier.instrument_id != relaunch.instrument_id
        assert earlier.delisted_at < earlier.final_archive_day <= relaunch.listed_at
    assert records["BTCSTUSDT"].instrument_id == "binance-usdm-btcstusdt-20210304"
    assert records["HEIUSDT"].predecessor_instrument_id == records["LITUSDT"].instrument_id
    public = {record.symbol: record for record in _public_definition(definition).symbol_map}
    assert {"LITUSDT-20251223", "AIAUSDT-20260120"}.isdisjoint(public)
    assert (public["LITUSDT"].final_archive_day, public["AIAUSDT"].delisted_at, public["AIAUSDT"].final_archive_day) == (
        None, None, None)
    sources = json.loads(Path("plans/window-1-sources.json").read_text())
    assert not any(question.startswith("Reused symbols") for question in sources["open_questions"])
    assert sorted(item["symbol"] for item in sources["excluded"] if "reused archive symbol" in item["reason"]) == [
        "BLZUSDT", "BNXUSDT", "BTCSTUSDT", "ICPUSDT", "MINAUSDT", "PUMPUSDT", "TLMUSDT"]


def test_window_1_positioning_metrics_start_no_earlier_than_december_2021_so_btc_skips_its_doubled_files():
    from scripts.freeze_window import freeze

    starts = {item.symbol: item.start for item in freeze("plans/window-1.json", ".").input_starts if item.input == "metrics"}
    assert starts["BTCUSDT"].isoformat() == "2021-12-01T00:00:00+00:00"
    assert min(starts.values()) == starts["BTCUSDT"]


def test_window_1_metrics_starts_never_move_past_archive_gaps_because_a_missing_day_reads_as_missing_slots():
    from scripts.freeze_window import freeze

    definition = freeze("plans/window-1.json", ".")
    listed = {record.symbol: record.listed_at for record in definition.symbol_map}
    late = [item.symbol for item in definition.input_starts
            if item.input == "metrics" and item.start > max(listed[item.symbol], datetime(2021, 12, 2, tzinfo=timezone.utc))]
    assert not late


def test_freezing_never_overwrites_a_definition_or_takes_settings_from_the_inputs(tmp_path):
    from scripts.freeze_window import main

    root = checkout(tmp_path / "checkout")
    output = tmp_path / "window.json"
    output.write_text("earlier definition")
    with pytest.raises(FileExistsError):
        main(["--inputs", str(root / "plans" / "window.json"), "--source-root", str(root), "--output", str(output)])
    assert output.read_text() == "earlier definition"
    inputs = json.loads((root / "plans" / "window.json").read_text())
    for frozen in ("settings", "data_code_hashes", "code_version", "calibration_admission"):
        (root / "plans" / "window.json").write_text(json.dumps(inputs | {frozen: definition_data()[frozen]}))
        with pytest.raises(ValueError, match="settings, data code hashes or a code version"):
            main(["--inputs", str(root / "plans" / "window.json"), "--source-root", str(root),
                  "--output", str(tmp_path / "new.json")])
    assert not (tmp_path / "new.json").exists()


def test_a_real_window_whose_settings_allocate_freezes_only_with_an_admitted_report(tmp_path):
    from scripts.freeze_window import main

    root = checkout(tmp_path / "checkout", allocation=True)
    with pytest.raises(ValueError, match="--admit"):
        main(["--inputs", str(root / "plans" / "window.json"), "--source-root", str(root),
              "--output", str(tmp_path / "window.json")])
    assert not (tmp_path / "window.json").exists()


def test_without_a_report_the_library_freeze_keeps_allocation_off(tmp_path):
    from scripts.freeze_window import freeze

    root = checkout(tmp_path / "checkout", allocation=True)
    definition = freeze(root / "plans" / "window.json", root)
    declared = ProtocolSettings.load(root / "plans" / "protocol-settings.json")
    assert declared.allocation_enabled and definition.calibration_admission is None
    assert definition.settings.model_dump() == declared.model_dump() | {"allocation_enabled": False,
                                                                        "forward_confidence": None}


def test_the_simulation_window_keeps_the_checkouts_allocation_unadmitted_and_only_the_simulator_reads_it(tmp_path, capsys):
    from scripts.freeze_window import main
    from swarms.trading.code_versions import code_version

    root = checkout(tmp_path / "checkout", allocation=True)
    output = tmp_path / "simulation.json"
    main(["--simulation", "--source-root", str(root), "--output", str(output)])
    frozen, version = capsys.readouterr().out.splitlines()
    digest = frozen.split()[1]
    simulated = WindowDefinition.load(output, expected_sha256=digest, source_root=root, simulation=True)
    assert simulated.settings == ProtocolSettings.load(root / "plans" / "protocol-settings.json")
    assert simulated.settings.allocation_enabled and simulated.calibration_admission is None
    assert (simulated.window_id, simulated.code_version) == ("protocol-simulation", code_version(root))
    assert version == f"code version 1 {code_version(root)}"
    with pytest.raises(ValueError, match="needs a calibration admission"):
        WindowDefinition.load(output, expected_sha256=digest, source_root=root)
    with pytest.raises(SystemExit):
        main(["--simulation", "--admit", str(tmp_path / "report.json"), "--source-root", str(root),
              "--output", str(tmp_path / "admitted.json")])
