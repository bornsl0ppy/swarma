import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from swarms.trading.code_versions import code_version
from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.protocol_simulator import InadmissibleReport, admitted_policy
from swarms.trading.window_manifest import WindowDefinition, canonical_bytes, hash_data_code

ADMISSION_MODEL = "plans/protocol-simulation-model-v8.json"
FROZEN = ("settings", "data_code_hashes", "code_version", "calibration_admission")
SIMULATION_INPUTS = {
    "window_id": "protocol-simulation", "venue": "binance", "search_start": "2020-01-01T00:00:00Z",
    "holdout_start": "2025-10-01T00:00:00Z", "cutoff": "2026-10-01T00:00:00Z",
    "symbol_map": [{"symbol": "SIMUSDT", "instrument_id": "synthetic-sim-perp", "base_asset": "SIM",
                    "quote_asset": "USDT", "margin_asset": "USDT", "contract_type": "PERPETUAL",
                    "underlying_type": "COIN", "listed_at": "2020-01-01T00:00:00Z"}],
    "input_starts": [], "currency_per_capital_unit": 100000.,
    "maintenance_tiers": [{"units": "USDT", "notional_cap": None, "rate": .005, "cumulative_amount": 0.}],
    "delisting_fallback": "last_mark_with_flag",
}


def checkout_settings(source_root):
    return ProtocolSettings.load(Path(source_root) / "plans" / "protocol-settings.json")


def freeze(inputs_path, source_root, report=None):
    return freeze_inputs(json.loads(Path(inputs_path).read_text()), source_root, report)


def freeze_inputs(inputs, source_root, report=None):
    """A window frozen from its inputs and the checkout. With a simulation report that admits allocation the settings
    keep it and the definition records the report's hash; without one allocation is off (D21)."""
    if set(FROZEN) & set(inputs):
        raise ValueError("Window inputs cannot carry settings, data code hashes or a code version, nor a calibration "
                         "admission; freezing adds them from the checkout")
    settings = checkout_settings(source_root)
    if report is None:
        settings = ProtocolSettings.model_validate(settings.model_dump() | {"allocation_enabled": False,
                                                                            "forward_confidence": None})
        admission = None
    else:
        admission = admit(report, settings, source_root)
    return WindowDefinition.model_validate(inputs | {
        "settings": settings, "data_code_hashes": hash_data_code(source_root), "code_version": code_version(source_root),
        "calibration_admission": admission})


def admit(report, settings, source_root):
    """The SHA-256 of a simulation report that admits allocation at the settings' forward bound, checked against the
    checkout's committed v8 model and policy code; an InadmissibleReport otherwise."""
    content = Path(report).read_bytes()
    model = Path(source_root) / ADMISSION_MODEL
    if not model.is_file():
        raise InadmissibleReport(f"{ADMISSION_MODEL} is missing: a report is admitted only against the committed model")
    admitted_policy(json.loads(content), model=json.loads(model.read_text()), settings=settings,
                    source_root=source_root)
    return sha256(content).hexdigest()


def freeze_simulation(source_root):
    """The simulation window: the checkout's settings as declared, allocation included, for the simulator alone. It is
    never admitted, so no freeze, approval or binding of a real window accepts it."""
    return WindowDefinition.model_validate(SIMULATION_INPUTS | {
        "settings": checkout_settings(source_root), "data_code_hashes": hash_data_code(source_root),
        "code_version": code_version(source_root)}, context={"simulation": True})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Freeze a window definition from its inputs, the checkout's protocol "
                                                 "settings, its data code hashes and its code version 1. Settings "
                                                 "that enable allocation freeze only with --admit (D21).")
    window = parser.add_mutually_exclusive_group(required=True)
    window.add_argument("--inputs", type=Path)
    window.add_argument("--simulation", action="store_true",
                        help="freeze the simulation window that scripts/simulate_protocol.py alone reads")
    parser.add_argument("--admit", type=Path, metavar="REPORT",
                        help="the simulation report whose accepted calibration and validation admit allocation")
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.simulation:
        if args.admit is not None:
            parser.error("a simulation window is never admitted")
        definition = freeze_simulation(args.source_root)
    else:
        settings = checkout_settings(args.source_root)
        if args.admit is None and settings.allocation_enabled:
            raise ValueError(f"The checkout's settings enable allocation at the {settings.forward_confidence:.0%} "
                             f"bound: a real window freezes with --admit and the simulation report that accepted it, "
                             f"or with allocation declared off (D21)")
        definition = freeze(args.inputs, args.source_root, args.admit)
    write_definition(args.output, definition)
    print(f"{args.output} {definition.sha256}")
    print(f"code version 1 {definition.code_version}")
    if definition.calibration_admission is not None:
        print(f"calibration admission {definition.calibration_admission}: allocation at the "
              f"{definition.settings.forward_confidence:.0%} bound with the "
              f"{definition.settings.forward_trailing_days}-day trailing record")


def write_definition(path, definition):
    """Write a frozen definition readable by its owner alone, never over an existing file."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
        output.write(canonical_bytes(definition))


if __name__ == "__main__":
    main()
