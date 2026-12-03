"""Build the fixture window part F's campaigns run on: a frozen definition and an exploration snapshot of the
committed synthetic fixture (tests/fixtures/research_window.zip), never market data.

    python -m scripts.build_fixture_window --storage-root /srv/schwarma/data/historical/binance

Run it as schwarma-confirm, the window builder, from /opt/schwarma. It freezes fixture-2026 as freeze_window freezes a
window, from this checkout's protocol settings, data code and code version, writes the definition into the
confirmation stage (0600) and the exploration snapshot beside the real windows', where schwarma-explore reads it, and
never overwrites either. It prints what approving, binding and running the window need. The fixture's search period is
February 2024 and its holdout starts on 2024-03-01, which is also its paper cutoff.
"""
import argparse
from pathlib import Path

from scripts.freeze_window import freeze_inputs, write_definition
from swarms.trading.snapshots import write_snapshot
from swarms.trading.universe import build_eligibility
from tests.fixture_window import load_fixture_window

WINDOW_ID = "fixture-2026"
SEARCH_START, HOLDOUT_START, CUTOFF = "2024-02-01T00:00:00Z", "2024-03-01T00:00:00Z", "2025-03-01T00:00:00Z"
TABLES = ("klines", "mark_prices", "funding", "premium_index", "metrics")
MAINTENANCE_TIERS = [{"units": "USDT", "notional_cap": 50000., "rate": .005, "cumulative_amount": 0.},
                     {"units": "USDT", "notional_cap": None, "rate": .01, "cumulative_amount": 250.}]


def fixture_inputs(metadata) -> dict:
    """The fixture window's inputs, as plans/window-1.json holds window 1's: every synthetic contract as a USDT
    perpetual with its listing, delisting and settlement, and a relaunch with the archive symbol it shares."""
    symbol_map = [{"symbol": symbol, "instrument_id": symbol.lower(), "base_asset": symbol.split("USDT")[0],
                   "quote_asset": "USDT", "margin_asset": "USDT", "contract_type": "PERPETUAL",
                   "underlying_type": "COIN", "listed_at": info["listed_at"], "delisted_at": info["delisted_at"],
                   "settlement_price": info.get("settlement_price"), "settlement_source": info.get("settlement_source"),
                   "archive_symbol": info.get("archive_symbol"), "final_archive_day": info.get("final_archive_day")}
                  for symbol, info in metadata["symbols"].items()]
    return {"window_id": WINDOW_ID, "venue": "binance", "search_start": SEARCH_START, "holdout_start": HOLDOUT_START,
            "cutoff": CUTOFF, "currency_per_capital_unit": 100000., "symbol_map": symbol_map, "input_starts": [],
            "maintenance_tiers": MAINTENANCE_TIERS, "delisting_fallback": "last_mark_with_flag"}


def build(storage_root, source_root):
    """Freeze the fixture window and write its definition and exploration snapshot; both paths, the definition and the
    snapshot's manifest."""
    fixture = load_fixture_window()
    definition = freeze_inputs(fixture_inputs(fixture.metadata), source_root)
    definition_path = Path(storage_root) / "confirmation" / f"{WINDOW_ID}.json"
    snapshot = Path(storage_root) / "exploration" / WINDOW_ID
    for path in (definition_path, snapshot):
        if path.exists():
            raise FileExistsError(path)
    tables = {name: fixture.tables[name] for name in TABLES}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start=SEARCH_START,
                                              end=HOLDOUT_START, settings=definition.settings)
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]
    manifest = write_snapshot(snapshot, definition, tables, stage="exploration")
    write_definition(definition_path, definition)
    return definition_path, definition, snapshot, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Freeze the synthetic fixture window and build its exploration "
                                                 "snapshot for part F's campaigns.")
    parser.add_argument("--storage-root", type=Path, required=True,
                        help="the data root holding the exploration and confirmation stages")
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    definition_path, definition, snapshot, manifest = build(args.storage_root, args.source_root)
    print(f"definition {definition_path} {definition.sha256}")
    print(f"code version 1 {definition.code_version}")
    print(f"exploration snapshot {snapshot} {manifest.sha256}")


if __name__ == "__main__":
    main()
