import argparse
from pathlib import Path

from swarms.trading.binance_archives import BinanceArchives
from swarms.trading.window_builder import build_window
from swarms.trading.window_manifest import WindowDefinition


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build an immutable Binance research snapshot from a frozen definition.")
    parser.add_argument("--definition", type=Path, required=True)
    parser.add_argument("--definition-sha256", required=True)
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    parser.add_argument("--stage", choices=("exploration", "confirmation"), required=True)
    parser.add_argument("--storage-root", type=Path, default=Path("/var/lib/schwarma/data/historical/binance"))
    parser.add_argument("--forward-end")
    parser.add_argument("--download-concurrency", type=int, default=8, help="archive files downloading at once")
    args = parser.parse_args(argv)
    definition = WindowDefinition.load(args.definition, expected_sha256=args.definition_sha256, source_root=args.source_root)
    destination = args.storage_root / args.stage / definition.window_id
    archives = BinanceArchives(args.storage_root / "cache", concurrency=args.download_concurrency)
    manifest = build_window(destination, definition, archives, stage=args.stage, source_root=args.source_root, forward_end=args.forward_end)
    print(f"{destination / 'manifest.json'} {manifest.sha256}")


if __name__ == "__main__":
    main()
