import argparse
import json
from pathlib import Path

from swarms.trading.code_versions import code_version
from swarms.trading.protocol_simulator import run_simulation
from swarms.trading.window_manifest import WindowDefinition


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a simulation model on the simulation window's settings. The "
                                                 "report is what scripts/freeze_window.py --admit reads.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--window-manifest", type=Path, required=True,
                        help="the simulation window scripts/freeze_window.py --simulation froze")
    parser.add_argument("--window-sha256", required=True)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Simulation report already exists: {args.output}")
    definition = WindowDefinition.load(args.window_manifest, expected_sha256=args.window_sha256,
                                       source_root=args.source_root, simulation=True)
    if code_version(args.source_root) != definition.code_version:
        raise ValueError("The simulator's checkout is not the code version its window definition froze")

    def progress(phase, scenario, completed, total):
        print(f"{phase} {scenario}: {completed}/{total}", flush=True)

    report = run_simulation(json.loads(args.manifest.read_text()), args.workers, progress,
                            settings=definition.settings)
    report["window_sha256"] = definition.sha256
    with args.output.open("x") as destination:
        destination.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"policy_accepted={report['policy_accepted']} "
          f"selected_policy={report['calibration']['selected_policy']}", flush=True)


if __name__ == "__main__":
    main()
