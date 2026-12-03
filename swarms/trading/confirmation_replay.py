"""The sealed verifier of a repair version (5.7 of the phase 9 brief): it replays recorded holdout reads through the
read function the confirmation service hands its records, with the code it runs from, on each candidate's trial as
the records load it, and returns only one digest per read.

    python -m swarms.trading.confirmation_replay < request.json

scripts/approve.py starts it as schwarma-confirm without network, ledger socket, shared memory or writable snapshots
(confirmation_versions.sealed_verifier_command). The request names both snapshots with their manifest hashes and the
reads, each a candidate's trial as the records serialize it (confirmation_records.CandidateTrial). It writes
{"digests": {trial: digest or null}} on stdout and nothing else: each digest is of the read's terminal record
(confirmation_records.record_sha256): its outcome, every check's verdict and number, the preflight evidence, the
delisting fallbacks and the sealed payload digest. Its own output, error and
logging go nowhere before any confirmation code is imported, a read that raises gives null without its error, and
anything else ends it with exit 1 and no output, so no holdout number leaves it.
"""
import json
import logging
import os
from pathlib import Path
import sys

import swarms
from swarms.trading.confirmation_records import CandidateTrial, record_sha256, terminal_record

SOURCE_ROOT = Path(swarms.__file__).resolve().parents[1]


def digests(request) -> dict[str, str | None]:
    """Each requested read's terminal record digest under this code, or None for a read that raised."""
    from swarms.trading.confirmation_read import read_of
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData

    exploration = ExplorationData(request["exploration"], expected_sha256=request["exploration_sha256"],
                                  source_root=SOURCE_ROOT)
    confirmation = ConfirmationData(request["confirmation"], expected_sha256=request["confirmation_sha256"],
                                    source_root=SOURCE_ROOT)
    found = {}
    for payload in request["reads"]:
        candidate = CandidateTrial.of(payload)
        try:
            found[candidate.trial_id] = record_sha256(*terminal_record(read_of(candidate, exploration, confirmation)))
        except Exception:
            found[candidate.trial_id] = None
    return found


def main():
    report = os.fdopen(os.dup(1), "w")
    silent = os.open(os.devnull, os.O_WRONLY)
    for descriptor in (1, 2):
        os.dup2(silent, descriptor)
    logging.disable(logging.CRITICAL)
    report.write(json.dumps({"digests": digests(json.load(sys.stdin))}))
    report.close()


if __name__ == "__main__":
    main()
