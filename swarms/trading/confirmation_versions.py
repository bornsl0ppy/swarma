"""Confirmation's side of a window's later code versions (5.1 "Versions and the queue", 5.7 of the phase 9 brief).

A read runs under its candidate's recorded code version or an approved repair of it, so every other new version takes
effect only at a campaign boundary: an operator pause in effect, no campaign running and every candidate read, while
the approval holds both the runner lock and the confirmation lock. A repair is the exception, since the read it repairs
is still pending: it takes effect at a campaign boundary while that read stays blocked by the breaker and the queue
waits behind it. Before that, a repair must reproduce every earlier result: its maintenance campaign re-scores its
seeded sample identically, and the sealed verifier replays every read the read itself decided, through the service's
live read, to its recorded terminal record. Nothing here or in what it imports is confirmation code, so a repair can't
change the checks of its own approval.
"""
from contextlib import contextmanager
import json
import re
import subprocess

from swarms.trading.confirmation_records import READ_OUTCOMES, record_sha256
from swarms.trading.loop.backtests import CampaignSpan, SnapshotBacktests, judge
from swarms.trading.run_summary import research_payload
from swarms.trading.snapshots import _public_definition

SEALED_VERIFIER = ("--slice=schwarma.slice", "--wait", "--pipe", "--collect", "--quiet", "-p", "User=schwarma-confirm",
                   "-p", "PrivateNetwork=yes", "-p", "IPAddressDeny=any", "-p", "RestrictAddressFamilies=AF_UNIX",
                   "-p", "TemporaryFileSystem=/dev/shm:mode=1777", "-p", "TemporaryFileSystem=/run",
                   "-p", "ProtectSystem=strict", "-p", "ProtectHome=yes", "-p", "PrivateTmp=yes",
                   "-p", "PrivateIPC=yes", "-p", "NoNewPrivileges=yes", "-p", "MemoryMax=40G", "-p", "CPUWeight=20",
                   "-p", "IOWeight=20",
                   "-E", "PYTHONDONTWRITEBYTECODE=1", "-E", "OPENBLAS_NUM_THREADS=1", "-E", "OMP_NUM_THREADS=1")
UNREADABLE_REPLAY = "the sealed verifier wrote something other than a digest or null per requested read"
_DIGEST = re.compile("[0-9a-f]{64}")


class NotAtBoundary(RuntimeError):
    pass


@contextmanager
def campaign_boundary(open_store, open_reads, *, window_id, definition_sha256, repair):
    """Hold the window at a campaign boundary, with the runner lock and the confirmation lock, while the caller
    activates a new code version; refuse when the window isn't at one. It yields the owner's store and reads."""
    store, reads = open_store(), open_reads()
    try:
        store.claim_runner(window_id=window_id, definition_sha256=definition_sha256)
        reads.claim()
        problems = []
        if "operator" not in store.active_pauses(window_id):
            problems.append("no operator pause is in effect: send /pause and wait for the running campaign to end")
        ended = store.campaign_ends(window_id)
        problems += [f"campaign {campaign.declaration['number']} has not ended"
                     for campaign in store.cap_campaigns(window_id)
                     if "number" in campaign.declaration and campaign.id not in ended]
        if repair:
            try:
                reads.blocked(window_id)
            except ValueError as error:
                problems.append(f"a repair takes effect while the read it repairs is blocked, and {error}")
        elif unread := reads.unread(window_id):
            problems.append(f"candidates wait for their holdout read: {', '.join(unread)}")
        if problems:
            raise NotAtBoundary(f"{window_id} is not at a campaign boundary: " + "; ".join(problems))
        yield store, reads
    finally:
        reads.close()
        store.close()


def sealed_verifier_command(source_root, storage_root) -> list[str]:
    """The sealed verifier as a transient unit with the confirmation unit's sandbox but its ledger socket:
    schwarma-confirm, the one user that reads the confirmation snapshot, on the deployed checkout's code, with no
    network, an empty /run and so no ledger socket, a private empty /dev/shm, and every other file read-only."""
    return ["/usr/bin/systemd-run", *SEALED_VERIFIER, "-p", f"WorkingDirectory={source_root}",
            "-p", f"ReadOnlyPaths={storage_root}", f"{source_root}/.venv/bin/python", "-m",
            "swarms.trading.confirmation_replay"]


def sealed_verifier(command, *, cwd=None):
    """A launch of the sealed verifier: given a request, the digest or null it wrote for each requested read. Anything
    else refuses the replay with a fixed message, since the replayed confirmation code could have written it."""
    def launch(request) -> dict[str, str | None]:
        completed = subprocess.run(command, cwd=cwd, input=json.dumps(request).encode(), capture_output=True)
        if completed.returncode:
            raise ValueError(f"the sealed verifier ended with exit status {completed.returncode} and no replay")
        try:
            report = json.loads(completed.stdout)
        except ValueError:
            report = None
        digests = report["digests"] if isinstance(report, dict) and set(report) == {"digests"} else None
        if not (isinstance(digests, dict) and set(digests) == {read["trial"] for read in request["reads"]}
                and all(digest is None or isinstance(digest, str) and _DIGEST.fullmatch(digest)
                        for digest in digests.values())):
            raise ValueError(UNREADABLE_REPLAY)
        return digests
    return launch


def replay_problems(reads, window_id, *, exploration, confirmation, launch) -> list[str]:
    """Why the deployed code doesn't reproduce the window's recorded reads: the sealed verifier replays every read whose
    outcome the read itself decided, passed or failed, and each must give the digest of its recorded terminal record:
    outcome, checks with their numbers, preflight evidence, delisting fallbacks and sealed payload digest. A
    failed_data, lost or expired read keeps its recorded outcome and isn't replayed, and neither is a read the
    preflight refused before a refusal stopped the attempt (2026-11-07): it never ran, and its replay would run it on
    the holdout for the first time. Only trial ids leave the comparison."""
    recorded = {result.trial_id: record_sha256(result.outcome, result.checks, result.payload_sha256)
                for result in reads.results(window_id)
                if result.outcome in READ_OUTCOMES and result.checks["preflight"]["admitted"]}
    if not recorded:
        return []
    declared = {declaration.trial_id: declaration.identity for declaration in reads.declarations(window_id)}
    snapshots = {(reads.candidate(trial_id).manifest_sha256, declared[trial_id].confirmation_manifest_sha256)
                 for trial_id in recorded}
    if len(snapshots) > 1:
        return [f"{window_id}'s reads ran on {len(snapshots)} pairs of snapshots, and the sealed verifier replays one"]
    ((exploration_sha256, confirmation_sha256),) = snapshots
    replayed = launch({"exploration": str(exploration), "exploration_sha256": exploration_sha256,
                       "confirmation": str(confirmation), "confirmation_sha256": confirmation_sha256,
                       "reads": [reads.candidate_trial(trial_id).payload() for trial_id in recorded]})
    return [f"the replay of {trial_id} did not reproduce its recorded result"
            for trial_id, digest in recorded.items() if replayed.get(trial_id) != digest]


def rescore_problems(store, window_id, code_version, commit, *, every=None, command="check on the repair") -> list[str]:
    """Why a repair's maintenance campaign, which scripts/code_version.py check declares and runs, doesn't prove its
    seeded sample re-scores identically under the candidate: the one campaign declared for this code version, at this
    commit and with the seed its digest gives, must hold exactly one completed re-score of each sampled trial and none
    of another, each replaying its trial's spec and coin at the candidate's commit to the trial's research payload.
    Given `every`, the trials a refreeze must reproduce, its sample must be exactly those."""
    campaigns = [campaign for campaign in store.campaigns(window_id) if campaign.kind == "maintenance"
                 and campaign.declaration.get("candidate_code_version") == code_version]
    if not campaigns:
        return [f"no maintenance campaign of {window_id} re-scored a sample under {code_version}: run "
                f"scripts/code_version.py {command} first"]
    if len(campaigns) > 1:
        return [f"{len(campaigns)} maintenance campaigns of {window_id} re-scored a sample under {code_version}"]
    campaign = campaigns[0]
    declaration, problems = campaign.declaration, []
    if declaration.get("candidate_commit") != commit:
        problems.append(f"maintenance campaign {campaign.id} re-scored commit {declaration.get('candidate_commit')}, "
                        f"not the candidate's {commit}")
    if declaration.get("seed") != int(code_version[:16], 16):
        problems.append(f"maintenance campaign {campaign.id}: its seed is not the one the candidate's code version "
                        "gives")
    sample = declaration.get("sample") if isinstance(declaration.get("sample"), list) else []
    if not sample:
        problems.append(f"maintenance campaign {campaign.id}: it declares no sample")
    if every is not None and sorted(sample) != sorted(every):
        problems.append(f"maintenance campaign {campaign.id} re-scored {len(sample)} trials, not the window's "
                        f"{len(every)} completed trials")
        sample = sorted(set(sample) | set(every))
    rescores = {}
    for rescore in store.campaign_trials(campaign.id):
        rescores.setdefault(rescore.rescore_of, []).append(rescore)
    originals = {trial.id: trial for trial in store.trial_records(list(rescores))}
    for trial_id in sample:
        found = rescores.get(trial_id, [])
        if len(found) != 1:
            problems.append(f"{len(found)} re-scores of {trial_id}" if found else f"no re-score of {trial_id}")
            continue
        (rescore,), original = found, originals[trial_id]
        if (rescore.spec, rescore.symbol) != (original.spec, original.symbol):
            problems.append(f"the re-score of {trial_id} replays another spec or coin than its trial")
        elif rescore.status != "completed":
            problems.append(f"the re-score of {trial_id} " + ("is pending" if rescore.status is None else "failed"))
        elif rescore.summary.get("commit") != commit:
            problems.append(f"the re-score of {trial_id} ran at commit {rescore.summary.get('commit')}, not the "
                            f"candidate's {commit}")
        elif _canonical(research_payload(rescore.summary)) != _canonical(research_payload(original.summary)):
            problems.append(f"the re-score of {trial_id} differs from its recorded research payload")
    problems += [f"the re-score of {trial_id} re-scores no sampled trial"
                 for trial_id in sorted(set(rescores) - set(sample))]
    return problems


def refreeze_problems(store, window_id, code_version, commit, approved_versions) -> list[str]:
    """Why a refreeze's maintenance campaign, which scripts/code_version.py refreeze declares and runs, doesn't prove
    that every completed trial of the window's campaigns under its approved code versions re-scores identically under
    the refreeze."""
    every = store.completed_trial_ids([campaign.id for campaign in store.campaigns(window_id)
                                       if campaign.kind == "exploration"
                                       and campaign.declaration.get("code_version") in approved_versions])
    if not every:
        return [f"{window_id} has no completed trial under an approved code version to re-score"]
    return rescore_problems(store, window_id, code_version, commit, every=every, command="refreeze")


def verdict_problems(store, window_id, exploration, definition, approved_versions) -> list[str]:
    """Why the deployed code doesn't reproduce the window's recorded verdicts on `exploration`, the snapshot a
    refreeze's re-scores ran on: it must be a snapshot of the refreeze's definition, and every ended campaign under the
    approved code versions that recorded a verdict must judge again, its span's reference portfolios computed there, to
    that verdict at its frozen trial count, with the same candidates and their dated alpha. A campaign that ended on an
    error recorded no verdict to reproduce, and a reference change that left every recorded number equal wouldn't show
    here: the reference portfolios' frozen oracle tests guard that."""
    if exploration.manifest.definition.sha256 != _public_definition(definition).sha256:
        return [f"the re-scores ran on a snapshot of another definition than {definition.sha256}"]
    backtests, ends, problems = SnapshotBacktests(exploration), store.campaign_ends(window_id), []
    for campaign in store.campaigns(window_id):
        end = ends.get(campaign.id)
        if (campaign.kind != "exploration" or campaign.declaration.get("code_version") not in approved_versions
                or end is None or not end.verdict or "gates" not in end.verdict):
            continue
        judged = judge(store.campaign_trials(campaign.id), store.batches(campaign.id),
                       backtests.references(CampaignSpan.of(campaign)), end.trial_count, settings=definition.settings,
                       provenance={name: campaign.declaration.get(name)
                                   for name in ("code_version", "manifest_sha256", "roles_sha256")})
        handed = [_handoff(candidate) for candidate in judged.candidates]
        recorded = [_handoff(candidate) for candidate in store.candidates(campaign.id)]
        if _canonical(judged.record) != _canonical(end.verdict) or _canonical(handed) != _canonical(recorded):
            problems.append(f"campaign {campaign.declaration.get('number', campaign.id)} judges to another verdict "
                            "than it recorded")
    return problems


def _handoff(candidate):
    return {"trial_id": candidate.trial_id, "hypothesis_id": candidate.hypothesis_id, "exposures": candidate.exposures,
            "alpha": candidate.alpha, "dsr": candidate.dsr, "pbo": candidate.pbo}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
