from dataclasses import dataclass
from hashlib import sha256
import json
import random
import subprocess
import tomllib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from swarms.trading.blocks import registry
from swarms.trading.code_versions import Checkout, Commit, NotAdditive, additive_change, classify, module_file
from swarms.trading.run_summary import research_payload
from swarms.trading.store import RunDeclaration

SAMPLE_SIZE = 20
REVIEWS = "plans/block-reviews"
PURPOSE = "code version verification"
LAUNCHER = ("/usr/bin/sudo", "-n", "-u", "schwarma-verify", "--", "/usr/local/bin/schwarma-verify")


class CandidateRefused(ValueError):
    pass


class BlockFindings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    hard_coded_dates: str = Field(min_length=1)
    hard_coded_coins: str = Field(min_length=1)
    fitted_thresholds: str = Field(min_length=1)


class BlockReview(BaseModel):
    """The operator's D13 review of a new block module: the source read, what each block holds, the decision."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    module: str
    module_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    decision: Literal["approved", "declined"]
    blocks: dict[str, BlockFindings] = Field(min_length=1)


def review_path(module) -> str:
    return f"{REVIEWS}/{module}.toml"


def reviewed_blocks(candidate_files, modules) -> dict[str, set[str]]:
    """Each new module's reviewed block names; every review approves exactly the module source the candidate holds."""
    reviewed, problems = {}, []
    for module in modules:
        try:
            review = BlockReview.model_validate(tomllib.loads(candidate_files.read(review_path(module)).decode()))
        except ValueError as error:
            problems.append(f"{module} has no valid review at {review_path(module)}: {error}")
            continue
        source = candidate_files.read(module_file(module))
        if review.module != module or review.module_sha256 != sha256(source).hexdigest():
            problems.append(f"the review at {review_path(module)} is not of the module source the candidate holds")
        elif review.decision != "approved":
            problems.append(f"the operator declined {module}")
        else:
            reviewed[module] = set(review.blocks)
    if problems:
        raise CandidateRefused("; ".join(problems))
    return reviewed


def candidate_process(candidate_root, module, *arguments, request=None):
    """A module of the candidate checkout run as schwarma-verify through its root-owned launcher, which sudoers allows
    per module: no secret, no ledger role, no sudo rule and, inside the check's unit, no network. Its JSON output."""
    completed = subprocess.run([*LAUNCHER, module], env={}, capture_output=True, text=True, input=json.dumps({
        "candidate_root": str(candidate_root), "arguments": list(arguments),
        "input": None if request is None else json.dumps(request)}))
    if completed.returncode:
        raise CandidateRefused(f"{module} failed on the candidate: {completed.stderr.strip()[-2000:]}")
    return json.loads(completed.stdout)


def check_lookahead(candidate_root, reviewed) -> None:
    """The D29 checks on every new block, run on the candidate code; the registry gains exactly the reviewed blocks."""
    report = candidate_process(candidate_root, "swarms.trading.block_lookahead", *reviewed)
    approved = set(registry())
    added = {name for blocks in report["modules"].values() for name in blocks}
    problems = []
    for module, names in reviewed.items():
        checked = report["modules"][module]
        if set(checked) != names:
            problems.append(f"{module} defines the blocks {sorted(checked)}, its review covers {sorted(names)}")
        problems += [f"{name} fails the lookahead checks: {failure}"
                     for name, failure in sorted(checked.items()) if failure]
    if approved & added or set(report["registry"]) != approved | added:
        problems.append("the candidate registry must hold every approved block and each new one once")
    if problems:
        raise CandidateRefused("; ".join(problems))


@dataclass(frozen=True)
class Verification:
    """A maintenance campaign's re-scores: the sampled trials and why any of them did not reproduce."""
    campaign_id: str
    sample: tuple[str, ...]
    mismatches: dict[str, str]


def verification_sample(pool, seed) -> tuple[str, ...]:
    ordered = sorted(pool)
    return tuple(sorted(random.Random(seed).sample(ordered, min(SAMPLE_SIZE, len(ordered)))))


def verify_rescores(store, *, exploration, approved_versions, approved_version, approved_commit, candidate_version,
                    candidate_commit, candidate_root, every_trial=False) -> Verification:
    """The restricted verification mode: re-score a seeded sample of the window's completed trials under candidate code,
    or with every_trial, as a refreeze needs, every one of them.

    The sample is declared as a maintenance campaign before anything runs, and a rerun for the same candidate resumes
    that campaign. Its pending re-scores go to the child process only once the bot has delivered their batch's journal
    line (D16). The child runs as schwarma-verify and so can neither reach the ledger nor call a model; nothing here
    selects candidates.
    """
    campaigns = {campaign.id: campaign for campaign in store.campaigns(exploration.manifest.definition.window_id)}
    declared = [campaign for campaign in campaigns.values() if campaign.kind == "maintenance"
                and campaign.declaration.get("candidate_code_version") == candidate_version]
    if len(declared) > 1:
        raise ValueError(f"The ledger holds {len(declared)} maintenance campaigns for {candidate_version}")
    if declared and declared[0].declaration.get("manifest_sha256") != exploration.manifest.sha256:
        raise CandidateRefused(f"maintenance campaign {declared[0].id} re-scores on its declared snapshot "
                               f"{declared[0].declaration.get('manifest_sha256')}, not {exploration.manifest.sha256}")
    campaign_id, sample = (declared[0].id, tuple(declared[0].declaration["sample"])) if declared else _declare_sample(
        store, exploration, campaigns, approved_versions=approved_versions, approved_version=approved_version,
        approved_commit=approved_commit, candidate_version=candidate_version, candidate_commit=candidate_commit,
        every_trial=every_trial)
    originals = {record.id: record for record in store.trial_records(sample)}
    if not store.campaign_trials(campaign_id):
        store.declare_batch(campaign_id, sequence=1, hypothesis={
            "id": f"verification:{candidate_version}",
            "mechanism": "none: re-scores a seeded sample of completed trials under a candidate code version (D13)"},
            runs=[RunDeclaration(spec=originals[trial_id].spec, symbol=originals[trial_id].symbol, rescore_of=trial_id)
                  for trial_id in sample])
    batch = store.pending_batch(campaign_id)
    pending = batch.pending if batch is not None else ()
    if pending:
        spans = {trial.id: campaigns[originals[trial.rescore_of].campaign_id] for trial in pending}
        results = candidate_process(candidate_root, "swarms.trading.run_summary", request={
            "snapshot": str(exploration.root), "manifest_sha256": exploration.manifest.sha256,
            "trials": [{"id": trial.id, "spec": trial.spec, "symbol": trial.symbol,
                        "start": spans[trial.id].search_start.isoformat(),
                        "end": spans[trial.id].search_end.isoformat(),
                        "input_sets": spans[trial.id].declaration["input_sets"]} for trial in pending]})
        _record(store, pending, results, candidate_commit)
    mismatches = {trial.rescore_of: reason for trial in store.campaign_trials(campaign_id)
                  if (reason := _mismatch(originals[trial.rescore_of], trial)) is not None}
    return Verification(campaign_id, sample, mismatches)


def _declare_sample(store, exploration, campaigns, *, approved_versions, approved_version, approved_commit,
                    candidate_version, candidate_commit, every_trial):
    window = exploration.manifest.definition
    pool = store.completed_trial_ids([campaign.id for campaign in campaigns.values() if campaign.kind == "exploration"
                                      and campaign.declaration.get("code_version") in approved_versions])
    if not pool:
        raise CandidateRefused(f"{window.window_id} has no completed trial under an approved code version to re-score")
    seed = int(candidate_version[:16], 16)
    sample = tuple(sorted(pool)) if every_trial else verification_sample(pool, seed)
    campaign_id = store.declare_campaign(
        window_id=window.window_id, kind="maintenance", search_start=window.search_start,
        search_end=window.holdout_start,
        declaration={"purpose": PURPOSE, "approved_code_version": approved_version, "approved_commit": approved_commit,
                     "candidate_code_version": candidate_version, "candidate_commit": candidate_commit, "seed": seed,
                     "sample": list(sample), "manifest_sha256": exploration.manifest.sha256,
                     "candidates": "none: a maintenance campaign never produces one"})
    return campaign_id, sample


def _record(store, pending, results, candidate_commit):
    returned = {result.get("trial_id"): result for result in results}
    if len(returned) != len(results) or set(returned) != {trial.id for trial in pending} or any(
            result.get("status") not in ("completed", "failed") or not isinstance(result.get("summary"), dict)
            for result in results):
        raise CandidateRefused("the verification run returned something other than one outcome per predeclared "
                               "re-score")
    for trial in pending:
        outcome = returned[trial.id]
        if outcome["status"] == "completed":
            store.record_summary(trial.id, outcome["summary"] | {"commit": candidate_commit})
        else:
            store.record_failure(trial.id, str(outcome["summary"].get("error")))


def _mismatch(original, rescore):
    if rescore.status != "completed":
        return f"the re-score failed: {rescore.summary['error']}"
    recorded, replayed = research_payload(original.summary), research_payload(rescore.summary)
    differing = sorted(key for key in recorded.keys() | replayed.keys()
                       if _canonical(recorded.get(key)) != _canonical(replayed.get(key)))
    return f"the research payload differs in {', '.join(differing)}" if differing else None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class VerifiedCandidate:
    code_version: str
    commit: str
    added_modules: tuple[str, ...]
    verification: Verification


def verify_candidate(*, repository, approved_commit, candidate_commit, candidate_root, exploration, open_store,
                     code_versions, source_root) -> VerifiedCandidate:
    """The review-pause gate: a candidate commit becomes a code version only if it passes every check.

    It runs from a clean checkout of the window's newest approved commit. The operator's review is checked before any
    candidate code runs, and the lookahead checks run on synthetic panels before the re-scores reach real data.
    """
    approved_files, candidate_files = Commit(repository, approved_commit), Commit(repository, candidate_commit)
    approved = classify(approved_files)
    if classify(Checkout(source_root)).code_version != approved.code_version:
        raise CandidateRefused(f"Run the check from a clean checkout of the approved commit {approved_files.commit}")
    window = exploration.manifest.definition
    versions = code_versions.versions(window.window_id)
    if not versions or versions[-1].code_version != approved.code_version:
        raise CandidateRefused(f"{approved_files.commit} is not {window.window_id}'s newest approved code version")
    try:
        change = additive_change(approved_files, candidate_files)
    except NotAdditive as error:
        raise CandidateRefused(f"check 1, additive only: {error}") from error
    try:
        checked_out = classify(Checkout(candidate_root))
    except ValueError as error:
        raise CandidateRefused(f"the candidate checkout {candidate_root} is not clean: {error}") from error
    if checked_out != change.candidate:
        raise CandidateRefused(f"the candidate checkout {candidate_root} differs from {candidate_files.commit}")
    try:
        reviewed = reviewed_blocks(candidate_files, change.added_modules)
    except CandidateRefused as error:
        raise CandidateRefused(f"check 3, operator review: {error}") from error
    try:
        check_lookahead(candidate_root, reviewed)
    except CandidateRefused as error:
        raise CandidateRefused(f"check 2, lookahead tests: {error}") from error
    store = open_store()
    try:
        verification = verify_rescores(store, exploration=exploration,
                                       approved_versions={entry.code_version for entry in versions},
                                       approved_version=approved.code_version, approved_commit=approved_files.commit,
                                       candidate_version=change.candidate.code_version,
                                       candidate_commit=candidate_files.commit, candidate_root=candidate_root)
    except CandidateRefused as error:
        raise CandidateRefused(f"check 4, verification re-scores: {error}") from error
    finally:
        store.close()
    if verification.mismatches:
        raise CandidateRefused("check 4, verification re-scores: " + "; ".join(
            f"{trial_id}: {reason}" for trial_id, reason in sorted(verification.mismatches.items())))
    return VerifiedCandidate(change.candidate.code_version, candidate_files.commit, change.added_modules, verification)
