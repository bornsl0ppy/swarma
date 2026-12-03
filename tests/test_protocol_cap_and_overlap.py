import json
from functools import cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from tests.archived_protocol import CAP_AND_OVERLAP_PRODUCER, run_archived_producer

PHASES = ("calibration", "validation", "discovery")
CHECKS = ("campaigns-20", "campaigns-30", "no-kill-switch-campaigns-10", "no-kill-switch-campaigns-20",
          "no-kill-switch-campaigns-30")
TIGHTENING = "no-kill-switch-campaigns-30-stricter-bounds"
RUNS = (*CHECKS, TIGHTENING)
PILOT_SEEDS_START = 9_000_000


def model(path):
    return json.loads(Path(path).read_text())


def run_model(name):
    return model(f"plans/protocol-simulation-model-v5-{name}.json")


@cache
def results(name):
    return json.loads(Path(f"plans/protocol-simulation-results-v5-{name}.json").read_text())


def seeds(manifest):
    groups = [(f"{phase}_seed", manifest[f"{phase}_windows"]) for phase in PHASES]
    groups += [(f"{phase}_forward_seed", manifest["forward_records"]) for phase in PHASES if f"{phase}_forward_seed" in manifest]
    return {manifest[field] + 100000 * scenario + offset for scenario in range(len(manifest["scenarios"]))
            for field, count in groups for offset in range(count)}


def changed_keys(current, reference):
    return {key for key in current.keys() | reference.keys() if current.get(key) != reference.get(key)}


def test_runs_use_fresh_seeds_and_change_only_scope_seeds_the_kill_switch_and_the_bounds():
    revalidation = model("plans/protocol-simulation-model-v4.json")
    used = (seeds(revalidation) | seeds(model("plans/protocol-simulation-model.json"))
            | seeds(model("tests/fixtures/protocol_simulation_manifest.json")))
    seed_fields = {*(f"{phase}_seed" for phase in PHASES), *(f"{phase}_forward_seed" for phase in PHASES)}
    for name in RUNS:
        current = run_model(name)
        drawn = seeds(current)
        assert len(drawn) == 3 * (sum(current[f"{phase}_windows"] for phase in PHASES) + 3 * current["forward_records"])
        assert not drawn & used and max(drawn) < PILOT_SEEDS_START
        used |= drawn
    for name in CHECKS:
        current = run_model(name)
        kill_switch = not name.startswith("no-kill-switch")
        assert changed_keys(current, revalidation) <= seed_fields | {
            "schema_version", "seed_rule", "campaigns_per_window", "calibration_rule", "finite_campaign_scope",
            "holdout_kill_switch", "holdout_overlap"}
        assert current["campaigns_per_window"] == int(name.rsplit("-", 1)[1])
        assert current.get("holdout_kill_switch", True) is kill_switch and ("holdout_overlap" in current) is not kill_switch
        assert current["bound_grid"] == [0.95] and current["diagnostic_bound_if_calibration_fails"] == 0.95
    tightening = run_model(TIGHTENING)
    assert changed_keys(tightening, run_model("no-kill-switch-campaigns-30")) == seed_fields | {
        "bound_grid", "diagnostic_bound_if_calibration_fails", "calibration_rule"}
    assert tightening["bound_grid"] == [0.975, 0.99, 0.995]
    assert tightening["diagnostic_bound_if_calibration_fails"] == 0.995


def test_run_window_definition_changes_only_the_frozen_sources():
    assert changed_keys(model("plans/protocol-simulation-window-v5.json"),
                        model("plans/protocol-simulation-window-v4.json")) == {"code_hashes"}


@pytest.mark.parametrize("name", RUNS)
def test_run_results_record_the_frozen_model_window_and_archived_producer(name):
    from tests.archived_protocol import archived_window

    recorded = results(name)
    manifest = run_model(name)
    assert recorded["manifest"] == manifest
    assert recorded["manifest_sha256"] == sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    definition = archived_window("plans/protocol-simulation-window-v5.json")
    assert recorded["window_sha256"] == definition.sha256
    assert recorded["protocol_settings"] == definition.settings
    with ZipFile(CAP_AND_OVERLAP_PRODUCER) as archive:
        assert sorted(archive.namelist()) == sorted(recorded["code_sha256"])
        for file_name, expected in recorded["code_sha256"].items():
            assert definition.code_hashes[f"swarms/trading/{file_name}"] == expected
            assert sha256(archive.read(file_name)).hexdigest() == expected
    trials = manifest["prior_trials"] + manifest["campaigns_per_window"] * manifest["hypotheses_per_campaign"] * manifest["variations_per_hypothesis"]
    for phase in PHASES:
        bounds = manifest["bound_grid"] if phase == "calibration" else [recorded["evaluated_bound"]]
        for scenario_number, scenario in enumerate(manifest["scenarios"]):
            start = manifest[f"{phase}_seed"] + 100000 * scenario_number
            rows = [row for row in recorded["window_records"][phase] if row["scenario"] == scenario["name"]]
            assert sorted((row["seed"], row["confidence"]) for row in rows) == sorted(
                (seed, bound) for seed in range(start, start + manifest[f"{phase}_windows"]) for bound in bounds)
            assert all(row["trials"] <= trials for row in rows)
            records = recorded["null_forward_losses"][phase][scenario["name"]]
            assert list(records) == [str(bound) for bound in bounds]
            assert all(len(losses) == manifest["forward_records"] for losses in records.values())
    admitted = [candidate for rows in recorded["window_records"].values() for row in rows for candidate in row["candidates"]
                if "pnl" in candidate]
    holdout_would_drop = [candidate for candidate in admitted if not all(candidate["holdout_checks"].values())]
    assert bool(holdout_would_drop) is (manifest.get("holdout_kill_switch", True) is False)


@pytest.mark.parametrize("name", RUNS)
def test_run_summaries_and_verdict_follow_from_the_recorded_records(name):
    recorded = results(name)
    manifest = recorded["manifest"]
    names = [scenario["name"] for scenario in manifest["scenarios"]]
    calls, expected = [], []
    for phase in PHASES:
        for scenario_name in names:
            rows = [row for row in recorded["window_records"][phase] if row["scenario"] == scenario_name]
            for bound, losses in recorded["null_forward_losses"][phase][scenario_name].items():
                windows = [row for row in rows if row["confidence"] == float(bound)]
                calls.append(["summarize_windows", [windows, losses, manifest], recorded["protocol_settings"]])
                summary = recorded[phase][scenario_name]
                expected.append(summary[bound] if phase == "calibration" else summary)
    assert run_archived_producer(CAP_AND_OVERLAP_PRODUCER, calls) == expected
    passing = [bound for bound in manifest["bound_grid"]
               if all(recorded["calibration"][scenario_name][str(bound)]["targets_pass"] for scenario_name in names)]
    assert recorded["calibrated_bound"] == (passing[0] if passing else None)
    assert recorded["evaluated_bound"] == (passing[0] if passing else manifest["diagnostic_bound_if_calibration_fails"])
    assert recorded["policy_accepted"] == (bool(passing) and all(
        recorded["validation"][scenario_name]["targets_pass"] for scenario_name in names))


@pytest.mark.parametrize("name", RUNS)
def test_run_window_and_forward_record_replay(name):
    recorded = results(name)
    manifest = recorded["manifest"]
    bound = recorded["evaluated_bound"]
    persistent = manifest["scenarios"][1]
    rows = [row for row in recorded["window_records"]["validation"] if row["scenario"] == persistent["name"]]
    row = (next((row for row in rows for candidate in row["candidates"]
                 if "pnl" in candidate and not all(candidate["holdout_checks"].values())), None)
           or next(row for row in rows if row["null_admitted"]))
    calls = [["simulate_window", [manifest, persistent, row["seed"], bound], recorded["protocol_settings"]]]
    expected = [row]
    for scenario_number, scenario in enumerate(manifest["scenarios"]):
        losses = recorded["null_forward_losses"]["validation"][scenario["name"]][str(bound)]
        offset = next(index for index, loss in enumerate(losses) if loss > 0)
        forward_seed = manifest["validation_forward_seed"] + 100000 * scenario_number + offset
        calls.append(["null_forward_losses", [manifest, scenario, forward_seed, [bound]], recorded["protocol_settings"]])
        expected.append([losses[offset]])
    assert run_archived_producer(CAP_AND_OVERLAP_PRODUCER, calls) == expected
