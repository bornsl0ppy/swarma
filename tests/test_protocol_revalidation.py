import json
from hashlib import sha256
from pathlib import Path

from zipfile import ZipFile

import pytest

from tests.archived_protocol import REVALIDATION_PRODUCER, run_archived_producer

PHASES = ("calibration", "validation", "discovery")


@pytest.fixture(scope="module")
def revalidation():
    return json.loads(Path("plans/protocol-simulation-results-v4.json").read_text())


def model(path):
    return json.loads(Path(path).read_text())


def seeds(manifest):
    groups = [(f"{phase}_seed", manifest[f"{phase}_windows"]) for phase in PHASES]
    groups += [(f"{phase}_forward_seed", manifest["forward_records"]) for phase in PHASES if f"{phase}_forward_seed" in manifest]
    return {manifest[field] + 100000 * scenario + offset for scenario in range(len(manifest["scenarios"]))
            for field, count in groups for offset in range(count)}


def test_revalidation_uses_fresh_seeds_and_changes_only_seeds_and_the_bound_grid():
    current = model("plans/protocol-simulation-model-v4.json")
    follow_up = model("plans/protocol-simulation-model.json")
    first = model("tests/fixtures/protocol_simulation_manifest.json")
    assert not seeds(current) & (seeds(follow_up) | seeds(first))
    assert len(seeds(current)) == 3 * (sum(current[f"{phase}_windows"] for phase in PHASES) + 3 * current["forward_records"])
    declared = {"schema_version", "seed_rule", "bound_grid", "diagnostic_bound_if_calibration_fails", "calibration_rule",
                "statistic_conventions", *(f"{phase}_seed" for phase in PHASES), *(f"{phase}_forward_seed" for phase in PHASES)}
    assert {key for key in current if current[key] != follow_up.get(key)} == declared
    assert current["bound_grid"] == [0.95] and current["diagnostic_bound_if_calibration_fails"] == 0.95
    assert current["statistic_conventions"] == follow_up["statistic_conventions"] | {
        "consistency": "G3 counts only calendar half-years that lie entirely inside the search period"}


def test_revalidation_records_the_frozen_model_window_and_archived_producer(revalidation):
    from tests.archived_protocol import archived_window

    manifest = model("plans/protocol-simulation-model-v4.json")
    assert revalidation["manifest"] == manifest
    assert revalidation["manifest_sha256"] == sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    definition = archived_window("plans/protocol-simulation-window-v4.json")
    assert revalidation["window_sha256"] == definition.sha256
    assert revalidation["protocol_settings"] == definition.settings
    assert set(revalidation["code_sha256"]) == {"protocol_simulator.py", "campaign_verdict.py", "statistics.py",
                                                "gates.py", "protocol_settings.py"}
    with ZipFile(REVALIDATION_PRODUCER) as archive:
        assert sorted(archive.namelist()) == sorted(revalidation["code_sha256"])
        for name, expected in revalidation["code_sha256"].items():
            assert definition.code_hashes[f"swarms/trading/{name}"] == expected
            assert sha256(archive.read(name)).hexdigest() == expected
    for phase in PHASES:
        for scenario_number, scenario in enumerate(manifest["scenarios"]):
            start = manifest[f"{phase}_seed"] + 100000 * scenario_number
            rows = [row for row in revalidation["window_records"][phase] if row["scenario"] == scenario["name"]]
            assert {row["seed"] for row in rows} == set(range(start, start + manifest[f"{phase}_windows"]))
            assert all(row["confidence"] == 0.95 for row in rows)
            records = revalidation["null_forward_losses"][phase][scenario["name"]]
            assert list(records) == ["0.95"] and len(records["0.95"]) == manifest["forward_records"]


def test_revalidation_summaries_and_verdict_follow_from_the_recorded_records(revalidation):
    manifest = revalidation["manifest"]
    names = [scenario["name"] for scenario in manifest["scenarios"]]
    calls, expected = [], []
    for phase in PHASES:
        for name in names:
            windows = [row for row in revalidation["window_records"][phase] if row["scenario"] == name]
            losses = revalidation["null_forward_losses"][phase][name]["0.95"]
            calls.append(["summarize_windows", [windows, losses, manifest], revalidation["protocol_settings"]])
            recorded = revalidation[phase][name]
            expected.append(recorded["0.95"] if phase == "calibration" else recorded)
    assert run_archived_producer(REVALIDATION_PRODUCER, calls) == expected
    calibrated = all(revalidation["calibration"][name]["0.95"]["targets_pass"] for name in names)
    assert revalidation["calibrated_bound"] == (0.95 if calibrated else None)
    assert revalidation["evaluated_bound"] == 0.95
    assert revalidation["policy_accepted"] == (calibrated and all(
        revalidation["validation"][name]["targets_pass"] for name in names))


@pytest.mark.parametrize("scenario_number", [0, 1, 2])
def test_revalidation_window_and_forward_record_replay(revalidation, scenario_number):
    manifest = revalidation["manifest"]
    settings = revalidation["protocol_settings"]
    scenario = manifest["scenarios"][scenario_number]
    rows = [row for row in revalidation["window_records"]["validation"] if row["scenario"] == scenario["name"]]
    recorded = next((row for row in rows if row["null_admitted"]), None) or next(row for row in rows if row["candidates"])
    losses = revalidation["null_forward_losses"]["validation"][scenario["name"]]["0.95"]
    offset = next(index for index, loss in enumerate(losses) if loss > 0)
    forward_seed = manifest["validation_forward_seed"] + 100000 * scenario_number + offset
    replayed, forward = run_archived_producer(REVALIDATION_PRODUCER, [
        ["simulate_window", [manifest, scenario, recorded["seed"], 0.95], settings],
        ["null_forward_losses", [manifest, scenario, forward_seed, [0.95]], settings]])
    assert replayed == recorded
    assert forward == [losses[offset]]
