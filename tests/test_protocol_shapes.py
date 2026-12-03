import json
from functools import cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from tests.archived_protocol import SHAPES_PRODUCER, run_archived_producer

PHASES = ("calibration", "validation", "discovery")
SHAPES = {"no-kill-switch-batches-1-variations-5": (1, 5), "no-kill-switch-batches-5-variations-5": (5, 5),
          "no-kill-switch-batches-1-20-variations-5-10": ([1, 20], [5, 10])}
FULL_SHAPE = "plans/protocol-simulation-model-v5-no-kill-switch-campaigns-10.json"
PILOT_SEEDS_START = 9_000_000


def model(path):
    return json.loads(Path(path).read_text())


def run_model(name):
    return model(f"plans/protocol-simulation-model-v6-{name}.json")


@cache
def results(name):
    return json.loads(Path(f"plans/protocol-simulation-results-v6-{name}.json").read_text())


def seeds(manifest):
    groups = [(f"{phase}_seed", manifest[f"{phase}_windows"]) for phase in PHASES]
    groups += [(f"{phase}_forward_seed", manifest["forward_records"]) for phase in PHASES if f"{phase}_forward_seed" in manifest]
    return {manifest[field] + 100000 * scenario + offset for scenario in range(len(manifest["scenarios"]))
            for field, count in groups for offset in range(count)}


def changed_keys(current, reference):
    return {key for key in current.keys() | reference.keys() if current.get(key) != reference.get(key)}


def test_shape_runs_use_fresh_seeds_and_change_only_the_shape_and_the_seeds():
    earlier = [path for path in Path("plans").glob("protocol-simulation-model*.json") if model(path)["schema_version"] < 6]
    used = set().union(*(seeds(model(path)) for path in [*earlier, "tests/fixtures/protocol_simulation_manifest.json"]))
    seed_fields = {*(f"{phase}_seed" for phase in PHASES), *(f"{phase}_forward_seed" for phase in PHASES)}
    for name, (batches, variations) in SHAPES.items():
        current = run_model(name)
        drawn = seeds(current)
        assert len(drawn) == 3 * (sum(current[f"{phase}_windows"] for phase in PHASES) + 3 * current["forward_records"])
        assert not drawn & used and max(drawn) < PILOT_SEEDS_START
        used |= drawn
        assert changed_keys(current, model(FULL_SHAPE)) == seed_fields | {
            "schema_version", "seed_rule", "hypotheses_per_campaign", "variations_per_hypothesis", "calibration_rule",
            "finite_campaign_scope"}
        assert (current["hypotheses_per_campaign"], current["variations_per_hypothesis"]) == (batches, variations)
        assert current["holdout_kill_switch"] is False and current["campaigns_per_window"] == 10


def test_shape_window_definition_keeps_the_settings_in_the_current_format_with_the_frozen_sources():
    assert changed_keys(model("plans/protocol-simulation-window-v6.json"), model("plans/protocol-simulation-window-v5.json")) == {
        "version", "code_hashes", "prompt_hashes", "data_code_hashes", "code_version"}


@pytest.mark.parametrize("name", SHAPES)
def test_shape_results_record_the_frozen_model_window_and_archived_producer(name):
    from swarms.trading.window_manifest import canonical_bytes

    recorded = results(name)
    manifest = run_model(name)
    assert recorded["manifest"] == manifest
    assert recorded["manifest_sha256"] == sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    window = model("plans/protocol-simulation-window-v6.json")
    assert recorded["window_sha256"] == sha256(canonical_bytes(window)).hexdigest()
    assert recorded["protocol_settings"] == window["settings"]
    with ZipFile(SHAPES_PRODUCER) as archive:
        assert sorted(archive.namelist()) == sorted(recorded["code_sha256"])
        for file_name, expected in recorded["code_sha256"].items():
            assert sha256(archive.read(file_name)).hexdigest() == expected
    assert window["data_code_hashes"]["swarms/trading/protocol_settings.py"] == recorded["code_sha256"]["protocol_settings.py"]
    for phase in PHASES:
        for scenario_number, scenario in enumerate(manifest["scenarios"]):
            start = manifest[f"{phase}_seed"] + 100000 * scenario_number
            rows = [row for row in recorded["window_records"][phase] if row["scenario"] == scenario["name"]]
            assert sorted((row["seed"], row["confidence"]) for row in rows) == sorted(
                (seed, 0.95) for seed in range(start, start + manifest[f"{phase}_windows"]))
            records = recorded["null_forward_losses"][phase][scenario["name"]]
            assert list(records) == ["0.95"] and len(records["0.95"]) == manifest["forward_records"]


@pytest.mark.parametrize("name", SHAPES)
def test_shape_results_run_every_campaign_at_its_declared_or_drawn_counts(name):
    recorded = results(name)
    manifest = recorded["manifest"]
    rows = [row for phase in PHASES for row in recorded["window_records"][phase]]
    shapes = run_archived_producer(SHAPES_PRODUCER, [["campaign_shapes", [manifest, row["seed"]], None] for row in rows])
    for row, drawn in zip(rows, shapes, strict=True):
        assert row["trials"] == manifest["prior_trials"] + sum(batches * variations for batches, variations in drawn[:row["campaigns"]])
        assert all(int(candidate["hypothesis_id"].split(":h")[1]) < drawn[candidate["campaign"]][0]
                   for candidate in row["candidates"])


@pytest.mark.parametrize("name", SHAPES)
def test_shape_summaries_and_verdict_follow_from_the_recorded_records(name):
    recorded = results(name)
    manifest = recorded["manifest"]
    names = [scenario["name"] for scenario in manifest["scenarios"]]
    calls, expected = [], []
    for phase in PHASES:
        for scenario_name in names:
            windows = [row for row in recorded["window_records"][phase] if row["scenario"] == scenario_name]
            losses = recorded["null_forward_losses"][phase][scenario_name]["0.95"]
            calls.append(["summarize_windows", [windows, losses, manifest], recorded["protocol_settings"]])
            summary = recorded[phase][scenario_name]
            expected.append(summary["0.95"] if phase == "calibration" else summary)
    assert run_archived_producer(SHAPES_PRODUCER, calls) == expected
    calibrated = all(recorded["calibration"][scenario_name]["0.95"]["targets_pass"] for scenario_name in names)
    assert recorded["calibrated_bound"] == (0.95 if calibrated else None)
    assert recorded["evaluated_bound"] == 0.95
    assert recorded["policy_accepted"] == (calibrated and all(
        recorded["validation"][scenario_name]["targets_pass"] for scenario_name in names))


def test_the_shape_producer_at_the_full_shape_reproduces_recorded_v5_windows():
    recorded = json.loads(Path("plans/protocol-simulation-results-v5-no-kill-switch-campaigns-10.json").read_text())
    manifest = recorded["manifest"]
    assert manifest == model(FULL_SHAPE)
    persistent = manifest["scenarios"][1]
    validation = next(row for row in recorded["window_records"]["validation"] if row["scenario"] == persistent["name"]
                      for candidate in row["candidates"]
                      if "pnl" in candidate and not all(candidate["holdout_checks"].values()))
    discovery = next(row for row in recorded["window_records"]["discovery"] if row["planted_full_size"])
    scenario = next(scenario for scenario in manifest["scenarios"] if scenario["name"] == discovery["scenario"])
    bound = recorded["evaluated_bound"]
    assert run_archived_producer(SHAPES_PRODUCER, [
        ["simulate_window", [manifest, persistent, validation["seed"], bound], recorded["protocol_settings"]],
        ["simulate_window", [manifest, scenario, discovery["seed"], bound, True], recorded["protocol_settings"]],
    ]) == [validation, discovery]


@pytest.mark.parametrize("name", SHAPES)
def test_shape_window_and_forward_record_replay(name):
    recorded = results(name)
    manifest = recorded["manifest"]
    rows = recorded["window_records"]["validation"]
    row = (next((row for row in rows for candidate in row["candidates"]
                 if "pnl" in candidate and not all(candidate["holdout_checks"].values())), None)
           or next((row for row in rows if row["null_admitted"]), None)
           or next((row for row in rows if row["candidates"]), rows[0]))
    window_scenario = next(scenario for scenario in manifest["scenarios"] if scenario["name"] == row["scenario"])
    calls = [["simulate_window", [manifest, window_scenario, row["seed"], 0.95], recorded["protocol_settings"]]]
    expected = [row]
    for scenario_number, scenario in enumerate(manifest["scenarios"]):
        losses = recorded["null_forward_losses"]["validation"][scenario["name"]]["0.95"]
        offset = next(index for index, loss in enumerate(losses) if loss > 0)
        forward_seed = manifest["validation_forward_seed"] + 100000 * scenario_number + offset
        calls.append(["null_forward_losses", [manifest, scenario, forward_seed, [0.95]], recorded["protocol_settings"]])
        expected.append([losses[offset]])
    assert run_archived_producer(SHAPES_PRODUCER, calls) == expected
