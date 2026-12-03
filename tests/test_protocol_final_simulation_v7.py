"""The final simulation's v7 run (2026-10-26), kept as evidence: calibration selected the 730-day trailing record and
validation failed one cell on the split check alone, which D20a has since stopped counting (protocol section 4). Through
the archived producer every summary, the selection and the verdict replay from the stored records, and a sample of
windows and forward records regenerates from their seeds."""
import json
from functools import cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from tests.archived_protocol import FINAL_V7_PRODUCER, run_archived_producer

PHASES = ("calibration", "validation", "discovery")
MODEL = "plans/protocol-simulation-model-v7.json"
WINDOW = "plans/protocol-simulation-window-v7.json"
SPLIT_CHECK_FAILURE = ("validation", "batches-20-variations-9", "730", "persistent")


def model(path):
    return json.loads(Path(path).read_text())


@cache
def results():
    return json.loads(Path("plans/protocol-simulation-results-v7.json").read_text())


def cells(phase):
    """Each (shape, trailing record, scenario) summary of a phase with its window records and forward records."""
    part = results()[phase]
    for shape_name, by_policy in part["summaries"].items():
        for policy, by_scenario in by_policy.items():
            for scenario_name, summary in by_scenario.items():
                rows = [row for row in part["window_records"]
                        if (row["shape"], str(row["policy"]), row["scenario"]) == (shape_name, policy, scenario_name)]
                losses = part["null_forward_losses"][scenario_name][policy]
                yield (shape_name, policy, scenario_name), summary, rows, losses


def test_the_v7_report_records_its_model_window_and_archived_producer():
    from swarms.trading.window_manifest import canonical_bytes

    recorded = results()
    manifest = model(MODEL)
    assert recorded["manifest"] == manifest
    assert recorded["manifest_sha256"] == sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    window = model(WINDOW)
    assert recorded["window_sha256"] == sha256(canonical_bytes(window)).hexdigest()
    assert recorded["window_sha256"] == sha256(Path(WINDOW).read_bytes()).hexdigest()
    with ZipFile(FINAL_V7_PRODUCER) as archive:
        assert sorted(archive.namelist()) == sorted(recorded["code_sha256"])
        for file_name, expected in recorded["code_sha256"].items():
            assert sha256(archive.read(file_name)).hexdigest() == expected
    frozen_settings_code = window["data_code_hashes"]["swarms/trading/protocol_settings.py"]
    assert frozen_settings_code == recorded["code_sha256"]["protocol_settings.py"]
    for phase in PHASES:
        policies = manifest["trailing_policies"] if phase == "calibration" else [730]
        assert recorded[phase]["protocol_settings"] == {
            str(policy): window["settings"] | {"forward_trailing_days": policy} for policy in policies}
        declared = {(shape_name, str(policy), scenario["name"]) for shape_name in manifest["shapes"]
                    for policy in policies for scenario in manifest["scenarios"]}
        assert {cell for cell, *_ in cells(phase)} == declared
        for (shape_name, policy, scenario_name), _, rows, losses in cells(phase):
            scenario_number = [scenario["name"] for scenario in manifest["scenarios"]].index(scenario_name)
            start = manifest["shapes"][shape_name][f"{phase}_seed"] + 100000 * scenario_number
            assert sorted(row["seed"] for row in rows) == list(range(start, start + manifest[f"{phase}_windows"]))
            assert len(losses) == manifest["forward_records"]
        assert len(recorded[phase]["window_records"]) == len(manifest["shapes"]) * len(manifest["scenarios"]) * len(
            policies) * manifest[f"{phase}_windows"]


def test_the_v7_summaries_selection_and_verdict_follow_from_its_records_through_the_archived_producer():
    recorded = results()
    manifest = recorded["manifest"]
    calls, expected = [], []
    for phase in PHASES:
        for (_, policy, _), summary, rows, losses in cells(phase):
            calls.append(["summarize_windows", [rows, losses, manifest], recorded[phase]["protocol_settings"][policy]])
            expected.append(summary)
    calls.append(["select_policy", [recorded["calibration"]["summaries"], manifest["trailing_policies"]], None])
    calls.append(["select_policy", [recorded["validation"]["summaries"], [730]], None])
    expected += [730, None]
    assert run_archived_producer(FINAL_V7_PRODUCER, calls) == expected
    assert recorded["calibration"]["selected_policy"] == 730 and recorded["policy_accepted"] is False


def test_v7_failed_only_the_full_shapes_persistent_validation_and_only_on_the_split_check():
    recorded = results()
    targets = recorded["manifest"]["targets"]
    failing = [(phase, *cell) for phase in ("calibration", "validation")
               for cell, summary, _, _ in cells(phase) if not summary["targets_pass"]]
    assert failing == [SPLIT_CHECK_FAILURE]
    phase, shape_name, policy, scenario_name = SPLIT_CHECK_FAILURE
    summary = recorded[phase]["summaries"][shape_name][policy][scenario_name]
    measured = summary["mean_null_loss"]
    assert measured["split_check_pass"] is False
    assert all(summary[measure]["upper"] < limit for measure, limit in targets.items())
    z = recorded[phase]["protocol_settings"][policy]["simulation_uncertainty_z"]
    assert measured["direct_estimate"] + z * measured["direct_standard_error"] < targets["mean_null_loss"]


def sampled_windows():
    """Recorded windows to regenerate from their seeds, by phase: a loss in the failing cell, a calibration window the
    365-day trailing record sizes apart from the 730-day one, a drawn-shape window with a loss and a planted discovery
    window whose edge retired."""
    records = {phase: results()[phase]["window_records"] for phase in PHASES}
    _, shape_name, policy, scenario_name = SPLIT_CHECK_FAILURE
    failing = next(row for row in records["validation"] if row["null_loss"] > 0
                   and (row["shape"], str(row["policy"]), row["scenario"]) == (shape_name, policy, scenario_name))
    longer = {(row["shape"], row["scenario"], row["seed"]): row
              for row in records["calibration"] if row["policy"] == 730}
    shorter = next(row for row in records["calibration"] if row["policy"] == 365
                   and row["null_loss"] != longer[(row["shape"], row["scenario"], row["seed"])]["null_loss"])
    drawn = next(row for row in records["validation"]
                 if row["shape"] == "batches-1-20-variations-5-or-9" and row["null_loss"] > 0)
    retired = next(row for row in records["discovery"] if row["planted_retired"])
    return {"failing cell": ("validation", failing), "365-day calibration": ("calibration", shorter),
            "drawn shape": ("validation", drawn), "planted discovery": ("discovery", retired)}


def test_a_sample_of_windows_and_forward_records_regenerates_from_their_seeds():
    recorded = results()
    manifest = recorded["manifest"]
    scenarios = {scenario["name"]: scenario for scenario in manifest["scenarios"]}
    samples = sampled_windows()
    names = list(samples)
    calls = [["simulate_window",
              [manifest, row["shape"], scenarios[row["scenario"]], row["seed"], phase == "discovery"],
              recorded[phase]["protocol_settings"][str(row["policy"])]] for phase, row in samples.values()]
    expected = [row for _, row in samples.values()]
    settings = recorded["validation"]["protocol_settings"]["730"]
    for scenario_number, scenario in enumerate(manifest["scenarios"]):
        losses = recorded["validation"]["null_forward_losses"][scenario["name"]]["730"]
        offset = next(index for index, loss in enumerate(losses) if loss > 0)
        forward_seed = manifest["validation_forward_seed"] + 100000 * scenario_number + offset
        names.append(f"{scenario['name']} forward record")
        calls.append(["null_forward_losses", [manifest, scenario, forward_seed, [730]], settings])
        expected.append([losses[offset]])
    regenerated = run_archived_producer(FINAL_V7_PRODUCER, calls)
    for name, actual, wanted in zip(names, regenerated, expected, strict=True):
        assert actual == wanted, name
