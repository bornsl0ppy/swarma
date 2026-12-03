"""Calibration admission (D21): a simulation report switches a window's allocation on only when the freeze checks it
against the checkout's committed simulation model, its policy code and the window's own settings."""
from contextlib import redirect_stdout
import copy
from hashlib import sha256
import io
import json

import pytest

from scripts.freeze_window import ADMISSION_MODEL
from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.protocol_simulator import InadmissibleReport, admitted_policy, summarize_windows
from swarms.trading.window_manifest import WindowDefinition
from tests.checkouts import copy_checkout
from tests.test_freeze_window import checkout
from tests.test_protocol_simulator import model, shape

SHAPES = ("batches-1-variations-5", "batches-2-variations-9")


def miniature_model():
    """The miniature checkout's committed model: the final simulation's schema at a size that runs in seconds, with
    targets a handful of windows can meet."""
    return model(search_days=30, holdout_days=10, forward_days=120, campaigns_per_window=1,
                 shapes={SHAPES[0]: shape(1, 5, 10_000_000), SHAPES[1]: shape(2, 9, 10_300_000)},
                 calibration_windows=8, validation_windows=8, discovery_windows=2, forward_records=3,
                 scenarios=model()["scenarios"][:2],
                 targets={"any_null_full_size": .9, "mean_null_loss": 100., "null_loss_quantile": 100.})


@pytest.fixture(scope="module")
def miniature(tmp_path_factory):
    """A miniature checkout whose committed model ran on its frozen simulation window into a report."""
    from scripts.freeze_window import main as freeze
    from scripts.simulate_protocol import main as simulate

    root = checkout(tmp_path_factory.mktemp("miniature") / "checkout", allocation=True)
    declared = ProtocolSettings.load(root / "plans" / "protocol-settings.json").model_dump()
    (root / "plans" / "protocol-settings.json").write_text(json.dumps(declared | {"simulation_loss_quantile": .6}))
    (root / ADMISSION_MODEL).write_text(json.dumps(miniature_model()))
    simulation, report = root.parent / "simulation.json", root.parent / "report.json"
    with redirect_stdout(io.StringIO()) as printed:
        freeze(["--simulation", "--source-root", str(root), "--output", str(simulation)])
    window_sha256 = printed.getvalue().split()[1]
    with redirect_stdout(io.StringIO()):
        simulate(["--manifest", str(root / ADMISSION_MODEL), "--window-manifest", str(simulation),
                  "--window-sha256", window_sha256, "--source-root", str(root), "--output", str(report)])
    return root, report


def window_settings(root):
    return ProtocolSettings.load(root / "plans" / "protocol-settings.json")


def recorded(miniature):
    return json.loads(miniature[1].read_text())


def admits(miniature, report, settings=None, source_root=None):
    root = miniature[0]
    return admitted_policy(report, model=miniature_model(), settings=settings or window_settings(root),
                           source_root=source_root or root)


def test_a_miniature_simulation_flows_into_an_admitted_freeze_of_the_fixture_window(miniature, tmp_path, capsys):
    from scripts.freeze_window import main

    root, report = miniature
    output = tmp_path / "window.json"
    main(["--inputs", str(root / "plans" / "window.json"), "--admit", str(report), "--source-root", str(root),
          "--output", str(output)])
    frozen, version, admission = capsys.readouterr().out.splitlines()
    definition = WindowDefinition.load(output, expected_sha256=frozen.split()[1], source_root=root)
    assert definition.window_id == "fixture-2026"
    assert definition.calibration_admission == sha256(report.read_bytes()).hexdigest()
    assert definition.settings == window_settings(root) and definition.settings.allocation_enabled
    assert admission == (f"calibration admission {definition.calibration_admission}: allocation at the 95% bound "
                         f"with the 730-day trailing record")
    bundle = recorded(miniature)
    assert bundle["policy_accepted"] is True and bundle["calibration"]["selected_policy"] == 730
    assert bundle["validation"]["protocol_settings"] == {"730": definition.settings.model_dump()}


def test_a_refused_report_freezes_nothing(miniature, tmp_path):
    from scripts.freeze_window import main

    root = miniature[0]
    report = recorded(miniature)
    report["manifest"]["holdout_kill_switch"] = True
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    with pytest.raises(InadmissibleReport):
        main(["--inputs", str(root / "plans" / "window.json"), "--admit", str(path), "--source-root", str(root),
              "--output", str(tmp_path / "window.json")])
    assert not (tmp_path / "window.json").exists()


def test_a_report_is_admitted_only_against_the_committed_model(miniature, tmp_path):
    from scripts.freeze_window import freeze

    root = checkout(tmp_path / "checkout", allocation=True)
    with pytest.raises(InadmissibleReport, match="missing"):
        freeze(root / "plans" / "window.json", root, miniature[1])


def test_the_miniature_report_admits_the_trailing_record_its_calibration_selected(miniature):
    assert admits(miniature, recorded(miniature)) == 730


def changed_model(change):
    def mutate(report):
        change(report["manifest"])
    return mutate


@pytest.mark.parametrize("mutate", [
    changed_model(lambda manifest: manifest["shapes"][SHAPES[1]].update(variations_per_batch=5)),
    changed_model(lambda manifest: manifest["shapes"].pop(SHAPES[1])),
    changed_model(lambda manifest: manifest["scenarios"][0].update(tail_degrees=4.)),
    changed_model(lambda manifest: manifest["scenarios"].pop()),
    changed_model(lambda manifest: manifest.update(holdout_kill_switch=True)),
    changed_model(lambda manifest: manifest.pop("holdout_kill_switch")),
    changed_model(lambda manifest: manifest.update(forward_days=60)),
    changed_model(lambda manifest: manifest.pop("forward_days")),
    changed_model(lambda manifest: manifest["targets"].update(any_null_full_size=.95)),
    changed_model(lambda manifest: manifest.pop("targets")),
    changed_model(lambda manifest: manifest.update(calibration_windows=4)),
    changed_model(lambda manifest: manifest.update(validation_windows=4)),
    changed_model(lambda manifest: manifest.update(forward_records=2)),
    changed_model(lambda manifest: manifest["shapes"][SHAPES[0]].update(calibration_seed=10_200_000)),
    changed_model(lambda manifest: manifest.update(validation_forward_seed=10_060_000)),
    changed_model(lambda manifest: manifest.update(trailing_policies=[365, 730])),
    changed_model(lambda manifest: manifest.update(trailing_policies=[730])),
    changed_model(lambda manifest: manifest.update(campaigns_per_window=2)),
    lambda report: report.pop("manifest"),
], ids=["shape", "missing_shape", "scenario", "missing_scenario", "kill_switch", "missing_kill_switch", "horizon",
        "missing_horizon", "targets", "missing_targets", "calibration_windows", "validation_windows", "forward_records",
        "window_seeds", "forward_seeds", "policy_order", "missing_policy", "campaigns", "missing_model"])
def test_a_report_whose_model_differs_from_the_committed_one_is_refused(miniature, mutate):
    report = recorded(miniature)
    mutate(report)
    with pytest.raises(InadmissibleReport, match="not the window's frozen simulation model"):
        admits(miniature, report)


def without_rows(phase, **match):
    def mutate(report):
        rows = report[phase]["window_records"]
        rows[:] = [row for row in rows if any(row[key] != value for key, value in match.items())]
    return mutate


def changed_seed(report):
    report["calibration"]["window_records"][0]["seed"] += 100


def duplicated_window(report):
    rows = report["validation"]["window_records"]
    rows.append(copy.deepcopy(rows[0]))


@pytest.mark.parametrize("mutate,refusal", [
    (lambda report: report.pop("calibration"), "no calibration runs"),
    (lambda report: report.pop("validation"), "no validation runs"),
    (without_rows("calibration", shape=SHAPES[1]), "miss or add"),
    (without_rows("calibration", policy=365), "miss or add"),
    (without_rows("validation", scenario="persistent"), "miss or add"),
    (without_rows("validation", shape=SHAPES[0], seed=10_010_000), "not the model's seeds"),
    (changed_seed, "not the model's seeds"),
    (duplicated_window, "not the model's seeds"),
    (lambda report: report["calibration"]["null_forward_losses"].pop("persistent"), "forward records"),
    (lambda report: report["validation"]["null_forward_losses"]["reference"]["730"].pop(), "forward records"),
    (lambda report: report["calibration"]["protocol_settings"].pop("365"), "trailing records"),
], ids=["calibration", "validation", "calibration_shape", "calibration_policy", "validation_scenario",
        "validation_window", "seed", "duplicate", "calibration_forward_records", "validation_forward_records",
        "calibration_policy_settings"])
def test_a_report_missing_a_required_run_is_refused(miniature, mutate, refusal):
    report = recorded(miniature)
    mutate(report)
    with pytest.raises(InadmissibleReport, match=refusal):
        admits(miniature, report)


@pytest.mark.parametrize("phase,policy,changes", [
    ("validation", "730", {"forward_confidence": .99}),
    ("validation", "730", {"forward_retirement_days": 730}),
    ("validation", "730", {"forward_trailing_days": 365}),
    ("calibration", "365", {"forward_drop_days": 730}),
    ("calibration", "730", {"simulation_loss_quantile": .95}),
])
def test_a_report_run_on_settings_other_than_the_windows_is_refused(miniature, phase, policy, changes):
    report = recorded(miniature)
    report[phase]["protocol_settings"][policy] |= changes
    with pytest.raises(InadmissibleReport, match="settings of the .*-day trailing record are not the window's"):
        admits(miniature, report)


@pytest.mark.parametrize("changes,refusal", [
    ({"forward_confidence": .99}, "settings of the 730-day trailing record are not the window's"),
    ({"forward_trailing_days": 365}, "selected the 730-day trailing record but the window's settings hold 365"),
    ({"allocation_enabled": False, "forward_confidence": None}, "enable allocation"),
])
def test_a_report_admits_nothing_for_a_window_with_another_bound_record_or_no_allocation(miniature, changes, refusal):
    settings = ProtocolSettings.model_validate(window_settings(miniature[0]).model_dump() | changes)
    with pytest.raises(InadmissibleReport, match=refusal):
        admits(miniature, recorded(miniature), settings=settings)


def test_a_report_produced_by_other_policy_code_is_refused(miniature, tmp_path):
    from swarms.trading.protocol_simulator import PRODUCER_CODE

    report = recorded(miniature)
    report["code_sha256"]["gates.py"] = "0" * 64
    with pytest.raises(InadmissibleReport, match="producer code"):
        admits(miniature, report)
    other = copy_checkout(tmp_path / "other", [f"swarms/trading/{name}" for name in PRODUCER_CODE])
    (other / "swarms" / "trading" / "statistics.py").write_text("changed statistics")
    with pytest.raises(InadmissibleReport, match="producer code"):
        admits(miniature, recorded(miniature), source_root=other)


def null_full_size(phase, policy, shape_name, scenario):
    def mutate(report):
        for row in report[phase]["window_records"]:
            if (row["policy"], row["shape"], row["scenario"]) == (policy, shape_name, scenario):
                row["null_full_size"] = True
    return mutate


def claimed_passing(report):
    for phase in ("calibration", "validation"):
        for by_policy in report[phase]["summaries"].values():
            for summaries in by_policy.values():
                for summary in summaries.values():
                    summary["targets_pass"] = True
    report["calibration"]["selected_policy"] = 730
    report["policy_accepted"] = True


@pytest.mark.parametrize("mutations,refusal", [
    ([null_full_size("calibration", 730, SHAPES[1], "persistent")],
     "selected the 365-day trailing record but the window's settings hold 730"),
    ([null_full_size("calibration", 730, SHAPES[0], "reference"),
      null_full_size("calibration", 365, SHAPES[1], "persistent")], "selected no trailing record"),
    ([null_full_size("validation", 730, SHAPES[1], "reference")],
     f"Validation of the 730-day trailing record misses the targets in {SHAPES[1]} reference"),
], ids=["first_policy_fails", "every_policy_fails", "validation_fails"])
def test_acceptance_is_recomputed_from_the_records_never_read_from_a_flag(miniature, mutations, refusal):
    report = recorded(miniature)
    for mutate in [*mutations, claimed_passing]:
        mutate(report)
    with pytest.raises(InadmissibleReport, match=refusal):
        admits(miniature, report)


def window_loss(loss):
    def mutate(report):
        report["validation"]["window_records"][0]["null_loss"] = loss
    return mutate


def forward_loss(loss):
    def mutate(report):
        report["validation"]["null_forward_losses"]["reference"]["730"][0] = loss
    return mutate


@pytest.mark.parametrize("mutate", [window_loss(None), window_loss(float("nan")), window_loss(float("inf")),
                                    window_loss(-0.2), forward_loss(float("nan")), forward_loss(float("inf")),
                                    forward_loss(-0.2)],
                         ids=["null_window_loss", "nan_window_loss", "infinite_window_loss", "negative_window_loss",
                              "nan_forward_loss", "infinite_forward_loss", "negative_forward_loss"])
def test_a_report_with_a_null_non_finite_or_negative_loss_freezes_nothing(miniature, tmp_path, mutate):
    from scripts.freeze_window import main

    root = miniature[0]
    report = recorded(miniature)
    mutate(report)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    with pytest.raises(InadmissibleReport, match="loss must be present, finite and non-negative"):
        main(["--inputs", str(root / "plans" / "window.json"), "--admit", str(path), "--source-root", str(root),
              "--output", str(tmp_path / "window.json")])
    assert not (tmp_path / "window.json").exists()


def test_a_report_whose_split_check_alone_fails_admits_its_trailing_record(miniature):
    report = recorded(miniature)
    for phase in ("calibration", "validation"):
        rows = [row for row in report[phase]["window_records"]
                if (row["policy"], row["shape"], row["scenario"]) == (730, SHAPES[1], "persistent")]
        for row in rows:
            row["null_loss"] = 1.0
        summary = summarize_windows(rows, report[phase]["null_forward_losses"]["persistent"]["730"], miniature_model(),
                                    settings=window_settings(miniature[0]))
        assert summary["mean_null_loss"]["split_check_pass"] is False
    assert admits(miniature, report) == 730
