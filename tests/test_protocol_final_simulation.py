"""The final simulation's model (brief 5.9), frozen before it runs: window 1's settings without the kill switch, every
required shape and scenario over six forward years, both trailing records, fresh seeds and the 6-year D20a targets.
v8 reruns v7 on fresh seeds with the mean null loss judged by the larger of its split and direct uppers."""
import json
from pathlib import Path

from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.protocol_simulator import validate_model

MODEL = "plans/protocol-simulation-model-v8.json"
FAILED_MODEL = "plans/protocol-simulation-model-v7.json"
SHAPES_MODEL = "plans/protocol-simulation-model-v6-no-kill-switch-batches-1-20-variations-5-10.json"
PHASES = ("calibration", "validation", "discovery")
PILOT_SEEDS_START = 9_000_000
MARKET = ("search_days", "holdout_days", "prior_trials", "planted_annual_alpha_sharpe", "annual_full_size_volatility",
          "loss_denominator", "loss_measure", "scenarios", "garch",
          "coin_pair_correlation", "within_hypothesis_correlation", "eligible_coins_start", "eligible_coins_end",
          "daily_round_trip_turnover", "daily_coin_volatility", "coin_return_lower_bound", "strategy_common_correlation",
          "reference_exposure", "start_date", "garch_burn_in_days", "simulation_scope", "edge_decay",
          "holdout_kill_switch", "holdout_overlap")


def model(path):
    return json.loads(Path(path).read_text())


def seeds(manifest):
    """Every window and forward record seed a model draws: its windows' per shape since schema 7, per phase before."""
    holders = [manifest, *manifest.get("shapes", {}).values()]
    starts = [(holder[f"{phase}_seed"], manifest[f"{phase}_windows"])
              for holder in holders for phase in PHASES if f"{phase}_seed" in holder]
    starts += [(manifest[f"{phase}_forward_seed"], manifest["forward_records"])
               for phase in PHASES if f"{phase}_forward_seed" in manifest]
    return [start + 100000 * scenario + offset for scenario in range(len(manifest["scenarios"]))
            for start, count in starts for offset in range(count)]


def earlier_seeds():
    paths = [*Path("plans").glob("protocol-simulation-model*.json"),
             Path("tests/fixtures/protocol_simulation_manifest.json")]
    return set().union(*(seeds(model(path)) for path in paths if path.as_posix() != MODEL))


def without_seeds(shapes):
    return {name: {key: value for key, value in shape.items() if not key.endswith("_seed")}
            for name, shape in shapes.items()}


def test_the_final_model_runs_window_1s_settings_on_seeds_no_earlier_run_used():
    manifest = model(MODEL)
    validate_model(manifest, ProtocolSettings.load("plans/protocol-settings.json"))
    drawn = seeds(manifest)
    assert len(drawn) == len(set(drawn))
    assert set(seeds(model(FAILED_MODEL))) <= earlier_seeds()
    assert not set(drawn) & earlier_seeds() and max(drawn) < PILOT_SEEDS_START


def test_the_final_model_changes_from_v7_only_its_seeds_and_the_mean_null_loss_rule():
    manifest, failed = model(MODEL), model(FAILED_MODEL)
    assert {key for key in manifest.keys() | failed.keys() if manifest.get(key) != failed.get(key)} == {
        "shapes", "seed_rule", "uncertainty", "split_check", "direct_upper_z",
        *(f"{phase}_forward_seed" for phase in PHASES)}
    assert without_seeds(manifest["shapes"]) == without_seeds(failed["shapes"])
    assert manifest["direct_upper_z"] == 2.5


def test_the_final_model_holds_every_required_shape_scenario_count_and_the_six_year_targets():
    manifest = model(MODEL)
    shapes = model(SHAPES_MODEL)
    assert {name: (shape["batches_per_campaign"], shape["variations_per_batch"])
            for name, shape in manifest["shapes"].items()} == {
        "batches-20-variations-9": (20, 9), "batches-1-variations-5": (1, 5), "batches-5-variations-5": (5, 5),
        "batches-1-20-variations-5-or-9": ({"between": [1, 20]}, {"one_of": [5, 9]})}
    assert {key: manifest[key] for key in MARKET} == {key: shapes[key] for key in MARKET}
    assert manifest["holdout_kill_switch"] is False and manifest["campaigns_per_window"] == 10
    assert manifest["forward_days"] == 6 * 365
    assert manifest["eligible_coins_growth_days"] == shapes["search_days"] + shapes["holdout_days"] + shapes["forward_days"]
    assert manifest["trailing_policies"] == [730, 365]
    assert [manifest[f"{phase}_windows"] for phase in PHASES] == [1024, 1024, 64]
    assert manifest["forward_records"] == 8192
    assert manifest["targets"] == {"any_null_full_size": 0.05, "mean_null_loss": 0.05, "null_loss_quantile": 0.25}


def test_the_committed_v8_report_is_admitted_with_window_1s_settings_and_the_checkouts_policy_code():
    """Window 1's freeze admits this report only while the policy code that produced it is unchanged, so an edit to
    any of it before the refreeze fails here first."""
    from scripts.freeze_window import admit, checkout_settings
    from swarms.trading.protocol_simulator import admitted_policy

    root = Path(__file__).resolve().parents[1]
    settings = checkout_settings(root)
    report = json.loads((root / "plans/protocol-simulation-results-v8.json").read_text())
    assert report["policy_accepted"] and report["calibration"]["selected_policy"] == 730
    assert admitted_policy(report, model=model(MODEL), settings=settings, source_root=root) == 730
    assert admit(root / "plans/protocol-simulation-results-v8.json", settings, root) == (
        "b4be8fc18ad268defa5237c7a0eebac0e67aeff25e3db346fcfe7385f6eb2c22")
