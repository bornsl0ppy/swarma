from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

import numpy as np
import pandas as pd
import pytest
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from swarms.trading.protocol_simulator import (
    _simulate_window, campaign_shapes, follow_forward, generate_market, null_forward_losses, run_simulation,
    select_policy, simulate_window, summarize_windows, trailing_policy, validate_model,
)
from tests.archived_protocol import FIRST_PRODUCER, FOLLOW_UP_PRODUCER, run_archived_producer

MARKET = "plans/protocol-simulation-model-v6-no-kill-switch-batches-1-20-variations-5-10.json"
V6_ONLY = ("hypotheses_per_campaign", "variations_per_hypothesis", "bound_grid", "diagnostic_bound_if_calibration_fails",
           "calibration_seed", "validation_seed", "discovery_seed")
SHAPE = "batches-3-variations-5"
RETIRING_SEED = 23


def settings(**changes):
    return ProtocolSettings.model_validate(SETTINGS.model_dump() | changes)


def shape(batches, variations, seed):
    return {"batches_per_campaign": batches, "variations_per_batch": variations,
            "calibration_seed": seed, "validation_seed": seed + 10000, "discovery_seed": seed + 20000}


def model(**changes):
    """A model in the final simulation's schema on v6's synthetic market and scenarios: six forward years over a
    universe that grows as in every earlier run, both trailing records, one shape and v8's direct upper z."""
    market = json.loads(Path(MARKET).read_text())
    return {key: value for key, value in market.items() if key not in V6_ONLY} | {
        "schema_version": 7, "forward_days": 2190, "eligible_coins_growth_days": 3560, "trailing_policies": [730, 365],
        "shapes": {SHAPE: shape(3, 5, 10_000_000)}, "calibration_forward_seed": 10_030_000,
        "validation_forward_seed": 10_040_000, "discovery_forward_seed": 10_050_000, "direct_upper_z": 2.5} | changes


def tiny(**changes):
    return model(search_days=30, holdout_days=10, forward_days=120, campaigns_per_window=1,
                 shapes={"batches-1-variations-5": shape(1, 5, 10_000_000), "batches-2-variations-9": shape(2, 9, 10_100_000)},
                 calibration_windows=2, validation_windows=2, discovery_windows=2, forward_records=3,
                 scenarios=model()["scenarios"][:1]) | changes


def window(null_admitted=0, null_loss=0.0, null_full_size=False):
    return {"null_full_size": null_full_size, "null_loss": null_loss, "null_admitted": null_admitted,
            "planted_selected": False, "planted_full_size": False, "planted_full_size_without_retirement": False,
            "null_retired": 0, "planted_retired": 0, "admitted": null_admitted, "overflow": 0, "near_copy": 0,
            "campaigns": 10, "candidates": [], "trials": 3054, "holdout_passed": null_admitted,
            "pbo_skipped_no_eligible_runs": 10}


def split_check_windows(admitted_loss):
    """1,024 windows, 30 of which admit a null: half of them lose nothing and half lose `admitted_loss`."""
    admitting = [window(null_admitted=1, null_loss=loss) for loss in [0.0, admitted_loss] * 15]
    return [window() for _ in range(994)] + admitting


def test_losing_candidate_is_dropped_at_day_90_without_reusing_the_slot():
    days = pd.date_range("2027-01-01", periods=180, tz="UTC")
    returns = pd.Series(np.tile([-0.001, 0.0005], 90), index=days)
    factors = pd.DataFrame(index=days)
    record = follow_forward(returns, factors, pd.Series(dtype=float), settings=SETTINGS)
    assert record.drop_day == 90
    assert record.drop_reason == "raw_loss_day_90"
    assert record.sizes == pytest.approx(np.zeros(180))
    assert record.full_size is False
    assert record.pnl == 0


def test_monthly_sizing_uses_elapsed_frozen_alpha_and_starts_the_next_day():
    days = pd.date_range("2027-01-01", periods=180, tz="UTC")
    factors = pd.DataFrame({"B": np.tile([-0.005, 0.005], 90)}, index=days)
    alpha = np.tile([0.009, 0.011, 0.011, 0.009], 45)
    returns = pd.Series(alpha + 2 * factors.B, index=days)
    record = follow_forward(returns, factors, pd.Series({"B": 2.0}), settings=SETTINGS)
    assert record.drop_day is None
    assert record.sizes[:90] == pytest.approx(np.zeros(90))
    assert record.sizes[90:] == pytest.approx(np.ones(90))
    assert record.full_size is True
    assert record.pnl == pytest.approx(returns.iloc[90:].sum())
    changed = returns.copy()
    changed.iloc[130:] -= 0.5
    revised = follow_forward(changed, factors, pd.Series({"B": 2.0}), settings=SETTINGS)
    assert revised.sizes[:131] == record.sizes[:131]


def test_forward_sizing_needs_allocation_at_a_bound():
    days = pd.date_range("2027-01-01", periods=180, tz="UTC")
    returns = pd.Series(np.tile([0.009, 0.011], 90), index=days)
    with pytest.raises(ValueError, match="allocation enabled at a bound"):
        follow_forward(returns, pd.DataFrame(index=days), pd.Series(dtype=float),
                       settings=settings(allocation_enabled=False, forward_confidence=None))


def decaying_edge():
    days = pd.date_range("2027-01-01", periods=780, tz="UTC")
    oscillation = np.tile([-0.02, 0.02, 0.02, -0.02], 195)
    return pd.Series(oscillation + np.r_[np.full(365, 0.02), np.full(415, 0.0001)], index=days)


@pytest.mark.parametrize("trailing_days,sized_after_decay", [(365, False), (730, True)])
def test_the_trailing_record_sizes_a_decaying_edge_from_its_last_730_or_365_days(trailing_days, sized_after_decay):
    returns = decaying_edge()
    record = follow_forward(returns, pd.DataFrame(index=returns.index), pd.Series(dtype=float),
                            settings=settings(forward_trailing_days=trailing_days))
    assert record.sizes[360] == 1
    assert record.drop_day is None
    assert bool(min(record.sizes[750:]) > 0) is sized_after_decay
    if not sized_after_decay:
        assert record.sizes[750:] == pytest.approx(np.zeros(30))


@pytest.mark.parametrize("changes,drop_day", [({}, 365), ({"forward_trailing_days": 365}, 365),
                                              ({"forward_drop_days": 200}, 200)])
def test_the_negative_alpha_drop_has_its_own_days_apart_from_the_trailing_record(changes, drop_day):
    days = pd.date_range("2027-01-01", periods=780, tz="UTC")
    factors = pd.DataFrame({"B": np.full(780, 0.01)}, index=days)
    negative_alpha = pd.Series(np.tile([-0.02, 0.02, 0.02, -0.02], 195) - 0.001 + factors.B, index=days)
    dropped = follow_forward(negative_alpha, factors, pd.Series({"B": 1}), settings=settings(**changes))
    assert (dropped.drop_day, dropped.drop_reason) == (drop_day, "negative_alpha_after_year")


def late_edge():
    """No alpha for a year and a half, then a strong one: the whole-record bound is below zero at day 540."""
    days = pd.date_range("2027-01-01", periods=1200, tz="UTC")
    return pd.Series(np.r_[np.tile([0.01, -0.01], 270), np.tile([0.03, 0.01], 330)], index=days)


def test_a_record_whose_whole_record_bound_is_not_positive_at_its_retirement_day_is_never_sized_again():
    from swarms.trading.statistics import sharpe_lower_bound

    returns = late_edge()
    flat, empty = pd.DataFrame(index=returns.index), pd.Series(dtype=float)
    assert sharpe_lower_bound(returns.iloc[:540], .95, settings=SETTINGS) <= 0
    retiring = settings(forward_retirement_days=540)
    record = follow_forward(returns, flat, empty, settings=retiring)
    assert (record.drop_day, record.drop_reason) == (540, "retired")
    assert record.sizes[540:] == pytest.approx(np.zeros(660))
    kept = follow_forward(returns, flat, empty, settings=settings(forward_retirement_days=1200))
    assert kept.drop_reason is None and kept.full_size and kept.sizes[:540] == record.sizes[:540]
    assert follow_forward(returns, flat, empty, settings=retiring, retire=False) == kept
    assert follow_forward(returns, flat, empty, settings=settings(forward_retirement_days=1100)).drop_reason is None


def test_drawdown_is_a_daily_drop_and_raw_losses_stop_exposure_between_reviews():
    days = pd.date_range("2027-01-01", periods=240, tz="UTC")
    values = np.r_[np.tile([0.015, 0.025], 45), np.tile([-0.03, -0.04], 75)]
    returns = pd.Series(values, index=days)
    record = follow_forward(returns, pd.DataFrame(index=days), pd.Series(dtype=float), settings=SETTINGS)
    assert record.drop_reason == "drawdown"
    assert 90 < record.drop_day < 240
    losing_day = int(np.flatnonzero(np.cumsum(values) < 0)[0])
    assert record.sizes[losing_day + 1:] == pytest.approx(np.zeros(239 - losing_day))


def test_forward_drawdown_retains_prior_worst_loss_as_annual_volatility_changes():
    count = 3650
    recovery = np.sqrt(count) / (2.5 * np.sqrt(365)) - 1
    days = pd.date_range("2027-01-01", periods=count + 1, tz="UTC")
    returns = pd.Series([-1.0] + [recovery] * count, index=days)
    record = follow_forward(returns, pd.DataFrame(index=days), pd.Series(dtype=float), settings=SETTINGS)
    assert record.drop_reason == "drawdown"
    assert record.drop_day == count + 1


def test_forward_drawdown_checks_the_first_two_observations_before_a_recovery():
    days = pd.date_range("2027-01-01", periods=180, tz="UTC")
    returns = pd.Series([-0.01, -0.0101] + [0.02] * 178, index=days)
    record = follow_forward(returns, pd.DataFrame(index=days), pd.Series(dtype=float), settings=SETTINGS)
    assert record.drop_day == 2
    assert record.drop_reason == "drawdown"
    assert record.sizes == pytest.approx(np.zeros(180))


def test_reference_market_is_reproducible_correlated_and_grows_its_universe_as_every_earlier_run_did():
    manifest = model()
    market = generate_market(manifest, manifest["scenarios"][0], seed=17, settings=SETTINGS)
    repeated = generate_market(manifest, manifest["scenarios"][0], seed=17, settings=SETTINGS)
    pd.testing.assert_frame_equal(market.factors, repeated.factors)
    assert len(market.factors) == 2100 + 365 + 2190
    assert market.eligible_counts[:3560] == tuple(np.linspace(20, 100, 3560).astype(int))
    assert set(market.eligible_counts[3559:]) == {100}
    assert market.factors.columns.to_list() == ["B", "M_LS", "M_LO"]
    correlations = market.coin_returns.iloc[:, :20].corr().to_numpy()
    assert 0.5 < correlations[np.triu_indices(20, 1)].mean() < 0.7
    assert market.factors.std().min() > 0


def test_synthetic_momentum_ranking_ends_one_full_day_before_rebalancing():
    manifest = model(eligible_coins_end=20)
    market = generate_market(manifest, manifest["scenarios"][0], seed=17, settings=SETTINGS)
    daily = market.coin_returns.to_numpy()
    closes = np.cumsum(np.log1p(daily), axis=0)

    def weights(day):
        momentum = closes[day - 2] - closes[day - 32]
        ranked = np.argsort(momentum, kind="stable")
        target = np.zeros((3, 20))
        target[0] = 1 / 20
        target[1, ranked[-6:]] = 0.5 / 6
        target[1, ranked[:6]] = -0.5 / 6
        target[2, ranked[-6:]] = 1 / 6
        return target

    today = weights(60)
    drifted = weights(59) * (1 + daily[59])
    expected = (today @ daily[60] - np.abs(today - drifted).sum(axis=1) * 0.0005
                - today.sum(axis=1) * 0.00001)
    np.testing.assert_allclose(market.factors.iloc[60], expected, atol=1e-14)


def test_full_policy_discovers_a_distributed_edge_and_counts_every_declared_trial():
    manifest = model(campaigns_per_window=2, planted_annual_alpha_sharpe=8.0)
    outcome = simulate_window(manifest, SHAPE, manifest["scenarios"][0], seed=23, planted=True, settings=SETTINGS)
    assert outcome["trials"] == 1054 + 2 * 3 * 5
    assert outcome["planted_selected"] is True
    assert outcome["planted_full_size"] is True
    assert outcome["admitted"] <= 5
    assert len({row["hypothesis_id"] for row in outcome["candidates"]
                if row["campaign"] == 0}) <= 3
    assert all(all(row["checks"].values()) for row in outcome["candidates"])
    assert all(row["pbo"] < 0.5 for row in outcome["candidates"])
    assert outcome["null_loss"] >= 0
    assert (outcome["shape"], outcome["policy"]) == (SHAPE, 730)


def test_five_admissions_are_not_refilled_after_drops_and_overflow_order_is_recorded():
    manifest = model(campaigns_per_window=4, planted_hypotheses=12, planted_annual_alpha_sharpe=8.0,
                     planted_hypothesis_sharpe_step=2.0, planted_forward_sharpe=-8.0)
    outcome = simulate_window(manifest, SHAPE, manifest["scenarios"][0], seed=23, planted=True, settings=SETTINGS)
    assert outcome["campaigns"] == 2
    assert outcome["admitted"] == 5
    assert outcome["overflow"] == 1
    assert outcome["candidates"][-1]["route"] == "overflow"
    assert [row["position"] for row in outcome["candidates"][:-1]] == [1, 2, 3, 4, 5]
    assert all(row["drop_day"] is not None for row in outcome["candidates"][:-1])
    assert len({row["hypothesis_id"] for row in outcome["candidates"]}) == 6


def test_a_disabled_kill_switch_admits_the_candidate_the_holdout_would_drop():
    manifest = model(campaigns_per_window=2, prior_trials=0, holdout_kill_switch=True)
    scenario = manifest["scenarios"][0]
    enabled = simulate_window(manifest, SHAPE, scenario, seed=48, settings=SETTINGS)
    undeclared = {key: value for key, value in manifest.items() if key != "holdout_kill_switch"}
    assert simulate_window(undeclared, SHAPE, scenario, seed=48, settings=SETTINGS) == enabled
    disabled = simulate_window(manifest | {"holdout_kill_switch": False}, SHAPE, scenario, seed=48, settings=SETTINGS)
    dropped, = enabled["candidates"]
    admitted, = disabled["candidates"]
    assert not all(dropped["holdout_checks"].values())
    assert enabled["holdout_passed"] == enabled["admitted"] == enabled["null_admitted"] == 0
    assert "pnl" not in dropped and "route" not in dropped
    assert admitted["holdout_checks"] == dropped["holdout_checks"]
    assert disabled["holdout_passed"] == disabled["admitted"] == disabled["null_admitted"] == 1
    assert (admitted["route"], admitted["position"]) == ("slot", 1)
    assert disabled["null_loss"] == max(0.0, -admitted["pnl"])


def test_slot_admission_refuses_a_near_copy_of_a_slot_holder_through_the_shared_admission_function():
    manifest = model(campaigns_per_window=2, planted_hypotheses=6, planted_annual_alpha_sharpe=8.0,
                     strategy_common_correlation=0.85, holdout_kill_switch=False, prior_trials=0)
    outcome = simulate_window(manifest, SHAPE, manifest["scenarios"][0], seed=23, planted=True, settings=SETTINGS)
    holder, copy = outcome["candidates"]
    assert (holder["campaign"], holder["route"], holder["position"]) == (0, "slot", 1)
    assert (copy["campaign"], copy["route"], copy["holder"]) == (1, "near_copy", holder["run_id"])
    assert "pnl" not in copy
    assert (outcome["admitted"], outcome["near_copy"], outcome["overflow"]) == (1, 1, 0)


def test_a_window_runs_its_campaigns_once_and_sizes_them_once_per_trailing_policy():
    manifest = model(campaigns_per_window=2, planted_annual_alpha_sharpe=8.0)
    longer, shorter = _simulate_window(manifest, SHAPE, manifest["scenarios"][0], 23, [730, 365], True,
                                       settings=SETTINGS)
    sizing = {"full_size", "pnl", "drop_day", "drop_reason", "full_size_without_retirement"}
    window_sizing = {"policy", "null_full_size", "null_loss", "null_retired", "planted_full_size", "planted_retired",
                     "planted_full_size_without_retirement"}

    def history(outcome):
        return ({key: value for key, value in outcome.items() if key not in window_sizing | {"candidates"}},
                [{key: value for key, value in row.items() if key not in sizing} for row in outcome["candidates"]])

    assert (longer["policy"], shorter["policy"]) == (730, 365)
    assert history(longer) == history(shorter)
    assert longer == simulate_window(manifest, SHAPE, manifest["scenarios"][0], 23, True, settings=SETTINGS)
    assert shorter == simulate_window(manifest, SHAPE, manifest["scenarios"][0], 23, True,
                                      settings=trailing_policy(SETTINGS, 365))


def test_a_planted_edge_that_retires_records_what_it_would_have_reached_without_retirement():
    manifest = model(campaigns_per_window=1, planted_annual_alpha_sharpe=8.0, planted_forward_sharpe=2.0)
    retiring = settings(forward_retirement_days=120, forward_drop_days=2190)
    outcome = simulate_window(manifest, SHAPE, manifest["scenarios"][0], seed=RETIRING_SEED, planted=True,
                              settings=retiring)
    planted, = [row for row in outcome["candidates"] if row["genuine"]]
    assert (planted["drop_day"], planted["drop_reason"]) == (120, "retired")
    assert planted["full_size_without_retirement"] is True and planted["full_size"] is False
    assert outcome["planted_retired"] == 1
    assert (outcome["planted_full_size"], outcome["planted_full_size_without_retirement"]) == (False, True)
    unretired = simulate_window(manifest, SHAPE, manifest["scenarios"][0], seed=RETIRING_SEED, planted=True,
                                settings=settings(forward_drop_days=2190, forward_retirement_days=2190))
    assert unretired["planted_full_size"] is True and unretired["planted_retired"] == 0



def test_drawn_campaign_shapes_cover_their_ranges_per_campaign_and_repeat_for_a_window_seed():
    assert campaign_shapes(shape(20, 9, 0), 10, 7) == [(20, 9)] * 10
    drawn_shape = shape({"between": [1, 20]}, {"one_of": [5, 9]}, 0)
    drawn = {seed: campaign_shapes(drawn_shape, 10, seed) for seed in range(100)}
    assert campaign_shapes(drawn_shape, 10, 7) == drawn[7]
    assert len({tuple(shapes) for shapes in drawn.values()}) == 100
    assert all(len(shapes) == 10 and len(set(shapes)) > 1 for shapes in drawn.values())
    assert {batches for shapes in drawn.values() for batches, _ in shapes} == set(range(1, 21))
    assert {variations for shapes in drawn.values() for _, variations in shapes} == {5, 9}
    mixed = campaign_shapes(drawn_shape | {"batches_per_campaign": 3}, 10, 7)
    assert {batches for batches, _ in mixed} == {3} and {variations for _, variations in mixed} == {5, 9}


def test_a_drawn_shape_changes_nothing_but_each_campaigns_batch_and_variation_counts():
    drawn_shape = shape({"between": [2, 4]}, {"one_of": [5, 9]}, 0)
    manifest = model(campaigns_per_window=1, prior_trials=0, planted_annual_alpha_sharpe=8.0,
                     shapes={"drawn": drawn_shape})
    (batches, variations), = campaign_shapes(drawn_shape, 1, 23)
    drawn = simulate_window(manifest, "drawn", manifest["scenarios"][0], seed=23, planted=True, settings=SETTINGS)
    fixed_manifest = manifest | {"shapes": {"drawn": shape(batches, variations, 0)}}
    fixed = simulate_window(fixed_manifest, "drawn", manifest["scenarios"][0], seed=23, planted=True, settings=SETTINGS)
    assert drawn == fixed
    assert drawn["trials"] == batches * variations and drawn["planted_selected"] is True
    manifest = manifest | {"campaigns_per_window": 3}
    shapes = campaign_shapes(drawn_shape, 3, 21)
    outcome = simulate_window(manifest, "drawn", manifest["scenarios"][0], seed=21, settings=SETTINGS)
    assert len(set(shapes)) == 3 and outcome["campaigns"] == 3
    assert outcome["trials"] == sum(batches * variations for batches, variations in shapes)


def test_planted_hypotheses_fill_the_first_declared_batches_across_campaign_shapes():
    drawn_shape = shape({"between": [2, 3]}, 5, 0)
    manifest = model(campaigns_per_window=2, shapes={"drawn": drawn_shape}, planted_hypotheses=3,
                     planted_annual_alpha_sharpe=8.0, planted_hypothesis_sharpe_step=2.0, prior_trials=0)
    assert campaign_shapes(drawn_shape, 2, 32) == [(2, 5), (3, 5)]
    outcome = simulate_window(manifest, "drawn", manifest["scenarios"][0], seed=32, planted=True, settings=SETTINGS)
    planted = {(row["campaign"], row["hypothesis_id"]) for row in outcome["candidates"] if row["genuine"]}
    assert planted == {(0, "c0:h0"), (0, "c0:h1"), (1, "c1:h0")}


@pytest.mark.parametrize("declared", [
    {"variations_per_batch": 7}, {"variations_per_batch": {"one_of": [5, 7]}}, {"variations_per_batch": {"between": [5, 9]}},
    {"batches_per_campaign": 0}, {"batches_per_campaign": {"between": [0, 20]}}, {"batches_per_campaign": [1, 20]},
])
def test_a_model_declares_batches_of_5_or_9_variations_in_campaigns_of_at_least_one_batch(declared):
    with pytest.raises(ValueError, match="batch|count"):
        validate_model(model(shapes={SHAPE: shape(3, 5, 10_000_000) | declared}), SETTINGS)
    validate_model(model(shapes={SHAPE: shape({"between": [1, 20]}, {"one_of": [5, 9]}, 10_000_000)}), SETTINGS)


@pytest.mark.parametrize("declared", [{}, {"direct_upper_z": None}, {"direct_upper_z": 0}, {"direct_upper_z": -2.5},
                                      {"direct_upper_z": True}, {"direct_upper_z": "2.5"},
                                      {"direct_upper_z": float("nan")}, {"direct_upper_z": float("inf")}],
                         ids=["missing", "null", "zero", "negative", "boolean", "text", "nan", "infinite"])
def test_a_model_declares_its_direct_upper_z_as_a_positive_number(declared):
    manifest = {key: value for key, value in model().items() if key != "direct_upper_z"} | declared
    with pytest.raises(ValueError, match="direct_upper_z"):
        validate_model(manifest, SETTINGS)
    validate_model(model(), SETTINGS)


def test_zero_admissions_bound_mean_loss_through_the_split_and_zero_the_loss_tail():
    records = [0.0] * 6000 + [0.5] * 2000 + [2.0] * 192
    report = summarize_windows([window() for _ in range(1024)], records, model(), settings=SETTINGS)
    losses = np.asarray(records)
    record_upper = losses.mean() + 2 * losses.std(ddof=1) / np.sqrt(len(losses))
    assert report["null_admitted"]["upper"] == pytest.approx(5 * 4 / 1028)
    assert report["any_null_admitted"]["upper"] == pytest.approx(4 / 1028)
    assert report["admitted_null_loss"]["upper"] == pytest.approx(record_upper)
    assert report["admitted_null_loss"]["records"] == 8192
    assert report["mean_null_loss"]["estimate"] == 0
    assert report["mean_null_loss"]["upper"] == pytest.approx(5 * 4 / 1028 * record_upper)
    assert "unresolved" not in report["mean_null_loss"]
    assert report["null_loss_quantile"]["upper"] == 0
    assert report["null_loss_quantile"]["zero_by_rare_admission"] is True
    assert report["targets_pass"] is True


@pytest.mark.parametrize("admitted_loss,consistent", [(0.2, True), (2.0, False)])
def test_the_split_check_against_the_direct_window_losses_is_reported_and_fails_no_scenario(admitted_loss, consistent):
    report = summarize_windows(split_check_windows(admitted_loss), [0.0, 0.2] * 4096, model(), settings=SETTINGS)
    measured = report["mean_null_loss"]
    assert measured["direct_estimate"] == pytest.approx(15 * admitted_loss / 1024)
    assert measured["estimate"] == pytest.approx(30 / 1024 * 0.1)
    assert measured["split_upper"] < 0.05 and measured["direct_upper"] < 0.05
    assert report["null_loss_quantile"]["upper"] == 0
    assert report["any_null_full_size"]["upper"] < 0.05
    assert measured["split_check_pass"] is consistent
    assert report["targets_pass"] is True


def mean_loss_target_passes(rows, records, limit):
    targets = {"any_null_full_size": .05, "mean_null_loss": limit, "null_loss_quantile": .25}
    return summarize_windows(rows, records, model(targets=targets), settings=SETTINGS)["targets_pass"]


def test_a_direct_upper_at_or_above_the_target_fails_it_although_the_split_check_passes():
    rows = [window() for _ in range(1023)] + [window(null_admitted=1, null_loss=20.0)]
    records = [0.0, 0.2] * 4096
    report = summarize_windows(rows, records, model(), settings=SETTINGS)
    measured = report["mean_null_loss"]
    assert measured["split_check_pass"] is True
    direct_upper = measured["direct_estimate"] + model()["direct_upper_z"] * measured["direct_standard_error"]
    assert measured["direct_upper"] == pytest.approx(direct_upper)
    assert measured["split_upper"] < 0.05 <= measured["direct_upper"] == measured["upper"]
    assert report["targets_pass"] is False
    assert not mean_loss_target_passes(rows, records, measured["direct_upper"])
    assert mean_loss_target_passes(rows, records, np.nextafter(measured["direct_upper"], np.inf))


@pytest.mark.parametrize("direct_upper_z", [2.5, 3.0])
def test_the_direct_upper_adds_the_models_standard_errors_and_the_split_upper_the_settings(direct_upper_z):
    rows, records = split_check_windows(2.0), [0.0, 0.2] * 4096
    report = summarize_windows(rows, records, model(direct_upper_z=direct_upper_z), settings=SETTINGS)
    measured = report["mean_null_loss"]
    direct_upper = measured["direct_estimate"] + direct_upper_z * measured["direct_standard_error"]
    assert measured["direct_upper"] == pytest.approx(direct_upper)
    forward = np.asarray(records)
    record_upper = forward.mean() + 2 * forward.std(ddof=1) / np.sqrt(len(forward))
    assert report["admitted_null_loss"]["upper"] == pytest.approx(record_upper)
    assert measured["split_upper"] == pytest.approx(report["null_admitted"]["upper"] * record_upper)


def test_a_direct_upper_that_holds_at_two_standard_errors_fails_at_two_and_a_half():
    rows, records = split_check_windows(2.15), [0.0, 0.2] * 4096
    at_two = summarize_windows(rows, records, model(direct_upper_z=2.0), settings=SETTINGS)
    at_two_and_a_half = summarize_windows(rows, records, model(direct_upper_z=2.5), settings=SETTINGS)
    assert at_two["mean_null_loss"]["split_upper"] < 0.05
    assert at_two["mean_null_loss"]["direct_upper"] < 0.05 <= at_two_and_a_half["mean_null_loss"]["direct_upper"]
    assert at_two["targets_pass"] is True and at_two_and_a_half["targets_pass"] is False


def test_a_split_upper_at_or_above_the_target_fails_it():
    rows = [window() for _ in range(1024)]
    records = [0.0, 6.0] * 4096
    report = summarize_windows(rows, records, model(), settings=SETTINGS)
    measured = report["mean_null_loss"]
    split_upper = report["null_admitted"]["upper"] * report["admitted_null_loss"]["upper"]
    assert measured["split_upper"] == pytest.approx(split_upper)
    assert measured["direct_upper"] == 0 and measured["upper"] == measured["split_upper"] >= 0.05
    assert report["targets_pass"] is False
    assert not mean_loss_target_passes(rows, records, measured["split_upper"])
    assert mean_loss_target_passes(rows, records, np.nextafter(measured["split_upper"], np.inf))


@pytest.mark.parametrize("loss", [None, float("nan"), float("inf")], ids=["null", "nan", "infinite"])
def test_a_null_or_non_finite_loss_is_refused_before_any_target_is_judged(loss):
    rows, records = split_check_windows(0.2), [0.0, 0.2] * 4096
    with pytest.raises(ValueError, match="finite"):
        summarize_windows([*rows[:-1], rows[-1] | {"null_loss": loss}], records, model(), settings=SETTINGS)
    with pytest.raises(ValueError, match="finite"):
        summarize_windows(rows, [loss, *records[1:]], model(), settings=SETTINGS)


def test_a_negative_loss_is_refused_before_any_target_is_judged():
    rows, records = split_check_windows(0.2), [0.0, 0.2] * 4096
    with pytest.raises(ValueError, match="non-negative"):
        summarize_windows([*rows[:-1], rows[-1] | {"null_loss": -0.2}], records, model(), settings=SETTINGS)
    with pytest.raises(ValueError, match="non-negative"):
        summarize_windows(rows, [-0.2, *records[1:]], model(), settings=SETTINGS)


def test_a_window_record_without_its_loss_is_refused():
    rows = split_check_windows(0.2)
    lossless = {key: value for key, value in rows[-1].items() if key != "null_loss"}
    with pytest.raises(ValueError, match="finite"):
        summarize_windows([*rows[:-1], lossless], [0.0, 0.2] * 4096, model(), settings=SETTINGS)


def test_an_upper_that_overflows_is_refused_before_any_target_is_judged():
    rows = [window(null_admitted=1, null_loss=1e308) for _ in range(1024)]
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite"):
        summarize_windows(rows, [0.0, 0.2] * 4096, model(), settings=SETTINGS)


def test_frequent_admissions_bound_the_loss_tail_by_its_order_statistic():
    rows = [window(null_admitted=1, null_loss=0.01 * (index % 50)) for index in range(100)]
    rows += [window() for _ in range(924)]
    report = summarize_windows(rows, [0.0, 0.2] * 4096, model(), settings=SETTINGS)
    tail = report["null_loss_quantile"]
    assert report["any_null_admitted"]["upper"] > 0.05
    assert tail["zero_by_rare_admission"] is False
    assert tail["upper"] == tail["order_statistic_upper"] > 0
    assert report["null_admitted"]["estimate"] == pytest.approx(100 / 1024)


def test_the_summary_reports_retirements_and_discovery_without_retirement():
    retired = [window() | {"admitted": 1, "planted_retired": 1, "planted_full_size_without_retirement": True}
               for _ in range(3)]
    kept = [window() | {"admitted": 2, "planted_full_size": True, "planted_full_size_without_retirement": True}
            for _ in range(5)]
    nulls = [window(null_admitted=1) | {"null_retired": 1} for _ in range(2)]
    report = summarize_windows(retired + kept + nulls, [0.0, 0.2], model(), settings=SETTINGS)
    assert report["retired"] == {"null": 2, "planted": 3, "planted_admitted": 13}
    assert report["planted_full_size"]["estimate"] == .5
    assert report["planted_full_size_without_retirement"]["estimate"] == .8


def test_null_forward_record_sizes_a_search_frozen_null_after_the_holdout_under_each_trailing_policy():
    manifest = model(search_days=200, holdout_days=50, forward_days=800)
    scenario = manifest["scenarios"][1]
    losses = null_forward_losses(manifest, scenario, 16, [730, 365], settings=SETTINGS)
    from swarms.trading.protocol_simulator import _innovations
    from swarms.trading.statistics import fit_alpha

    market = generate_market(manifest, scenario, 16, settings=SETTINGS)
    rng = np.random.default_rng(np.random.SeedSequence([16, 1]))
    common, hypothesis, variation = _innovations(rng, 1050, 3, manifest, scenario).T
    alpha = (np.sqrt(0.15) * common + np.sqrt(0.75) * hypothesis + np.sqrt(0.1) * variation) / np.sqrt(365)
    returns = pd.Series(alpha + market.factors.to_numpy() @ [0.5, 0.2, 0.1], index=market.factors.index)
    exposures = fit_alpha(returns.iloc[:200], market.factors.iloc[:200], settings=SETTINGS).exposures
    risk_unit = returns.iloc[:200].std(ddof=1) * np.sqrt(365)
    expected = [max(0.0, -follow_forward(returns.iloc[250:], market.factors.iloc[250:], exposures,
                                          settings=trailing_policy(SETTINGS, days)).pnl / risk_unit)
                for days in (730, 365)]
    assert losses == pytest.approx(expected, rel=1e-12)
    assert null_forward_losses(manifest, scenario, 16, [730, 365], settings=SETTINGS) == losses


def test_calibration_runs_every_trailing_policy_and_validation_and_discovery_only_the_selected_one():
    manifest = tiny(targets={"any_null_full_size": .9, "mean_null_loss": 100., "null_loss_quantile": 100.},
                    calibration_windows=8, validation_windows=8)
    relaxed = settings(simulation_loss_quantile=.6)
    report = run_simulation(manifest, settings=relaxed)
    assert report == run_simulation(manifest, workers=2, settings=relaxed)
    assert report["manifest_sha256"] == sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    calibration = report["calibration"]
    assert calibration["selected_policy"] == 730 and report["policy_accepted"] is True
    assert calibration["protocol_settings"] == {str(days): trailing_policy(relaxed, days).model_dump() for days in (730, 365)}
    assert set(calibration["summaries"]) == set(manifest["shapes"])
    assert all(set(by_policy) == {"730", "365"} for by_policy in calibration["summaries"].values())
    for phase in ("validation", "discovery"):
        assert report[phase]["protocol_settings"] == {"730": relaxed.model_dump()}
        assert all(set(by_policy) == {"730"} for by_policy in report[phase]["summaries"].values())
        assert {row["policy"] for row in report[phase]["window_records"]} == {730}
    cells = {}
    for phase in ("calibration", "validation", "discovery"):
        for row in report[phase]["window_records"]:
            cells.setdefault((phase, row["shape"], row["policy"]), set()).add(row["seed"])
    assert cells[("calibration", "batches-1-variations-5", 365)] == set(range(10_000_000, 10_000_008))
    assert cells[("validation", "batches-2-variations-9", 730)] == set(range(10_110_000, 10_110_008))
    assert cells[("discovery", "batches-1-variations-5", 730)] == {10_020_000, 10_020_001}
    start = manifest["validation_forward_seed"]
    assert report["validation"]["null_forward_losses"]["reference"]["730"] == [
        null_forward_losses(manifest, manifest["scenarios"][0], seed, [730], settings=relaxed)[0]
        for seed in range(start, start + 3)]
    assert all(len(losses) == 3 for scenario in report["calibration"]["null_forward_losses"].values()
               for losses in scenario.values())


def test_with_no_policy_passing_calibration_nothing_runs_after_it_and_nothing_is_accepted():
    report = run_simulation(tiny(targets={"any_null_full_size": .001, "mean_null_loss": 100., "null_loss_quantile": 100.},
                                 calibration_windows=8), settings=settings(simulation_loss_quantile=.6))
    assert report["calibration"]["selected_policy"] is None and report["policy_accepted"] is False
    assert "validation" not in report and "discovery" not in report


def test_calibration_selects_the_first_declared_policy_that_passes_every_shape_and_scenario():
    def summaries(passing):
        return {shape_name: {policy: {scenario: {"targets_pass": (shape_name, policy, scenario) not in passing}
                                      for scenario in ("reference", "persistent")} for policy in ("730", "365")}
                for shape_name in ("full", "drawn")}

    assert select_policy(summaries(set()), [730, 365]) == 730
    assert select_policy(summaries({("drawn", "730", "persistent")}), [730, 365]) == 365
    assert select_policy(summaries({("drawn", "730", "persistent")}), [365, 730]) == 365
    assert select_policy(summaries({("full", "730", "reference"), ("drawn", "365", "persistent")}), [730, 365]) is None


def test_calibration_selects_a_policy_whose_split_check_alone_fails():
    failing_split_check = summarize_windows(split_check_windows(2.0), [0.0, 0.2] * 4096, model(), settings=SETTINGS)
    passing = summarize_windows(split_check_windows(0.2), [0.0, 0.2] * 4096, model(), settings=SETTINGS)
    assert failing_split_check["mean_null_loss"]["split_check_pass"] is False
    summaries = {SHAPE: {"730": {"persistent": failing_split_check}, "365": {"persistent": passing}}}
    assert select_policy(summaries, [730, 365]) == 730


@pytest.mark.parametrize("changes", [
    {"shapes": {SHAPE: shape(3, 5, 10_000_000) | {"validation_seed": 10_000_000}}},
    {"shapes": {SHAPE: shape(3, 5, 10_000_000), "other": shape(5, 5, 10_000_000)}},
    {"validation_forward_seed": 10_010_000},
    {"discovery_forward_seed": 10_000_000 - 8000},
])
def test_overlapping_simulation_seeds_are_rejected_before_execution(changes):
    with pytest.raises(ValueError, match="seeds"):
        run_simulation(model(**changes), settings=SETTINGS)


def test_a_simulation_runs_only_on_settings_that_allocate_at_a_bound_and_on_frozen_targets():
    with pytest.raises(ValueError, match="enable allocation"):
        run_simulation(tiny(), settings=settings(allocation_enabled=False, forward_confidence=None))
    with pytest.raises(ValueError, match="D20a targets"):
        run_simulation(tiny(targets={"any_null_full_size": .05}), settings=SETTINGS)
    with pytest.raises(ValueError, match="trailing records"):
        run_simulation(tiny(trailing_policies=[730, 730]), settings=SETTINGS)


def test_the_producer_files_alone_replay_a_window_as_an_archived_producer(tmp_path):
    from swarms.trading.protocol_simulator import PRODUCER_CODE, producer_code

    archive = tmp_path / "producer.zip"
    with ZipFile(archive, "w") as producer:
        for name in PRODUCER_CODE:
            producer.write(Path("swarms/trading") / name, name)
    assert producer_code() == {name: sha256((Path("swarms/trading") / name).read_bytes()).hexdigest()
                               for name in PRODUCER_CODE} == producer_code(".")
    manifest = model(campaigns_per_window=1, planted_annual_alpha_sharpe=8.0)
    scenario = manifest["scenarios"][0]
    expected = simulate_window(manifest, SHAPE, scenario, 23, True, settings=SETTINGS)
    assert run_archived_producer(str(archive), [["simulate_window", [manifest, SHAPE, scenario, 23, True],
                                                 SETTINGS.model_dump()]]) == [expected]


@pytest.fixture
def follow_up_model():
    return json.loads(Path("plans/protocol-simulation-model.json").read_text())


def test_follow_up_model_calibrates_on_1024_windows_with_seeds_unused_by_the_recorded_run(follow_up_model):
    archived = json.loads(Path("tests/fixtures/protocol_simulation_manifest.json").read_text())
    manifest = follow_up_model

    def seeds(model, groups):
        return {seed for scenario in range(len(model["scenarios"])) for field, count in groups
                for seed in range(model[field] + 100000 * scenario, model[field] + 100000 * scenario + count)}

    phases = ("calibration", "validation", "discovery")
    earlier = seeds(archived, [(f"{phase}_seed", archived[f"{phase}_windows"]) for phase in phases])
    groups = ([(f"{phase}_seed", manifest[f"{phase}_windows"]) for phase in phases]
              + [(f"{phase}_forward_seed", manifest["forward_records"]) for phase in phases])
    current = seeds(manifest, groups)
    assert manifest["calibration_windows"] >= 1024
    assert manifest["forward_records"] >= 1024
    assert len(current) == 3 * sum(count for _, count in groups)
    assert not earlier & current
    assert [scenario["name"] for scenario in manifest["scenarios"]] == ["reference", "persistent", "heavier_tails"]


def test_recorded_simulation_matches_the_frozen_manifest_code_and_validation_seeds():
    manifest = json.loads(Path("tests/fixtures/protocol_simulation_manifest.json").read_text())
    report = json.loads(Path("plans/protocol-simulation-results.json").read_text())
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    assert report["manifest_sha256"] == sha256(canonical.encode()).hexdigest()
    with ZipFile(FIRST_PRODUCER) as archive:
        for name, expected in report["code_sha256"].items():
            assert sha256(archive.read(name)).hexdigest() == expected
    for scenario_number, scenario in enumerate(manifest["scenarios"]):
        rows = [row for row in report["window_records"]["validation"]
                if row["scenario"] == scenario["name"]]
        start = manifest["validation_seed"] + 100000 * scenario_number
        assert {row["seed"] for row in rows} == set(range(start, start + manifest["validation_windows"]))
        assert len(rows) == manifest["validation_windows"]
        assert all(row["confidence"] == report["evaluated_bound"] for row in rows)


@pytest.mark.parametrize("scenario_number", [0, 1, 2])
def test_archived_producer_replays_a_recorded_validation_window(scenario_number):
    manifest = json.loads(Path("tests/fixtures/protocol_simulation_manifest.json").read_text())
    report = json.loads(Path("plans/protocol-simulation-results.json").read_text())
    seed = manifest["validation_seed"] + 100000 * scenario_number
    recorded = next(row for row in report["window_records"]["validation"] if row["seed"] == seed)
    replayed, = run_archived_producer(FIRST_PRODUCER, [
        ["simulate_window", [manifest, manifest["scenarios"][scenario_number], seed, report["evaluated_bound"]], None]])
    assert replayed == recorded


@pytest.fixture(scope="module")
def follow_up():
    return json.loads(Path("plans/protocol-simulation-results-v3.json").read_text())


def test_follow_up_results_record_the_frozen_model_window_and_producer(follow_up, follow_up_model):
    from tests.archived_protocol import archived_window

    manifest = follow_up_model
    assert follow_up["manifest"] == manifest
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    assert follow_up["manifest_sha256"] == sha256(canonical.encode()).hexdigest()
    definition = archived_window("plans/protocol-simulation-window.json")
    assert follow_up["window_sha256"] == definition.sha256
    assert follow_up["protocol_settings"] == definition.settings
    with ZipFile(FOLLOW_UP_PRODUCER) as archive:
        assert sorted(archive.namelist()) == sorted(follow_up["code_sha256"])
        for name, expected in follow_up["code_sha256"].items():
            assert definition.code_hashes[f"swarms/trading/{name}"] == expected
            assert sha256(archive.read(name)).hexdigest() == expected
    for phase in ("calibration", "validation", "discovery"):
        for scenario_number, scenario in enumerate(manifest["scenarios"]):
            start = manifest[f"{phase}_seed"] + 100000 * scenario_number
            rows = [row for row in follow_up["window_records"][phase] if row["scenario"] == scenario["name"]]
            assert {row["seed"] for row in rows} == set(range(start, start + manifest[f"{phase}_windows"]))
            records = follow_up["null_forward_losses"][phase][scenario["name"]]
            assert all(len(losses) == manifest["forward_records"] for losses in records.values())


def test_follow_up_summaries_and_verdict_follow_from_the_recorded_records(follow_up):
    manifest = follow_up["manifest"]
    names = [scenario["name"] for scenario in manifest["scenarios"]]
    calls, expected = [], []
    for phase in ("calibration", "validation", "discovery"):
        for name in names:
            rows = [row for row in follow_up["window_records"][phase] if row["scenario"] == name]
            for bound, losses in follow_up["null_forward_losses"][phase][name].items():
                windows = [row for row in rows if row["confidence"] == float(bound)]
                calls.append(["summarize_windows", [windows, losses, manifest], follow_up["protocol_settings"]])
                recorded = follow_up[phase][name]
                expected.append(recorded[bound] if phase == "calibration" else recorded)
    assert run_archived_producer(FOLLOW_UP_PRODUCER, calls) == expected
    passing = [bound for bound in manifest["bound_grid"]
               if all(follow_up["calibration"][name][str(bound)]["targets_pass"] for name in names)]
    assert follow_up["calibrated_bound"] == (passing[0] if passing else None)
    assert follow_up["policy_accepted"] == (bool(passing) and all(
        follow_up["validation"][name]["targets_pass"] for name in names))


@pytest.mark.parametrize("scenario_number", [0, 1, 2])
def test_follow_up_validation_window_and_forward_record_replay(follow_up, scenario_number):
    manifest = follow_up["manifest"]
    settings = follow_up["protocol_settings"]
    scenario = manifest["scenarios"][scenario_number]
    bound = follow_up["evaluated_bound"]
    recorded = next(row for row in follow_up["window_records"]["validation"]
                    if row["scenario"] == scenario["name"] and row["null_admitted"])
    losses = follow_up["null_forward_losses"]["validation"][scenario["name"]][str(bound)]
    offset = next(index for index, loss in enumerate(losses) if loss > 0)
    forward_seed = manifest["validation_forward_seed"] + 100000 * scenario_number + offset
    replayed, forward = run_archived_producer(FOLLOW_UP_PRODUCER, [
        ["simulate_window", [manifest, scenario, recorded["seed"], bound], settings],
        ["null_forward_losses", [manifest, scenario, forward_seed, [bound]], settings]])
    assert replayed == recorded
    assert forward == [losses[offset]]
