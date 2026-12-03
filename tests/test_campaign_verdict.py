from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

import numpy as np
import pandas as pd
import pytest

from swarms.trading.campaign_verdict import CampaignTrial, evaluate_campaign
from swarms.trading.gates import GateInput, GateResult, evaluate_gates

DAYS = pd.date_range("2020-01-01", "2023-01-01", inclusive="left", tz="UTC")
REFERENCES = pd.DataFrame(index=DAYS)


def measured(run_id, hypothesis_id, drift, seed, days=DAYS, batch_id=None):
    returns = pd.Series(np.random.default_rng(seed).normal(drift, 0.01, len(days)), index=days)
    return recorded(run_id, hypothesis_id, returns, batch_id)


def recorded(run_id, hypothesis_id, returns, batch_id=None):
    days = returns.index
    gate_input = GateInput(daily_returns=returns, stressed_returns=returns - 0.0001, entry_days=tuple(days[::7]),
                           trade_pnl=tuple(returns.resample("7D").sum()),
                           coin_pnl={"A": returns.sum() * 0.4, "B": returns.sum() * 0.3, "C": returns.sum() * 0.3})
    return CampaignTrial(run_id, batch_id or hypothesis_id, hypothesis_id, gate_input)


def failed(run_id, hypothesis_id, batch_id=None):
    return CampaignTrial(run_id, batch_id or hypothesis_id, hypothesis_id, None)


def campaign(edge_failures=2):
    edge = [measured(f"edge{index}", "edge", 0.003, index) for index in range(4 - edge_failures)]
    edge += [failed(f"edge{index}", "edge") for index in range(4 - edge_failures, 4)]
    return edge + [measured(f"noise{index}", "noise", 0, 10 + index) for index in range(4)]


def test_failed_trials_stay_out_of_pbo_and_count_as_unprofitable_variations():
    trials = campaign()
    verdict = evaluate_campaign(trials, REFERENCES, 200, settings=SETTINGS)
    assert verdict.pbo_excluded == ("edge2", "edge3")
    assert verdict.gates["edge2"].checks == {"G1": False}
    assert verdict.gates["edge0"] == evaluate_gates(trials[0].gate_input, REFERENCES, 200, [
        trials[0].gate_input.daily_returns, trials[1].gate_input.daily_returns, None, None], settings=SETTINGS)
    assert verdict.gates["edge0"].passed and verdict.gates["edge1"].passed
    assert verdict.pbo == 0
    best = max(("edge0", "edge1"), key=lambda run_id: (verdict.gates[run_id].dsr, run_id == "edge0"))
    assert [candidate.run_id for candidate in verdict.candidates] == [best]
    plateau_lost = evaluate_campaign(campaign(edge_failures=3), REFERENCES, 200, settings=SETTINGS)
    assert not plateau_lost.gates["edge0"].checks["G8"]
    assert plateau_lost.candidates == () and plateau_lost.pbo is None


def test_the_plateau_is_judged_within_each_batch_while_candidates_stay_one_per_hypothesis():
    profitable = [measured(f"edge{index}", "edge", 0.003, index, batch_id="edge-a") for index in range(2)]
    unprofitable = [failed(f"edge{index}", "edge", batch_id="edge-b") for index in range(2, 7)]
    repeated = [measured(f"again{index}", "edge", 0.003, 20 + index, batch_id="edge-c") for index in range(2)]
    noise = [measured(f"noise{index}", "noise", 0, 10 + index) for index in range(4)]
    trials = profitable + unprofitable + repeated + noise
    verdict = evaluate_campaign(trials, REFERENCES, 200, settings=SETTINGS)
    batch = [trial.gate_input.daily_returns for trial in profitable]
    assert verdict.gates["edge0"] == evaluate_gates(profitable[0].gate_input, REFERENCES, 200, batch, settings=SETTINGS)
    assert all(verdict.gates[run_id].passed for run_id in ("edge0", "edge1", "again0", "again1"))
    assert [candidate.hypothesis_id for candidate in verdict.candidates] == ["edge"]
    lone = evaluate_campaign([measured("edge0", "edge", 0.003, 0, batch_id="edge-a"),
                              *(failed(f"edge{index}", "edge", batch_id="edge-a") for index in (1, 2)),
                              *repeated, *noise], REFERENCES, 200, settings=SETTINGS)
    assert not lone.gates["edge0"].checks["G8"]
    assert lone.gates["again0"].checks["G8"]


def test_a_batch_tests_exactly_one_hypothesis():
    trials = campaign() + [measured("mixed", "noise", 0, 30, batch_id="edge")]
    with pytest.raises(ValueError, match="one hypothesis"):
        evaluate_campaign(trials, REFERENCES, 200, settings=SETTINGS)


def test_a_trial_that_never_trades_is_recorded_and_ranked_instead_of_vetoing_the_campaign():
    idle = CampaignTrial("idle", "noise", "noise", GateInput(pd.Series(0., index=DAYS), pd.Series(0., index=DAYS), (), (), {}))
    verdict = evaluate_campaign(campaign() + [idle], REFERENCES, 200, settings=SETTINGS)
    assert verdict.pbo_degenerate == ("idle",)
    assert verdict.pbo == 0
    assert verdict.gates["idle"].checks == {"G1": False}
    assert len(verdict.candidates) == 1


def test_an_uncomputable_pbo_is_none_and_yields_no_candidates_instead_of_reading_as_overfit():
    trials = [measured("edge0", "edge", 0.003, 0), failed("edge1", "edge")]
    verdict = evaluate_campaign(trials, REFERENCES, 200, settings=SETTINGS)
    assert verdict.gates["edge0"].passed
    assert verdict.pbo is None
    assert verdict.candidates == ()


def test_exposures_are_frozen_on_the_search_period_for_each_measured_trial():
    factor = pd.Series(np.random.default_rng(3).normal(0, 0.01, len(DAYS)), index=DAYS)
    trials = campaign()
    exposed = [trial if trial.gate_input is None else CampaignTrial(trial.run_id, trial.batch_id, trial.hypothesis_id, GateInput(
        trial.gate_input.daily_returns + 2 * factor, trial.gate_input.stressed_returns + 2 * factor,
        trial.gate_input.entry_days, trial.gate_input.trade_pnl, trial.gate_input.coin_pnl)) for trial in trials]
    verdict = evaluate_campaign(exposed, factor.to_frame("B"), 200, settings=SETTINGS)
    assert list(verdict.exposures.columns) == ["edge0", "edge1", "noise0", "noise1", "noise2", "noise3"]
    assert verdict.exposures.loc["B"].tolist() == pytest.approx([2] * 6, abs=0.15)


@pytest.mark.parametrize("change", ["count_before_campaign_end", "duplicate_trial", "duplicate_failed_trial", "no_trials",
                                    "shorter_span", "shifted_span"])
def test_the_verdict_needs_the_campaign_end_count_unique_trials_and_one_common_span(change):
    trials = campaign()
    trial_count = 200
    if change == "count_before_campaign_end":
        trial_count = len(trials) - 1
    elif change == "duplicate_trial":
        trials.append(trials[0])
    elif change == "duplicate_failed_trial":
        trials.append(trials[2])
    elif change == "no_trials":
        trials = []
    elif change == "shorter_span":
        trials.append(measured("late", "late", 0.003, 99, days=DAYS[1:]))
    else:
        trials.append(measured("late", "late", 0.003, 99, days=DAYS + pd.Timedelta(days=1)))
    with pytest.raises(ValueError):
        evaluate_campaign(trials, REFERENCES, trial_count, settings=SETTINGS)


def test_a_trial_failing_g1_records_its_deflated_sharpe_at_the_campaign_end_count():
    from swarms.trading.statistics import fit_alpha, sharpe_statistics

    trials = campaign()
    verdict = evaluate_campaign(trials, REFERENCES, 5000, settings=SETTINGS)
    noise = trials[4]
    expected = sharpe_statistics(fit_alpha(noise.gate_input.daily_returns, REFERENCES, settings=SETTINGS).alpha, 5000,
                                 settings=SETTINGS).dsr
    assert verdict.gates["noise0"] == GateResult({"G1": False}, pytest.approx(expected))
    assert 0 < expected < SETTINGS.dsr_threshold


def test_a_variation_that_trades_identically_to_the_run_does_not_count_toward_its_plateau():
    edge = measured("edge0", "edge", 0.003, 0)
    twin = CampaignTrial("twin", "edge", "edge", edge.gate_input)
    noise = [measured(f"noise{index}", "noise", 0, 10 + index) for index in range(4)]
    verdict = evaluate_campaign([edge, twin, failed("edge2", "edge"), failed("edge3", "edge"), *noise], REFERENCES, 200,
                                settings=SETTINGS)
    assert not verdict.gates["edge0"].checks["G8"] and not verdict.gates["twin"].checks["G8"]
    assert verdict.gates["edge0"].checks == {**{f"G{number}": True for number in range(1, 10)}, "G8": False}
    distinct = evaluate_campaign([edge, measured("edge1", "edge", 0.003, 1), failed("edge2", "edge"),
                                  failed("edge3", "edge"), *noise], REFERENCES, 200, settings=SETTINGS)
    assert distinct.gates["edge0"].passed


def test_candidates_carry_the_verdicts_alpha_and_a_near_copy_under_another_hypothesis_is_skipped():
    from swarms.trading.gates import near_copy
    from swarms.trading.statistics import fit_alpha

    factor = pd.Series(np.random.default_rng(3).normal(0, 0.01, len(DAYS)), index=DAYS)
    edge = measured("edge0", "edge", 0.003, 0)
    returns = edge.gate_input.daily_returns
    copies = [recorded(f"copy{index}", "copy", returns + np.random.default_rng(40 + index).normal(0, 0.001, len(DAYS)))
              for index in range(2)]
    noise = [measured(f"noise{index}", "noise", 0, 10 + index) for index in range(4)]
    trials = [CampaignTrial(trial.run_id, trial.batch_id, trial.hypothesis_id, None if trial.gate_input is None else
                            GateInput(trial.gate_input.daily_returns + 2 * factor, trial.gate_input.stressed_returns
                                      + 2 * factor, trial.gate_input.entry_days, trial.gate_input.trade_pnl,
                                      trial.gate_input.coin_pnl))
              for trial in [edge, failed("edge1", "edge"), *copies, *noise]]
    verdict = evaluate_campaign(trials, factor.to_frame("B"), 200, settings=SETTINGS)
    assert all(verdict.gates[run_id].passed for run_id in ("edge0", "copy0", "copy1"))
    assert verdict.pbo is not None and verdict.pbo < SETTINGS.pbo_threshold
    (candidate,) = verdict.candidates
    chosen = next(trial for trial in trials if trial.run_id == candidate.run_id)
    expected = fit_alpha(chosen.gate_input.daily_returns, factor.to_frame("B"), settings=SETTINGS).alpha
    assert candidate.alpha.index.equals(DAYS) and candidate.alpha.to_numpy() == pytest.approx(expected.to_numpy())
    skipped = [trial for trial in trials if trial.run_id in {"edge0", "copy0", "copy1"} - {candidate.run_id}]
    assert all(near_copy(candidate.alpha, trial.gate_input.daily_returns - 2 * factor, settings=SETTINGS)
               for trial in skipped)
