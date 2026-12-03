"""The numbers a review reads (D27): the bar a trial count sets and the batch report with its uncertainty."""
from datetime import datetime, timezone
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from swarms.trading.loop.reports import (batch_report, campaign_end_numbers, render_batch_report,
                                         returns_digest)
from swarms.trading.loop.significance import sharpe_bar
from swarms.trading.statistics import fit_alpha_many, sharpe_statistics_many
from swarms.trading.store import CampaignEnd, TrialOutcome, TrialRecord
from tests.loop_harness import DAYS, summary, synthetic_definition

SETTINGS = synthetic_definition().settings
FACTORS = pd.DataFrame(np.random.default_rng(11).normal(0, 0.02, (len(DAYS), 3)), index=DAYS,
                       columns=["B", "M_LS", "M_LO"])


def trial(number, returns=None, coins=(0.5, 0.3, 0.2), status="completed"):
    recorded = None if status != "completed" else summary(returns, coins=coins)
    return TrialRecord(f"trial-{number}", "campaign", None, {"variation": number}, None, status,
                       {"error": "refused"} if status == "failed" else recorded, "batch")


def drifted(seed, drift, exposure=0.0):
    noise = np.random.default_rng(seed).normal(drift, 0.01, len(DAYS))
    return noise + exposure * FACTORS["B"].to_numpy()


def persistent(seed, drift, persistence=0.6):
    """Alpha whose daily shocks persist, as multi-day holds make it: a high Sharpe from fewer independent days."""
    shocks = np.random.default_rng(seed).normal(0, 0.01, len(DAYS))
    values = np.empty(len(DAYS))
    values[0] = shocks[0]
    for day in range(1, len(DAYS)):
        values[day] = persistence * values[day - 1] + shocks[day]
    return drift + values


@pytest.mark.parametrize("trial_count,days", [(1, 1096), (37, 1096), (1059, 1096), (2000, 365), (1059, 2100)])
def test_the_bar_is_the_sharpe_an_independent_normal_alpha_needs_for_the_dsr_threshold(trial_count, days):
    bar = sharpe_bar(trial_count, days, dsr_threshold=0.8, annualization_days=365)
    daily = bar / math.sqrt(365)
    luck = 0 if trial_count == 1 else ((1 - 0.5772) * norm.isf(1 / trial_count)
                                       + 0.5772 * norm.isf(1 / (trial_count * math.e))) / math.sqrt(days)
    assert norm.cdf((daily - luck) * math.sqrt(days - 1) / math.sqrt(1 + daily ** 2 / 2)) == pytest.approx(0.8)
    assert sharpe_bar(trial_count + 100, days, dsr_threshold=0.8, annualization_days=365) > bar
    assert sharpe_bar(0, days, dsr_threshold=0.8, annualization_days=365) is None


def test_the_report_shows_the_best_runs_alpha_sharpe_with_g1s_standard_error_and_its_dsr_at_the_trial_count():
    trials = [trial(1, drifted(1, 0.0)), trial(2, drifted(2, 0.002, exposure=0.5)), trial(3, status="failed"),
              trial(4, drifted(4, -0.001))]
    report = batch_report(trials, FACTORS, 1059, settings=SETTINGS)
    returns = pd.DataFrame({record.id: record.summary["daily_returns"] for record in trials
                            if record.status == "completed"}, index=DAYS)
    alpha, _, _ = fit_alpha_many(returns, FACTORS, settings=SETTINGS)
    statistics = sharpe_statistics_many(alpha, 1059, settings=SETTINGS)
    assert (report.variations, report.completed, report.failed) == (4, 3, 1)
    assert report.best.sharpe == pytest.approx(statistics.annual_sharpe["trial-2"])
    assert report.best.standard_error == pytest.approx(statistics.standard_error["trial-2"] * math.sqrt(365))
    assert report.best.dsr == pytest.approx(statistics.dsr["trial-2"])
    assert report.best.net_return == pytest.approx(sum(trials[1].summary["daily_returns"]))
    assert (report.profitable, report.profitable_stressed) == (
        sum(sum(record.summary["daily_returns"]) > 0 for record in trials if record.summary.get("daily_returns")),
        sum(sum(record.summary["stressed_returns"]) > 0 for record in trials
            if record.summary.get("stressed_returns")))


def test_the_report_picks_its_best_run_by_dsr_as_candidate_selection_does_not_by_its_sharpe():
    from swarms.trading.gates import Candidate, GateResult, select_candidates

    trials = [trial(1, persistent(4, 0.0030)), trial(2, drifted(104, 0.0016))]
    report = batch_report(trials, FACTORS, 1100, settings=SETTINGS)
    returns = pd.DataFrame({record.id: record.summary["daily_returns"] for record in trials}, index=DAYS)
    alpha, _, _ = fit_alpha_many(returns, FACTORS, settings=SETTINGS)
    statistics = sharpe_statistics_many(alpha, 1100, settings=SETTINGS)
    assert statistics.annual_sharpe["trial-1"] > statistics.annual_sharpe["trial-2"]
    assert statistics.dsr["trial-1"] < SETTINGS.dsr_threshold < statistics.dsr["trial-2"]
    assert report.best.dsr == pytest.approx(statistics.dsr["trial-2"])
    passing = {f"G{number}": True for number in range(1, 10)}
    (selected,) = select_candidates([Candidate(trial_id, "h1", GateResult(passing, float(statistics.dsr[trial_id])),
                                               alpha[trial_id]) for trial_id in ("trial-1", "trial-2")], 0.1,
                                    settings=SETTINGS)
    assert selected.run_id == "trial-2"
    text = render_batch_report(report)
    assert (f"Best run by DSR: alpha Sharpe {report.best.sharpe:.2f} ± {report.best.standard_error:.2f} (annualized, "
            f"one standard error), DSR {report.best.dsr:.2f} against the 0.80 threshold: above the threshold at 1,100 "
            "trials so far") in text
    assert "indistinguishable" not in text and "annualized Sharpe near" not in text


def test_the_report_breaks_the_best_run_down_by_half_year_and_by_coin():
    trials = [trial(1, drifted(1, 0.002), coins=(0.7, 0.5, -0.2)), trial(2, drifted(2, 0.0))]
    report = batch_report(trials, FACTORS, 40, settings=SETTINGS)
    assert [(half.label, half.full) for half in report.half_years] == [
        ("2022H2", False), ("2023H1", True), ("2023H2", True), ("2024H1", True), ("2024H2", True), ("2025H1", True),
        ("2025H2", False)]
    best = pd.Series(trials[0].summary["daily_returns"], index=DAYS)
    first_half = best[(DAYS >= pd.Timestamp("2023-01-01", tz="UTC")) & (DAYS < pd.Timestamp("2023-07-01", tz="UTC"))]
    assert report.half_years[1].best_return == pytest.approx(first_half.sum())
    both = pd.DataFrame({record.id: record.summary["daily_returns"] for record in trials}, index=DAYS)
    second_half_2023 = both[(DAYS >= pd.Timestamp("2023-07-01", tz="UTC")) & (DAYS < pd.Timestamp("2024-01-01",
                                                                                                   tz="UTC"))]
    assert report.half_years[2].profitable == int((second_half_2023.sum() > 0).sum())
    total = sum(trials[0].summary["daily_returns"])
    assert report.coins.coins == 3
    assert report.coins.gains == (("A", pytest.approx(0.7 * total)), ("B", pytest.approx(0.5 * total)))
    assert report.coins.losses == (("C", pytest.approx(-0.2 * total)),)
    assert report.coins.without_best == pytest.approx(0.3 * total)


def test_the_rendered_report_states_the_uncertainty_and_never_lists_runs():
    trials = [trial(number, drifted(number, 0.0)) for number in range(1, 6)]
    report = batch_report(trials, FACTORS, 1059, settings=SETTINGS)
    text = render_batch_report(report)
    assert f"Best run by DSR: alpha Sharpe {report.best.sharpe:.2f} ± {report.best.standard_error:.2f}" in text
    assert "indistinguishable from luck after 1,059 trials" in text
    assert "Per half-year" in text and "Per coin" in text
    assert not any(record.id in text for record in trials) and text.count("\n") == 6


def test_a_batch_without_a_measurable_alpha_says_so():
    flat = [trial(1, np.zeros(len(DAYS))), trial(2, status="failed")]
    report = batch_report(flat, FACTORS, 12, settings=SETTINGS)
    assert report.best is None and report.coins is None
    assert "No completed variation has a measurable alpha." in render_batch_report(report)
    failed = batch_report([trial(1, status="failed")], FACTORS, 12, settings=SETTINGS)
    assert (failed.completed, failed.half_years, failed.best) == (0, (), None)


def test_the_campaign_end_numbers_read_the_verdict_at_the_frozen_trial_count():
    end = CampaignEnd("campaign", "batch_limit", 3, 120, {"pbo": 0.2, "candidates": ["trial-2"], "gates": {
        "trial-1": {"dsr": 0.1}, "trial-2": {"dsr": 0.93}, "trial-3": {"dsr": 0.0}}},
        datetime(2026, 10, 21, tzinfo=timezone.utc))
    outcomes = [TrialOutcome("trial-1", "batch", "completed"), TrialOutcome("trial-2", "batch", "completed"),
                TrialOutcome("trial-3", "batch", "failed")]
    assert campaign_end_numbers(4, end, 1, outcomes, days=1096, settings=SETTINGS) == {
        "campaign": 4, "reason": "batch_limit", "batches": 1, "trials_completed": 2, "trials_failed": 1,
        "trial_count": 120, "bar": sharpe_bar(120, 1096, dsr_threshold=0.8, annualization_days=365),
        "best_dsr": 0.93, "pbo": 0.2, "candidates": 1}
    empty = CampaignEnd("campaign", "workflow_failure", 0, 0, None, datetime(2026, 10, 21, tzinfo=timezone.utc))
    assert campaign_end_numbers(5, empty, 0, [], days=1096, settings=SETTINGS) == {
        "campaign": 5, "reason": "workflow_failure", "batches": 0, "trials_completed": 0, "trials_failed": 0,
        "trial_count": 0, "bar": None, "best_dsr": None, "pbo": None, "candidates": 0}


def test_the_report_counts_the_variations_that_never_traded_beside_the_median_trades_of_the_completed_ones():
    idle = TrialRecord("trial-3", "campaign", None, {"variation": 3}, None, "completed",
                       summary(np.zeros(len(DAYS))) | {"trades": 0}, "batch")
    report = batch_report([trial(1, drifted(1, 0.001)), trial(2, drifted(2, 0.001)), idle, trial(4, status="failed")],
                          FACTORS, 12, settings=SETTINGS)
    assert (report.never_traded, report.median_trades) == (1, len(DAYS[::7]))
    assert f"Trades per completed variation: median {len(DAYS[::7])}; 1 never traded." in render_batch_report(report)


def test_the_report_counts_the_liquidations_a_bar_could_not_order_and_the_variations_they_hit():
    def liquidated(number, *flags):
        return TrialRecord(f"trial-{number}", "campaign", None, {"variation": number}, None, "completed",
                           summary(drifted(number, 0.001)) | {"flags": list(flags)}, "batch")

    report = batch_report([liquidated(1, "worst_case_liquidation:gap:AAA:2024-01-01T02:00:00+00:00",
                                      "worst_case_liquidation:funding_order:BBB:2024-02-01T00:00:00+00:00",
                                      "delisting_fallback:CCC"),
                           liquidated(2, "worst_case_liquidation:depleted_collateral:AAA:2024-03-01T00:00:00+00:00"),
                           liquidated(3)], FACTORS, 12, settings=SETTINGS)
    assert (report.worst_case_liquidations, report.worst_case_variations) == (3, 2)
    assert ("3 liquidations in 2 variations happened in bars that couldn't show the order of events, so each took the "
            "worse outcome: liquidated, losing its whole stake.") in render_batch_report(report)
    assert "worse outcome" not in render_batch_report(batch_report([liquidated(3)], FACTORS, 12, settings=SETTINGS))


def test_the_report_groups_its_failed_variations_by_their_error_most_frequent_first():
    def failed(number, error):
        return TrialRecord(f"trial-{number}", "campaign", None, {"variation": number}, None, "failed", {"error": error},
                           "batch")

    overlap, missing = "Long and short entry conditions overlap", "Missing or invalid trail_atr at the decision time"
    report = batch_report([failed(1, overlap), failed(2, missing), failed(3, missing), trial(4, drifted(4, 0.001))],
                          FACTORS, 12, settings=SETTINGS)
    assert report.failures == ((missing, 2), (overlap, 1))
    assert f"Failures: 2 × {missing}; 1 × {overlap}." in render_batch_report(report)


def test_the_report_shows_how_the_plateau_gate_counts_the_batch_for_its_best_run():
    best = drifted(1, 0.004)
    batch = [trial(1, best), trial(2, best.copy()), trial(3, drifted(3, 0.002)), trial(4, -np.abs(drifted(4, 0.001))),
             trial(5, status="failed")]
    report = batch_report(batch, FACTORS, 12, settings=SETTINGS)
    assert (report.profitable, report.plateau) == (3, 2)
    assert ("The plateau gate counts 2 of 5 variations profitable for it, leaving out copies of its daily returns."
            in render_batch_report(report))


def test_the_report_names_the_earlier_batch_whose_returns_a_variation_repeats_exactly_once_it_traded():
    repeated, idle = drifted(1, 0.002), np.zeros(len(DAYS))
    earlier = {returns_digest(summary(repeated)): 6, returns_digest(summary(idle) | {"trades": 0}): 4}
    batch = [trial(1, repeated.copy()), trial(2, repeated.copy()), trial(3, drifted(3, 0.002)),
             TrialRecord("trial-4", "campaign", None, {"variation": 4}, None, "completed",
                         summary(idle) | {"trades": 0}, "batch")]
    report = batch_report(batch, FACTORS, 12, settings=SETTINGS, earlier=earlier)
    assert report.repeats == ((6, 2),)
    assert "2 variations returned exactly what batch 6 did." in render_batch_report(report)
