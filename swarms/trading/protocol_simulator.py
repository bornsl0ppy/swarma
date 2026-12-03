from swarms.trading.protocol_settings import ProtocolSettings

from dataclasses import dataclass
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import binom, norm

from swarms.trading.neighbourhood import SIZES
from swarms.trading.statistics import fit_alpha, frozen_alpha, sharpe_lower_bound

PHASES = ("calibration", "validation", "discovery")
PRODUCER_CODE = ("protocol_simulator.py", "campaign_verdict.py", "statistics.py", "gates.py", "protocol_settings.py",
                 "neighbourhood.py")
TARGETS = ("any_null_full_size", "mean_null_loss", "null_loss_quantile")


@dataclass(frozen=True)
class ForwardRecord:
    sizes: tuple[float, ...]
    pnl: float
    full_size: bool
    drop_day: int | None = None
    drop_reason: str | None = None


@dataclass(frozen=True)
class SyntheticMarket:
    factors: pd.DataFrame
    coin_returns: pd.DataFrame
    eligible_counts: tuple[int, ...]
    clipped_coin_days: int


class InadmissibleReport(ValueError):
    """A simulation report that cannot switch a window's allocation on (D21)."""


def _innovations(rng, days, columns, manifest, scenario):
    burn = manifest["garch_burn_in_days"]
    degrees = scenario["tail_degrees"]
    values = rng.standard_t(degrees, size=(days + burn, columns)) * np.sqrt((degrees - 2) / degrees)
    variance = np.ones(columns)
    persistence = scenario["serial_correlation"]
    alpha = manifest["garch"]["alpha"]
    beta = manifest["garch"]["beta"]
    for start in range(0, len(values), 128):
        chunk = values[start:start + 128]
        products = np.cumprod(beta + alpha * chunk**2, axis=0)
        variances = products * (variance + (1 - alpha - beta) * np.cumsum(1 / products, axis=0))
        values[start:start + 128] = chunk * np.sqrt(np.vstack((variance, variances[:-1])))
        variance = variances[-1]
    values = lfilter([np.sqrt(1 - persistence**2)], [1, -persistence], values, axis=0)
    return values[burn:]


def _strategy_alpha(common, hypothesis, variation, manifest, settings):
    common_weight = manifest["strategy_common_correlation"]
    hypothesis_weight = manifest["within_hypothesis_correlation"] - common_weight
    variation_weight = 1 - manifest["within_hypothesis_correlation"]
    return (np.sqrt(common_weight) * common + np.sqrt(hypothesis_weight) * hypothesis
            + np.sqrt(variation_weight) * variation) / np.sqrt(settings.annualization_days)


def generate_market(manifest: dict, scenario: dict, seed: int, *, settings: ProtocolSettings) -> SyntheticMarket:
    """The window's synthetic coins and reference portfolios. The universe grows over the model's growth days and then
    holds, so a longer forward horizon leaves the search period's universe as it was."""
    _validate_simulation_settings(manifest, settings)
    rng = np.random.default_rng(seed)
    days = sum(manifest[field] for field in ("search_days", "holdout_days", "forward_days"))
    coins = manifest["eligible_coins_end"]
    warmup = settings.reference_momentum_days + settings.reference_lag_days
    shocks = _innovations(rng, days + warmup, coins + 1, manifest, scenario)
    correlation = manifest["coin_pair_correlation"]
    changes = manifest["daily_coin_volatility"] * (
        np.sqrt(correlation) * shocks[:, :1] + np.sqrt(1 - correlation) * shocks[:, 1:])
    floor = manifest["coin_return_lower_bound"]
    clipped = int(np.sum(changes < floor))
    changes = np.maximum(changes, floor)
    prices = np.cumsum(np.log1p(changes), axis=0)
    growth = np.linspace(manifest["eligible_coins_start"], coins, manifest["eligible_coins_growth_days"]).astype(int)
    eligible = np.r_[growth, np.full(max(0, days - len(growth)), coins)][:days]
    factor_returns = np.zeros((days, 3))
    previous_weights = np.zeros((3, coins))
    fee = settings.base_fee_per_side
    for day, count in enumerate(eligible):
        weights = np.zeros((3, coins))
        if count >= settings.reference_min_coins:
            rank_end = day + warmup - 1 - settings.reference_lag_days
            rank_start = rank_end - settings.reference_momentum_days
            momentum = prices[rank_end, :count] - (prices[rank_start, :count] if rank_start >= 0 else 0)
            order = np.argsort(momentum, kind="stable")
            third = int(count * settings.reference_tail_fraction)
            weights[0, :count] = settings.concurrent_notional_budget / count
            weights[1, order[-third:]] = settings.concurrent_notional_budget * settings.reference_long_short_leg / third
            weights[1, order[:third]] = -settings.concurrent_notional_budget * settings.reference_long_short_leg / third
            weights[2, order[-third:]] = settings.concurrent_notional_budget / third
        drifted = previous_weights * (1 + changes[day + warmup - 1])
        traded = np.abs(weights - drifted).sum(axis=1)
        funding = weights.sum(axis=1) * settings.simulation_daily_funding_rate
        factor_returns[day] = weights @ changes[day + warmup] - traded * fee - funding
        previous_weights = weights
    index = pd.date_range(manifest["start_date"], periods=days, tz="UTC")
    return SyntheticMarket(pd.DataFrame(factor_returns, index=index, columns=["B", "M_LS", "M_LO"]),
                           pd.DataFrame(changes[warmup:], index=index), tuple(int(count) for count in eligible), clipped)


def follow_forward(returns: pd.Series, factors: pd.DataFrame, exposures: pd.Series, *, settings: ProtocolSettings,
                   retire: bool = True) -> ForwardRecord:
    """A forward record sized monthly from day 90 at the settings' bound on the weaker of the whole record and its
    trailing record, with D19's drops. With `retire`, a record whose whole-record bound is at or below zero on the
    retirement day is never sized again (D20); without it, the record the retirement's cost to discovery is measured
    against."""
    if not settings.allocation_enabled:
        raise ValueError("Forward sizing needs allocation enabled at a bound")
    confidence = settings.forward_confidence
    sizes = np.zeros(len(returns))
    alpha = frozen_alpha(returns, factors, exposures)
    size = 0.0
    raw_values = returns.to_numpy()
    raw_cumulative = np.cumsum(raw_values)
    alpha_cumulative = np.cumsum(alpha.to_numpy())
    peak = 0.0
    worst_drawdown = 0.0
    running_mean = 0.0
    running_squared_deviations = 0.0

    def record(drop_day=None, drop_reason=None):
        return ForwardRecord(tuple(sizes), float(sizes @ raw_values), bool(np.any(sizes == 1)), drop_day, drop_reason)

    for day in range(1, len(returns) + 1):
        sizes[day - 1] = size
        cumulative = raw_cumulative[day - 1]
        peak = max(peak, cumulative)
        worst_drawdown = max(worst_drawdown, peak - cumulative)
        difference = raw_values[day - 1] - running_mean
        running_mean += difference / day
        running_squared_deviations += difference * (raw_values[day - 1] - running_mean)
        if day >= 2:
            variance = max(0, running_squared_deviations / (day - 1))
            limit = settings.drawdown_volatility_multiple * np.sqrt(settings.annualization_days * variance)
            if worst_drawdown > limit and not np.isclose(worst_drawdown, limit, rtol=1e-12, atol=0):
                return record(day, "drawdown")
        if day == settings.forward_initial_days and cumulative < 0:
            return record(day, "raw_loss_day_90")
        if day >= settings.forward_drop_days and alpha_cumulative[day - 1] < 0:
            return record(day, "negative_alpha_after_year")
        if (retire and day == settings.forward_retirement_days
                and sharpe_lower_bound(alpha.iloc[:day], confidence, settings=settings) <= 0):
            return record(day, "retired")
        if day >= settings.forward_initial_days and (day - settings.forward_initial_days) % settings.forward_review_days == 0:
            bound = min(sharpe_lower_bound(alpha.iloc[:day], confidence, settings=settings),
                        sharpe_lower_bound(alpha.iloc[max(0, day - settings.forward_trailing_days):day], confidence, settings=settings))
            size = float(np.clip(bound / settings.full_size_sharpe_bound, 0, 1))
        if cumulative < 0:
            size = 0.0
    return record()


def trailing_policy(settings: ProtocolSettings, days: int) -> ProtocolSettings:
    """The settings with the trailing record a calibration policy declares, every other setting unchanged."""
    return ProtocolSettings.model_validate(settings.model_dump() | {"forward_trailing_days": days})


def _gate_input(returns, eligible, manifest, *, settings):
    from swarms.trading.gates import GateInput

    grouped = np.bincount(eligible, weights=returns.to_numpy() / eligible,
                          minlength=manifest["eligible_coins_end"] + 1)
    coin_totals = np.cumsum(grouped[::-1])[::-1][1:]
    extra_cost = manifest["daily_round_trip_turnover"] * (
        settings.stress_fee_per_side - settings.base_fee_per_side)
    return GateInput(returns, returns - extra_cost, returns.index, (),
                     {f"coin{coin:03}": float(total) for coin, total in enumerate(coin_totals)})


def campaign_shapes(shape: dict, campaigns: int, seed: int) -> list[tuple[int, int]]:
    """Each campaign's batch count and variations per batch. A count declared as {"between": [low, high]} or
    {"one_of": [...]} is drawn per campaign from the window's seed, apart from its market and strategy shocks."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))

    def count(declared):
        if isinstance(declared, int):
            return declared
        if "between" in declared:
            return int(rng.integers(*declared["between"], endpoint=True))
        return int(rng.choice(declared["one_of"]))

    return [(count(shape["batches_per_campaign"]), count(shape["variations_per_batch"])) for _ in range(campaigns)]


def simulate_window(manifest: dict, shape: str, scenario: dict, seed: int, planted: bool = False, *,
                    settings: ProtocolSettings) -> dict:
    """One window of the named shape's campaigns, sized with the settings' own trailing record."""
    return _simulate_window(manifest, shape, scenario, seed, [settings.forward_trailing_days], planted,
                            settings=settings)[0]


def _simulate_window(manifest, shape, scenario, seed, policies, planted, *, settings):
    from swarms.trading.campaign_verdict import CampaignTrial, evaluate_campaign
    from swarms.trading.gates import admit, evaluate_holdout

    market = generate_market(manifest, scenario, seed, settings=settings)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    days = len(market.factors)
    search_end = manifest["search_days"]
    holdout_end = search_end + manifest["holdout_days"]
    common = _innovations(rng, days, 1, manifest, scenario)
    exposure = market.factors.to_numpy() @ np.asarray(manifest["reference_exposure"])
    eligible = np.asarray(market.eligible_counts)
    outcome = {"seed": seed, "shape": shape, "scenario": scenario["name"],
               "trials": manifest["prior_trials"], "campaigns": 0, "candidates": [],
               "holdout_passed": 0, "admitted": 0, "null_admitted": 0, "overflow": 0, "near_copy": 0,
               "null_full_size": False, "null_loss": 0.0, "null_retired": 0, "planted_selected": False,
               "planted_full_size": False, "planted_retired": 0, "planted_full_size_without_retirement": False,
               "pbo_skipped_no_eligible_runs": 0, "clipped_coin_days": market.clipped_coin_days}
    forward_paths = []
    holders, positions = {}, []
    unplaced_planted_hypotheses = manifest.get("planted_hypotheses", 1) if planted else 0
    campaigns = campaign_shapes(manifest["shapes"][shape], manifest["campaigns_per_window"], seed)
    for campaign, (hypothesis_count, variations) in enumerate(campaigns):
        runs = hypothesis_count * variations
        hypothesis_noise = _innovations(rng, days, hypothesis_count, manifest, scenario)
        variation_noise = _innovations(rng, days, runs, manifest, scenario)
        alpha = _strategy_alpha(common, np.repeat(hypothesis_noise, variations, axis=1), variation_noise,
                                manifest, settings)
        planted_hypotheses = min(hypothesis_count, unplaced_planted_hypotheses)
        unplaced_planted_hypotheses -= planted_hypotheses
        planted_sharpes = (manifest["planted_annual_alpha_sharpe"]
                           - np.arange(planted_hypotheses) * manifest.get("planted_hypothesis_sharpe_step", 0))
        alpha[:, :planted_hypotheses * variations] += np.repeat(planted_sharpes, variations) / settings.annualization_days
        if "planted_forward_sharpe" in manifest:
            alpha[holdout_end:, :planted_hypotheses * variations] += (
                manifest["planted_forward_sharpe"] - np.repeat(planted_sharpes, variations)) / settings.annualization_days
        raw = pd.DataFrame(alpha + exposure[:, None], index=market.factors.index,
                           columns=[f"c{campaign}:r{run}" for run in range(runs)])
        search = raw.iloc[:search_end]
        factors = market.factors.iloc[:search_end]
        outcome["trials"] += runs
        outcome["campaigns"] += 1
        trials = [CampaignTrial(run_id, f"c{campaign}:h{run // variations}", f"c{campaign}:h{run // variations}",
                                _gate_input(search[run_id], eligible[:search_end], manifest, settings=settings))
                  for run, run_id in enumerate(raw.columns)]
        verdict = evaluate_campaign(trials, factors, outcome["trials"], settings=settings)
        if not any(result.passed for result in verdict.gates.values()):
            outcome["pbo_skipped_no_eligible_runs"] += 1
            continue
        for candidate in verdict.candidates:
            run_id = candidate.run_id
            genuine = int(candidate.hypothesis_id.split(":h")[1]) < planted_hypotheses
            outcome["planted_selected"] |= genuine
            candidate_record = {"campaign": campaign, "run_id": run_id,
                                "hypothesis_id": candidate.hypothesis_id,
                                "checks": candidate.gate_result.checks, "pbo": verdict.pbo,
                                "genuine": genuine}
            outcome["candidates"].append(candidate_record)
            holdout = raw[run_id].iloc[search_end:holdout_end]
            killed = evaluate_holdout(_gate_input(holdout, eligible[search_end:holdout_end], manifest, settings=settings), settings=settings)
            candidate_record["holdout_checks"] = killed.checks
            if manifest.get("holdout_kill_switch", True) and not killed.passed:
                continue
            outcome["holdout_passed"] += 1
            admission = admit(candidate.alpha, holders, positions, settings=settings)
            candidate_record["route"] = admission.route
            if admission.route == "near_copy":
                outcome["near_copy"] += 1
                candidate_record["holder"] = admission.holder
                continue
            if admission.route == "overflow":
                outcome["overflow"] += 1
                continue
            candidate_record["position"] = admission.position
            holders[run_id] = candidate.alpha
            positions.append(admission.position)
            outcome["admitted"] += 1
            outcome["null_admitted"] += int(not genuine)
            risk_unit = float(search[run_id].std(ddof=1) * np.sqrt(settings.annualization_days))
            forward_paths.append((len(outcome["candidates"]) - 1, raw[run_id].iloc[holdout_end:],
                                  verdict.exposures[run_id], risk_unit, genuine))
        if outcome["admitted"] == settings.forward_slots:
            break
    forward_factors = market.factors.iloc[holdout_end:]
    outcomes = []
    for policy in policies:
        policy_settings = trailing_policy(settings, policy)
        sized = deepcopy(outcome)
        sized["policy"] = policy
        for record_index, returns, exposures, risk_unit, genuine in forward_paths:
            forward = follow_forward(returns, forward_factors, exposures, settings=policy_settings)
            retired = forward.drop_reason == "retired"
            candidate_record = sized["candidates"][record_index]
            candidate_record.update(full_size=forward.full_size, pnl=forward.pnl / risk_unit,
                                    drop_day=forward.drop_day, drop_reason=forward.drop_reason)
            if genuine:
                unretired = (follow_forward(returns, forward_factors, exposures, settings=policy_settings, retire=False)
                             if retired else forward)
                candidate_record["full_size_without_retirement"] = unretired.full_size
                sized["planted_full_size"] |= forward.full_size
                sized["planted_full_size_without_retirement"] |= unretired.full_size
                sized["planted_retired"] += int(retired)
            else:
                sized["null_full_size"] |= forward.full_size
                sized["null_loss"] += max(0, -forward.pnl / risk_unit)
                sized["null_retired"] += int(retired)
        outcomes.append(sized)
    return outcomes


def null_forward_losses(manifest: dict, scenario: dict, seed: int, policies, *,
                        settings: ProtocolSettings) -> list[float]:
    """One null run frozen on its search period and sized after the holdout: its positive terminal loss in risk units
    under each trailing policy."""
    market = generate_market(manifest, scenario, seed, settings=settings)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    common, hypothesis, variation = _innovations(rng, len(market.factors), 3, manifest, scenario).T
    exposure = market.factors.to_numpy() @ np.asarray(manifest["reference_exposure"])
    returns = pd.Series(_strategy_alpha(common, hypothesis, variation, manifest, settings) + exposure,
                        index=market.factors.index)
    search_end = manifest["search_days"]
    holdout_end = search_end + manifest["holdout_days"]
    search = returns.iloc[:search_end]
    exposures = fit_alpha(search, market.factors.iloc[:search_end], settings=settings).exposures
    risk_unit = float(search.std(ddof=1) * np.sqrt(settings.annualization_days))
    return [max(0.0, -follow_forward(returns.iloc[holdout_end:], market.factors.iloc[holdout_end:], exposures,
                                      settings=trailing_policy(settings, policy)).pnl / risk_unit)
            for policy in policies]


def _proportion(values, *, settings):
    count = len(values)
    estimate = float(np.mean(values))
    z = settings.simulation_uncertainty_z
    upper = (estimate + z**2 / (2 * count)
             + z * np.sqrt(estimate * (1 - estimate) / count + z**2 / (4 * count**2))) / (1 + z**2 / count)
    return {"estimate": estimate, "upper": float(upper),
            "standard_error": float(np.sqrt(estimate * (1 - estimate) / count))}


def summarize_windows(windows: list[dict], forward_losses: list[float], manifest: dict,
                      *, settings: ProtocolSettings) -> dict:
    """The D20a measures of one cell's windows and forward records. Mean null loss is judged by the larger of its split
    upper and its direct upper, the direct mean plus the model's direct_upper_z standard errors, so an understated split
    estimate is never trusted; the split check that compares the two estimates is reported and fails no target. Every
    other upper uses the settings' z. A null, non-finite or negative loss, or a non-finite upper, is refused before any
    target is judged."""
    if len(windows) < 2 or len(forward_losses) < 2:
        raise ValueError("At least two independent windows and forward records are required")
    z = settings.simulation_uncertainty_z
    count = len(windows)
    losses = np.asarray([row.get("null_loss") for row in windows], dtype=float)
    admitted = np.asarray([row["null_admitted"] for row in windows], dtype=float)
    records = np.asarray(forward_losses, dtype=float)
    if not all(np.isfinite(values).all() and (values >= 0).all() for values in (losses, records)):
        raise ValueError("Every window and forward record loss must be present, finite and non-negative")
    record_loss = float(records.mean())
    record_se = float(records.std(ddof=1) / np.sqrt(len(records)))
    record_upper = record_loss + z * record_se
    admitted_mean = float(admitted.mean())
    slots = settings.forward_slots
    admitted_upper = slots * _proportion(admitted / slots, settings=settings)["upper"]
    split_upper = admitted_upper * record_upper
    direct_estimate = float(losses.mean())
    direct_se = float(losses.std(ddof=1) / np.sqrt(count))
    direct_upper = direct_estimate + manifest["direct_upper_z"] * direct_se
    excess = losses - admitted * record_loss
    excess_mean = float(excess.mean())
    excess_se = float(np.sqrt(excess.var(ddof=1) / count + (admitted_mean * record_se) ** 2))
    any_admitted = _proportion(admitted > 0, settings=settings)
    probability = settings.simulation_loss_quantile
    upper_index = int(binom.ppf(norm.cdf(z), count, probability))
    order_upper = float(np.sort(losses)[upper_index]) if upper_index < count else None
    rare_admission = bool(any_admitted["upper"] < 1 - probability)
    report = {
        "windows": count,
        "any_null_full_size": _proportion([row["null_full_size"] for row in windows], settings=settings),
        "null_admitted": {"estimate": admitted_mean, "upper": admitted_upper, "count": int(admitted.sum())},
        "any_null_admitted": any_admitted,
        "admitted_null_loss": {"estimate": record_loss, "standard_error": record_se, "upper": record_upper,
                               "records": len(records), "positive_records": int(np.count_nonzero(records > 0))},
        "mean_null_loss": {"estimate": admitted_mean * record_loss, "upper": max(split_upper, direct_upper),
                           "split_upper": split_upper, "direct_estimate": direct_estimate,
                           "direct_standard_error": direct_se, "direct_upper": direct_upper,
                           "direct_minus_split": excess_mean, "direct_minus_split_standard_error": excess_se,
                           "split_check_pass": bool(excess_mean <= z * excess_se)},
        "null_loss_quantile": {"probability": probability,
                               "estimate": float(np.quantile(losses, probability, method="higher")),
                               "upper": 0.0 if rare_admission else order_upper,
                               "order_statistic_index": upper_index, "order_statistic_upper": order_upper,
                               "zero_by_rare_admission": rare_admission},
        "positive_null_loss": _proportion(losses > 0, settings=settings),
        "positive_null_loss_count": int(np.count_nonzero(losses > 0)),
        "null_full_size_count": sum(row["null_full_size"] for row in windows),
        "planted_selected": _proportion([row["planted_selected"] for row in windows], settings=settings),
        "planted_full_size": _proportion([row["planted_full_size"] for row in windows], settings=settings),
        "planted_full_size_without_retirement": _proportion(
            [row["planted_full_size_without_retirement"] for row in windows], settings=settings),
        "retired": {"null": sum(row["null_retired"] for row in windows),
                    "planted": sum(row["planted_retired"] for row in windows),
                    "planted_admitted": sum(row["admitted"] - row["null_admitted"] for row in windows)},
        "admitted": sum(row["admitted"] for row in windows),
        "overflow": sum(row["overflow"] for row in windows),
        "near_copy": sum(row["near_copy"] for row in windows),
        "selected": sum(len(row["candidates"]) for row in windows),
        "holdout_passed": sum(row["holdout_passed"] for row in windows),
        "campaigns": sum(row["campaigns"] for row in windows),
        "pbo_skipped_no_eligible_runs": sum(row["pbo_skipped_no_eligible_runs"] for row in windows),
        "trial_count_min": min(row["trials"] for row in windows),
        "trial_count_max": max(row["trials"] for row in windows),
    }
    uppers = [split_upper, direct_upper, *(report[measure]["upper"] for measure in manifest["targets"])]
    if not all(upper is None or np.isfinite(upper) for upper in uppers):
        raise ValueError("Every upper a target judges must be finite")
    report["targets_pass"] = all(report[measure]["upper"] is not None and report[measure]["upper"] < limit
                                 for measure, limit in manifest["targets"].items())
    return report


def select_policy(summaries: dict, policies) -> int | None:
    """The first declared trailing policy whose summaries pass the targets in every shape and scenario, if any."""
    return next((policy for policy in policies
                 if all(summary["targets_pass"] for by_policy in summaries.values()
                        for summary in by_policy[str(policy)].values())), None)


def _simulate_job(arguments):
    manifest, shape, scenario, seed, policies, planted, settings = arguments
    return _simulate_window(manifest, shape, scenario, seed, policies, planted, settings=settings)


def _forward_job(arguments):
    manifest, scenario, seed, policies, settings = arguments
    return null_forward_losses(manifest, scenario, seed, policies, settings=settings)


def _seeds(start, count, scenario_number):
    start += 100000 * scenario_number
    return range(start, start + count)


def _validate_simulation_settings(manifest, settings):
    for name in ("base_fee_per_side", "stress_fee_per_side", "forward_slots"):
        if name in manifest and manifest[name] != getattr(settings, name):
            raise ValueError(f"Simulation declaration conflicts with frozen protocol: {name}")


def _counts(declared):
    if isinstance(declared, int) and not isinstance(declared, bool):
        return {declared}
    if isinstance(declared, dict) and set(declared) == {"between"} and len(declared["between"]) == 2:
        low, high = declared["between"]
        return set(range(low, high + 1))
    if isinstance(declared, dict) and set(declared) == {"one_of"}:
        return set(declared["one_of"])
    raise ValueError(f"A count is a number, {{\"between\": [low, high]}} or {{\"one_of\": [...]}}, not {declared!r}")


def validate_model(manifest: dict, settings: ProtocolSettings):
    """Refuse a model before it runs rather than after hours: the settings must allocate at a bound, the D20a targets,
    the direct upper's z and the trailing policies must be declared, every shape must declare batches of 5 or 9
    variations (D15) and its own seeds, and every window and forward record seed must be its own."""
    _validate_simulation_settings(manifest, settings)
    if not settings.allocation_enabled:
        raise ValueError("A simulation sizes at the settings' forward bound, so the settings must enable allocation")
    if set(manifest["targets"]) != set(TARGETS):
        raise ValueError(f"A model freezes the D20a targets {', '.join(TARGETS)}")
    direct_upper_z = manifest.get("direct_upper_z")
    if (isinstance(direct_upper_z, bool) or not isinstance(direct_upper_z, int | float)
            or not 0 < direct_upper_z < np.inf):
        raise ValueError("A model declares direct_upper_z, the standard errors its direct mean null loss upper adds, "
                         "as a positive number")
    policies = manifest["trailing_policies"]
    if not policies or len(set(policies)) != len(policies) or not all(
            isinstance(policy, int) and not isinstance(policy, bool) and policy > 0 for policy in policies):
        raise ValueError("A model declares distinct trailing records in days, in the order calibration tries them")
    if not manifest["shapes"]:
        raise ValueError("A model declares at least one campaign shape")
    for name, shape in manifest["shapes"].items():
        batches, variations = _counts(shape["batches_per_campaign"]), _counts(shape["variations_per_batch"])
        if not batches or min(batches) < 1:
            raise ValueError(f"Shape {name} declares campaigns without a batch")
        if not variations or not variations <= set(SIZES):
            raise ValueError(f"Shape {name}'s batches hold 5 or 9 variations")
    used = set()
    for phase in PHASES:
        groups = [(shape[f"{phase}_seed"], manifest[f"{phase}_windows"]) for shape in manifest["shapes"].values()]
        groups.append((manifest[f"{phase}_forward_seed"], manifest["forward_records"]))
        for start, count in groups:
            for scenario_number in range(len(manifest["scenarios"])):
                seeds = set(_seeds(start, count, scenario_number))
                if used & seeds:
                    raise ValueError("Window and forward record seeds must be disjoint across phases, shapes and scenarios")
                used |= seeds


def producer_code(source_root=None) -> dict[str, str]:
    """The SHA-256 of each file that produces a simulation report: the simulator and the policy code it runs, read
    from a checkout or, by default, from the running code."""
    directory = Path(__file__).parent if source_root is None else Path(source_root, "swarms", "trading")
    return {name: sha256((directory / name).read_bytes()).hexdigest() for name in PRODUCER_CODE}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _run_phase(phase, manifest, policies, settings, executor, progress):
    def run(job, arguments, chunksize=1):
        return executor.map(job, arguments, chunksize=chunksize) if executor else map(job, arguments)

    part = {"protocol_settings": {str(policy): trailing_policy(settings, policy).model_dump() for policy in policies},
            "summaries": {}, "window_records": [], "null_forward_losses": {}}
    records = manifest["forward_records"]
    for scenario_number, scenario in enumerate(manifest["scenarios"]):
        losses = {policy: [] for policy in policies}
        jobs = ((manifest, scenario, seed, policies, settings)
                for seed in _seeds(manifest[f"{phase}_forward_seed"], records, scenario_number))
        for completed, row in enumerate(run(_forward_job, jobs, chunksize=16), start=1):
            for policy, loss in zip(policies, row, strict=True):
                losses[policy].append(loss)
            if progress and (completed % 1024 == 0 or completed == records):
                progress(f"{phase} forward", scenario["name"], completed, records)
        part["null_forward_losses"][scenario["name"]] = {str(policy): losses[policy] for policy in policies}
    count = manifest[f"{phase}_windows"]
    for shape_name, shape in manifest["shapes"].items():
        part["summaries"][shape_name] = {str(policy): {} for policy in policies}
        for scenario_number, scenario in enumerate(manifest["scenarios"]):
            windows = {policy: [] for policy in policies}
            jobs = ((manifest, shape_name, scenario, seed, policies, phase == "discovery", settings)
                    for seed in _seeds(shape[f"{phase}_seed"], count, scenario_number))
            for completed, outcomes in enumerate(run(_simulate_job, jobs), start=1):
                for policy, outcome in zip(policies, outcomes, strict=True):
                    windows[policy].append(outcome)
                    part["window_records"].append(outcome)
                if progress and (completed % 16 == 0 or completed == count):
                    progress(phase, f"{shape_name} {scenario['name']}", completed, count)
            for policy in policies:
                part["summaries"][shape_name][str(policy)][scenario["name"]] = summarize_windows(
                    windows[policy], part["null_forward_losses"][scenario["name"]][str(policy)], manifest,
                    settings=trailing_policy(settings, policy))
    return part


def run_simulation(manifest: dict, workers: int = 1, progress=None, *, settings: ProtocolSettings) -> dict:
    """Calibration runs every declared trailing policy across every shape and scenario on its own seeds and selects
    the first that passes all of them; validation and discovery then run only that policy, on untouched seeds. With no
    policy selected nothing runs after calibration and nothing is accepted (D20, D20a, D21)."""
    validate_model(manifest, settings)
    report = {"manifest_sha256": sha256(_canonical(manifest).encode()).hexdigest(), "manifest": manifest,
              "code_sha256": producer_code()}
    policies = manifest["trailing_policies"]
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        report["calibration"] = _run_phase("calibration", manifest, policies, settings, executor, progress)
        selected = select_policy(report["calibration"]["summaries"], policies)
        report["calibration"]["selected_policy"] = selected
        if selected is not None:
            for phase in ("validation", "discovery"):
                report[phase] = _run_phase(phase, manifest, [selected], settings, executor, progress)
    finally:
        if executor:
            executor.shutdown()
    report["policy_accepted"] = selected is not None and select_policy(report["validation"]["summaries"],
                                                                      [selected]) == selected
    return report


def admitted_policy(report: dict, *, model: dict, settings: ProtocolSettings, source_root) -> int:
    """The trailing record a simulation report admits for a window frozen with `settings` from the checkout at
    `source_root`, checked from the report's own contents (D21). Its model must be the window's frozen model and the
    code that produced it the checkout's policy code, which also runs this check. Its calibration must hold every
    declared policy's windows and forward records for every shape and scenario on the model's seeds and counts, at the
    window's settings but for the trailing record; recomputed from those records, it must select the window's trailing
    record. That policy's validation, at settings byte-identical to the window's, must pass every shape and scenario
    when recomputed too. Any other report is an InadmissibleReport."""
    if report.get("manifest") != model:
        raise InadmissibleReport("The report's model is not the window's frozen simulation model")
    try:
        validate_model(model, settings)
    except ValueError as error:
        raise InadmissibleReport(str(error)) from error
    producer = producer_code(source_root)
    if report.get("code_sha256") != producer or producer_code() != producer:
        raise InadmissibleReport("The report's producer code is not the window's policy code")
    policies = model["trailing_policies"]
    selected = select_policy(_recomputed_summaries(report, "calibration", model, policies, settings), policies)
    if selected is None:
        raise InadmissibleReport("Calibration selected no trailing record, so allocation stays off")
    if selected != settings.forward_trailing_days:
        raise InadmissibleReport(f"Calibration selected the {selected}-day trailing record but the window's settings "
                                 f"hold {settings.forward_trailing_days} days")
    validation = _recomputed_summaries(report, "validation", model, [selected], settings)
    failing = sorted(f"{shape} {scenario}" for shape, by_policy in validation.items()
                     for scenario, summary in by_policy[str(selected)].items() if not summary["targets_pass"])
    if failing:
        raise InadmissibleReport(f"Validation of the {selected}-day trailing record misses the targets in "
                                 f"{', '.join(failing)}")
    return selected


def _recomputed_summaries(report, phase, model, policies, settings):
    part = report.get(phase)
    if not isinstance(part, dict):
        raise InadmissibleReport(f"The report holds no {phase} runs")
    recorded = part.get("protocol_settings", {})
    if set(recorded) != {str(policy) for policy in policies}:
        raise InadmissibleReport(f"The report's {phase} runs don't hold exactly the trailing records {policies}")
    for policy in policies:
        if _canonical(recorded[str(policy)]) != _canonical(trailing_policy(settings, policy).model_dump()):
            raise InadmissibleReport(f"The report's {phase} settings of the {policy}-day trailing record are not the "
                                     f"window's")
    cells = {}
    for row in part.get("window_records", []):
        cells.setdefault((row.get("shape"), row.get("scenario"), row.get("policy")), []).append(row)
    expected = {(shape, scenario["name"], policy) for shape in model["shapes"] for scenario in model["scenarios"]
                for policy in policies}
    if set(cells) != expected:
        raise InadmissibleReport(f"The report's {phase} windows miss or add a shape, scenario or trailing record")
    summaries = {}
    for shape_name, shape in model["shapes"].items():
        summaries[shape_name] = {str(policy): {} for policy in policies}
        for scenario_number, scenario in enumerate(model["scenarios"]):
            seeds = list(_seeds(shape[f"{phase}_seed"], model[f"{phase}_windows"], scenario_number))
            for policy in policies:
                rows = cells[(shape_name, scenario["name"], policy)]
                if sorted(row["seed"] for row in rows) != seeds:
                    raise InadmissibleReport(f"The report's {phase} windows of {shape_name} {scenario['name']} are "
                                             f"not the model's seeds")
                losses = part.get("null_forward_losses", {}).get(scenario["name"], {}).get(str(policy))
                if not isinstance(losses, list) or len(losses) != model["forward_records"]:
                    raise InadmissibleReport(f"The report's {phase} forward records of {scenario['name']} are not the "
                                             f"model's count")
                try:
                    summary = summarize_windows(rows, losses, model, settings=trailing_policy(settings, policy))
                except ValueError as error:
                    raise InadmissibleReport(f"The report's {phase} records of {shape_name} {scenario['name']} can't "
                                             f"be summarized: {error}") from error
                summaries[shape_name][str(policy)][scenario["name"]] = summary
    return summaries
