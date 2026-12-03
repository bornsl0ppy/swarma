from swarms.trading.protocol_settings import ProtocolSettings

from dataclasses import dataclass

import numpy as np
import pandas as pd

from swarms.trading.gates import Candidate, GateInput, GateResult, evaluate_gates, select_candidates
from swarms.trading.statistics import fit_alpha_many, probability_of_backtest_overfitting, sharpe_statistics_many


@dataclass(frozen=True)
class CampaignTrial:
    run_id: str
    batch_id: str
    hypothesis_id: str
    gate_input: GateInput | None


@dataclass(frozen=True)
class CampaignVerdict:
    """PBO is None when no trial passed the risk gate or the campaign's splits cannot be scored."""
    gates: dict[str, GateResult]
    pbo: float | None
    pbo_excluded: tuple[str, ...]
    pbo_degenerate: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    exposures: pd.DataFrame


def evaluate_campaign(trials, references: pd.DataFrame, trial_count: int, *,
                      settings: ProtocolSettings) -> CampaignVerdict:
    trials = tuple(trials)
    run_ids = [trial.run_id for trial in trials]
    if not run_ids or len(set(run_ids)) != len(run_ids):
        raise ValueError("A campaign verdict needs uniquely identified trials")
    if trial_count < len(trials):
        raise ValueError("The trial count at campaign end includes every trial of the campaign")
    if len({trial.batch_id for trial in trials}) != len({(trial.batch_id, trial.hypothesis_id) for trial in trials}):
        raise ValueError("A batch tests one hypothesis")
    measured = [trial for trial in trials if trial.gate_input is not None]
    if any(not trial.gate_input.daily_returns.index.equals(references.index) for trial in measured):
        raise ValueError("Every measured trial covers the campaign's common span")
    excluded = tuple(trial.run_id for trial in trials if trial.gate_input is None)
    gates = {run_id: GateResult({"G1": False}, 0.0) for run_id in run_ids}
    if not measured:
        return CampaignVerdict(gates, None, excluded, (), (), pd.DataFrame(index=references.columns))
    returns = pd.DataFrame(np.column_stack([trial.gate_input.daily_returns.to_numpy() for trial in measured]),
                           index=references.index, columns=[trial.run_id for trial in measured])
    alpha, exposures, _ = fit_alpha_many(returns, references, settings=settings)
    dsr = sharpe_statistics_many(alpha, trial_count, settings=settings).dsr
    batches = {}
    for trial in trials:
        batches.setdefault(trial.batch_id, []).append(None if trial.gate_input is None
                                                      else trial.gate_input.daily_returns)
    for trial in measured:
        if dsr[trial.run_id] >= settings.dsr_threshold:
            gates[trial.run_id] = evaluate_gates(trial.gate_input, references, trial_count,
                                                 batches[trial.batch_id], settings=settings)
        else:
            gates[trial.run_id] = GateResult({"G1": False}, float(dsr[trial.run_id]))
    if not any(result.passed for result in gates.values()):
        return CampaignVerdict(gates, None, excluded, (), (), exposures)
    overfitting = probability_of_backtest_overfitting(returns, references, settings=settings)
    candidates = () if overfitting.probability is None else select_candidates(
        [Candidate(trial.run_id, trial.hypothesis_id, gates[trial.run_id], alpha[trial.run_id]) for trial in measured],
        overfitting.probability, settings=settings)
    return CampaignVerdict(gates, overfitting.probability, excluded, overfitting.degenerate, candidates, exposures)
