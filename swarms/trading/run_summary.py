from collections import defaultdict
import json
from pathlib import Path
import sys

import pandas as pd

from swarms.trading.campaign_data import CampaignData
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.gates import gate_input
from swarms.trading.strategy import compile_spec, run_strategy

MEASUREMENTS = ("wall_seconds", "baseline_rss_bytes", "peak_rss_bytes", "commit")


def run_trial(campaign: CampaignData, spec, *, symbol, start, end) -> dict:
    """One declared trial executed on its campaign's data, summarized as the ledger records it.

    The loop and the verification mode both execute trials here, so a re-score under a later code version can reproduce
    a recorded summary exactly. A symbol makes it a single-coin run.
    """
    compiled = compile_spec(spec)
    market, inputs, eligible = campaign.strategy_inputs(compiled.spec.timeframe_hours)
    result = run_strategy(market, compiled, inputs, eligible, start=start, end=end, settings=campaign.settings,
                          symbol=symbol)
    measured = gate_input(result, pooled=symbol is None, settings=campaign.settings)
    return {"pooled": symbol is None, "days": [day.date().isoformat() for day in measured.daily_returns.index],
            "daily_returns": measured.daily_returns.tolist(), "stressed_returns": measured.stressed_returns.tolist(),
            "entry_days": [day.isoformat() for day in result.entry_days], "trade_pnl": list(measured.trade_pnl),
            "coin_pnl": measured.coin_pnl, "trades": len(result.trades), "skipped_entries": len(result.skipped_entries),
            "flags": list(result.flags)}


def research_payload(summary) -> dict:
    """A summary without its measurements: what a re-score under another code version must reproduce exactly."""
    return {key: value for key, value in summary.items() if key not in MEASUREMENTS}


def replay(request) -> list[dict]:
    """Re-run the requested trials on an exploration snapshot with the code of the working directory.

    The verification mode runs this in a child process on candidate code. The child gets the trials, the snapshot and
    its manifest hash and nothing else: no ledger connection, no model and no way to declare anything.
    """
    exploration = ExplorationData(request["snapshot"], expected_sha256=request["manifest_sha256"],
                                  source_root=Path.cwd())
    spans = defaultdict(list)
    for trial in request["trials"]:
        spans[pd.Timestamp(trial["start"]), pd.Timestamp(trial["end"]), tuple(trial["input_sets"])].append(trial)
    return [result for (start, end, input_sets), trials in spans.items()
            for result in _replay_span(exploration, trials, start=start, end=end, input_sets=input_sets)]


def _replay_span(exploration, trials, *, start, end, input_sets):
    campaign = CampaignData(exploration, start=start, end=end, input_sets=input_sets)
    results = []
    for trial in trials:
        try:
            summary = run_trial(campaign, trial["spec"], symbol=trial["symbol"], start=start, end=end)
            results.append({"trial_id": trial["id"], "status": "completed", "summary": summary})
        except ValueError as error:
            results.append({"trial_id": trial["id"], "status": "failed", "summary": {"error": str(error)}})
    return results


if __name__ == "__main__":
    print(json.dumps(replay(json.loads(sys.stdin.read())), allow_nan=False))
