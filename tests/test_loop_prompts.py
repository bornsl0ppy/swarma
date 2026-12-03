"""What each step asks a model (5.6, D22, D27): the contents of every prompt, and that no prompt ever holds data from
the sealed holdout onwards, legacy runs, the phase 7 dry run or anything from the operator (done-when 4)."""
from datetime import datetime, timezone
import json
import sqlite3

import pytest

from swarms.trading.blocks import registry
from swarms.trading.loop.prompts import catalogue
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.loop.significance import sharpe_bar
from swarms.trading.store import DRY_RUN_PURPOSE, RunDeclaration, Verdict
from tests.journal_bot import local_with_bot
from tests.loop_harness import WINDOW_ID, Crash, CrashingStore, fast_directory, leaks, proposing, runner, scripted

HOLDOUT_START = datetime(2025, 10, 1, tzinfo=timezone.utc)
SEARCH = (datetime(2022, 10, 1, tzinfo=timezone.utc), HOLDOUT_START)
CANARIES = {name: f"canary-{name}-7f3a9c" for name in ("legacy", "dry-run", "dry-run-hypothesis", "maintenance",
                                                        "holdout", "forward", "other-window", "late-campaign")}
LEGACY_RUNS = [
    {"id": "9b9e8368-4929-461f-87a5-7a40a623a83d", "timestamp": "2026-03-20T10:50:59.680717+00:00",
     "symbol": "ETH/USDT", "timeframe": "1h", "error": None,
     "strategy_spec": {"strategy_type": "momentum", "lookback": 20, "note": CANARIES["legacy"]}, "params": None},
    {"id": "e2d5a3c4-7b1e-4f0a-8c6d-5a9b3e2f1d40", "timestamp": "2026-10-06T15:10:36.201643+00:00",
     "symbol": "JUP/USDT", "timeframe": "15m", "error": None,
     "strategy_spec": {"strategy_type": "breakout", "campaign_id": "binance-20261006-seed42",
                       "data_cutoff": "2026-10-06T00:00:00+00:00"}, "params": None},
]


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture
def directory(tmp_path):
    with fast_directory(tmp_path) as found:
        yield found


def seeded_ledger(path):
    """A ledger holding everything a prompt must never see beside the window's own exploration campaigns: legacy runs,
    the phase 7 dry run, a maintenance campaign, another window's campaign, holdout reads, forward slots and the
    operator's pause."""
    store = local_with_bot(path)
    store.backfill_legacy(LEGACY_RUNS)
    dry_run = store.declare_campaign(window_id=WINDOW_ID, kind="exploration", search_start=SEARCH[0],
                                     search_end=SEARCH[1],
                                     declaration={"purpose": DRY_RUN_PURPOSE, "note": CANARIES["dry-run"]})
    rescores = store.declare_batch(dry_run, sequence=1, hypothesis={"mechanism": CANARIES["dry-run-hypothesis"]},
                                   runs=[RunDeclaration(spec={"legacy": run["id"]}, rescore_of=run["id"])
                                         for run in LEGACY_RUNS])
    for trial in rescores.pending:
        store.record_summary(trial.id, {"daily_returns": [0.01], "note": CANARIES["dry-run"]})
    store.end_campaign(dry_run, reason="batch_limit", judge=lambda count: Verdict(record={"note": CANARIES["dry-run"]}))
    store.declare_campaign(window_id=WINDOW_ID, kind="maintenance", search_start=SEARCH[0], search_end=SEARCH[1],
                           declaration={"purpose": CANARIES["maintenance"]})
    late = store.declare_loop_campaign(window_id="window-2", number=1, search_start=HOLDOUT_START,
                                       search_end=datetime(2026, 10, 1, tzinfo=timezone.utc), campaign_limit=10,
                                       declaration={"theme": CANARIES["other-window"], "provider": "openai"})
    late_batch = store.declare_batch(late, sequence=1, hypothesis={"id": "h1", "mechanism": CANARIES["late-campaign"]},
                                     runs=[RunDeclaration(spec={"variation": 0})])
    store.pause_window(WINDOW_ID, "operator")
    store.resume_window(WINDOW_ID)
    store.close()
    with sqlite3.connect(path) as connection:
        connection.execute("insert into holdout_reads (trial_id, venue, declared_at, window_id, journal_sequence, "
                           "definition_sha256, confirmation_manifest_sha256, code_version) values "
                           "(?, 'binance', '2026-10-20T00:00:00.000000+00:00', ?, 1, ?, ?, ?)",
                           (rescores.pending[0].id, WINDOW_ID, "7" * 64, "6" * 64, "c" * 64))
        connection.execute("insert into holdout_read_results (trial_id, outcome, checks, recorded_at) values "
                           "(?, 'failed_data', ?, '2026-10-21T00:00:00.000000+00:00')",
                           (rescores.pending[0].id, json.dumps({"note": CANARIES["holdout"]})))
        connection.execute("insert into confirmation_messages (id, window_id, kind, payload, created_at) values "
                           "(1, ?, 'read', ?, '2026-10-21T00:00:00.000000+00:00')",
                           (WINDOW_ID, json.dumps({"note": CANARIES["holdout"]})))
        connection.execute("insert into forward_slots (trial_id, window_id, position, admitted_at) values "
                           "(?, ?, 1, '2026-10-22T00:00:00.000000+00:00')", (late_batch.pending[0].id, "window-2"))
    return dry_run, late


def test_the_drafting_prompt_holds_the_protocol_the_blocks_the_earlier_campaigns_and_the_trial_count_with_its_bar(
        directory):
    store, adapter = local_with_bot(directory / "ledger.sqlite3"), scripted()
    try:
        looped = runner(store, adapter=adapter)
        looped.run_campaign()
        looped.run_campaign()
    finally:
        store.close()
    first, second = [prompt for _, prompt in adapter.asked if prompt.startswith("Draft campaign")]
    assert first.startswith(f"Draft campaign 1 of window {WINDOW_ID}.")
    for expected in ("Search period: 2022-10-01 to 2025-09-30, UTC days.",
                     "- P, prices: OHLC, volume, quote volume, trade count and taker flows per bar: from 2022-10-01",
                     "- X, positioning:", "Timeframes: 1h, 4h, 1d decision bars",
                     "fees of 5 bps per side, with a stress test at 10 bps", "(DSR) of at least 0.80",
                     "in at least 55% of full half-years and in the last 2 years", "within 2.5 times",
                     "at least 50 entry days", "at least 50% of its batch's variations profitable",
                     "at most 20 batches of 5 or 9 variations", "at most 3 candidates",
                     "probability of backtest overfitting is 0.5 or more", "The trial count is 0 and the bar",
                     "search_papers tool", "Earlier campaigns of this window:\n- none yet", "Grid D (durations in hours)",
                     "- pct (transform, per coin): x float -> float; parameters: hours on grid D, default 24",
                     "references: Ficura 2023 distance to high (Jun 2017 - Dec 2022)"):
        assert expected in first, expected
    bar = sharpe_bar(10, (SEARCH[1] - SEARCH[0]).days, dsr_threshold=0.8, annualization_days=365)
    assert f"The trial count is 10 and the bar is a DSR of 0.80, about an annualized alpha Sharpe of {bar:.2f}" in second
    assert "- Campaign 1: carry and momentum. Input sets P; timeframes 1d. It ended at its call or token budget after " \
           "2 batches, at a trial count of 10;" in second
    assert "  h1: persistent drift (1 batch, 5 trials completed and 0 failed, best DSR" in second
    assert "  Narrative: narrated " in second
    assert f"{LOOP_SETTINGS.trial_cap - 10:,} trials remain under the window's trial cap" in second


def test_the_planning_prompt_holds_the_bank_the_batch_reports_and_reviews_so_far_and_the_counts_with_the_bar(
        directory):
    store, adapter = local_with_bot(directory / "ledger.sqlite3"), scripted()
    try:
        runner(store, adapter=adapter).run_campaign()
        review = store.batches(store.cap_campaigns(WINDOW_ID)[0].id)[0].review["text"]
    finally:
        store.close()
    first, second = [prompt for _, prompt in adapter.asked if prompt.startswith("Plan batch")]
    assert first.startswith(f"Plan batch 1 of campaign 1 of window {WINDOW_ID}.")
    for expected in ("Campaign 1: carry and momentum",
                     "Input sets P; timeframes 1d; its runs cover 2022-10-01 to 2025-09-30 (1096 days).",
                     "- h1: persistent drift\n  Expected: steady gains\n  Disproved by: no drift\n  Papers: none\n"
                     "  Coins: pooled rule", "Batches so far:\n- none yet", "This campaign may declare 20 more batches.",
                     "Sources by input set: P: $open", "Grid M (multipliers)",
                     "one strategy at the batch's centre, with the grid parameters to vary around it",
                     "The batch runs 5 or 9 trials",
                     "- Write the centre: one strategy with every parameter on its grid.",
                     "each named by its path: nodes.<node id>.<parameter> for any parameter its node's block reads at "
                     "the centre's values, set or left at its default; entry.cooldown_hours; exits.horizon.hours; "
                     "exits.stop.multiplier, exits.take_profit.multiplier or, for a chandelier trail, "
                     "exits.trail.multiplier.",
                     "A parameter's grid holds only the values its node accepts on the centre's timeframe with its other "
                     "values: durations of whole bars and windows long enough to give a value.",
                     "- Choose the size: 5 trials vary one or two parameters, 9 trials vary two.",
                     "At a grid edge a missing step becomes the next unused step on the other side",
                     "Every trial must compile.",
                     "Answer with the hypothesis id, the centre, the varied parameters, the size and"):
        assert expected in first, expected
    assert ("Batches so far:\n- Batch 1 tested h1, varying nodes.ret.hours over 24, 48, 72, 96, 120 around this centre:\n"
            "  1d, input sets P, pooled; ret = pct(x=$close, hours=72); rank = cs_rank(x=ret); up = gt(x=rank, threshold=")\
        in second
    assert "; long up; entry level, cooldown 24h, opposite ignore; exits horizon 24h\n  Variations: 5 declared" in second
    assert f"  Review: {review}" in second and "Best run by DSR: alpha Sharpe" in second
    assert "The trial count is 5 and the bar is a DSR of 0.80" in second
    assert "This campaign may declare 19 more batches." in second


def test_the_review_and_narrative_prompts_hold_the_hypothesis_and_the_deterministic_numbers(directory):
    store, adapter = local_with_bot(directory / "ledger.sqlite3"), scripted()
    try:
        ended = runner(store, adapter=adapter).run_campaign()
    finally:
        store.close()
    review = next(prompt for _, prompt in adapter.asked if prompt.startswith("Review batch 2"))
    for expected in (f"Review batch 2 of campaign 1 of window {WINDOW_ID}.", "The batch tested h2: noise",
                     "It varied nodes.ret.hours over 24, 48, 72, 96, 120 around this centre:\n1d, input sets P, pooled; "
                     "ret = pct(x=$close, hours=72)", "up = ge(x=rank, threshold=",
                     "Expected: nothing", "Disproved by: any edge", "Variations: 5 declared, 5 completed, 0 failed",
                     "after 10 trials.", "Per half-year", "2022H2 (partial)", "Per coin, the best run's P&L: 3 coins"):
        assert expected in review, expected
    narrative = adapter.asked[-1][1]
    for expected in (f"Narrate the end of campaign 1 of window {WINDOW_ID}.", "Theme: carry and momentum",
                     "- h1: persistent drift", "ended at its call or token budget after 2 batches",
                     "10 trials completed and 0 failed; trial count 10 at its end",
                     f"{ended.verdict['pbo']:.2f}", "- Batch 1 (h1): reviewed ", "- Batch 2 (h2): reviewed "):
        assert expected in narrative, expected


def test_no_prompt_of_the_fixture_campaigns_holds_holdout_data_legacy_runs_the_dry_run_or_the_operators_records(
        directory):
    path = directory / "ledger.sqlite3"
    dry_run, late = seeded_ledger(path)
    adapter = scripted(planned=proposing)
    store = local_with_bot(path)
    try:
        looped = runner(store, adapter=adapter)
        assert looped.run() == "paused"
        for proposal in store.block_proposals(WINDOW_ID):
            store.record_disposition(proposal.batch_id, decision="approved", code_version="d" * 64)
        store.resume_window(WINDOW_ID)
        looped.run_campaign()
        trial_ids = [trial.id for campaign in store.campaigns(WINDOW_ID) + store.campaigns("window-2")
                     if campaign.declaration.get("number") is None or campaign.window_id != WINDOW_ID
                     for trial in store.campaign_trials(campaign.id)]
    finally:
        store.close()
    forbidden = [*CANARIES.values(), *(run["id"] for run in LEGACY_RUNS), "binance-20261006-seed42", dry_run, late,
                 DRY_RUN_PURPOSE, *trial_ids, "2026-04-30", "2026-05-31", "2026-06-30", "d" * 64]
    prompts = [prompt for _, prompt in adapter.asked]
    assert {prompt.split(" ")[0] for prompt in prompts} == {"Draft", "Plan", "Review", "Narrate"}
    assert len(prompts) == 3 * 6
    for prompt in prompts:
        assert leaks(prompt, HOLDOUT_START, forbidden) == [], prompt.splitlines()[0]


def test_the_scan_finds_holdout_dates_in_any_form_and_the_forbidden_strings():
    planted = ("2025-10-01 2025-11 Oct 2025 2026H1 canary 2025-09-30 Sep 2025 2025H2 2212.06888v6 "
               "5279065d-e6b1-2025-11ab")
    assert leaks(planted, HOLDOUT_START, ["canary"]) == ["canary", "2025-10-01", "2025-11", "Oct 2025", "2026H1"]


def test_the_catalogue_leaves_out_references_published_after_the_holdout_started():
    from dataclasses import replace
    from swarms.trading.blocks import Reference

    blocks = registry()
    late = Reference("A 2026 study of perpetual funding", "https://arxiv.org/abs/2601.00001", "Jan 2025 - Mar 2026",
                     post_holdout=True)
    blocks["hmom"] = replace(blocks["hmom"], references=blocks["hmom"].references + (late,))
    text = catalogue(blocks)
    assert "Ficura 2023 distance to high" in text and "A 2026 study" not in text and "Mar 2026" not in text
    assert "Strategy language mathematical definitions" not in text
    assert len(catalogue(registry())) < 30_000


def test_the_catalogue_states_what_every_block_computes_and_how_many_bars_it_waits():
    blocks = registry()
    text = catalogue(blocks)
    assert all(block.definition and block.definition in text for block in blocks.values())
    assert "Returns cond[t] unchanged" in blocks["regime"].definition
    assert "Warmup 4L - 1 bars" in blocks["ema"].definition


def test_a_crash_never_changes_what_the_prompts_hold(directory):
    reference = scripted()
    store = local_with_bot(directory / "reference.sqlite3")
    try:
        runner(store, adapter=reference).run_campaign()
    finally:
        store.close()
    crashing = CrashingStore(local_with_bot(directory / "crashed.sqlite3"), after=13)
    crashed = scripted()
    try:
        with pytest.raises(Crash):
            runner(crashing, adapter=crashed).run_campaign()
    finally:
        crashing.store.close()
    store, resumed = local_with_bot(directory / "crashed.sqlite3"), scripted()
    try:
        runner(store, adapter=resumed).run_campaign()
    finally:
        store.close()
    assert [prompt for _, prompt in crashed.asked + resumed.asked] == [prompt for _, prompt in reference.asked]


def test_every_role_reads_the_judging_rules_and_the_planner_also_reads_how_a_strategy_runs(directory):
    store, adapter = local_with_bot(directory / "ledger.sqlite3"), scripted()
    try:
        runner(store, adapter=adapter).run_campaign()
    finally:
        store.close()
    drafting, planning, review = (next(prompt for _, prompt in adapter.asked if prompt.startswith(start))
                                  for start in ("Draft campaign", "Plan batch", "Review batch"))
    for prompt in (drafting, planning, review):
        for expected in ("(DSR) of at least 0.80", "Every other gate reads the run's net daily P&L", "its 5 best days",
                         "its 5 best trades", "correlates above 0.7", "or cannot be computed",
                         "deploys about a tenth of it"):
            assert expected in prompt, expected
    for expected in ("fill at the next bar's open", "in the order stop, take_profit, trail, signal, horizon",
                     "an edge that falls in a cooldown or between rebalance bars is lost",
                     "entries happen only on rebalance bars", "loses its whole stake",
                     "a missing signal exit or trail input fails the whole trial", "and(x, not(long))",
                     "every warmup eats scored days", "more than 5 minutes after its settlement"):
        assert expected in planning, expected
    for prompt in (drafting, planning):
        assert "a third refused answer in one step ends the campaign" in prompt
    for prompt in (drafting, review):
        assert "How a strategy runs:\n- Decisions use a bar's close and fill at the next bar's open." in prompt
    assert "Its blocks:\n- cs_rank: Percentile rank of x[t]" in review and "\n- pct: x[t] / x[t-L] - 1" in review
    assert "How to read the blocks:" in review


def test_a_centre_reads_with_every_parameter_its_blocks_read_defaults_included():
    from swarms.trading.loop.prompts import strategy_text
    from swarms.trading.strategy import StrategySpec

    spec = StrategySpec.model_validate({
        "timeframe_hours": 4, "input_sets": ["P"],
        "nodes": [{"id": "smooth", "block": "roll", "inputs": {"x": "$close"}},
                  {"id": "up", "block": "gt", "inputs": {"x": "smooth"}}],
        "long": "up", "exits": [{"kind": "horizon", "hours": 24}]}).model_dump(mode="json")
    text = strategy_text(spec, None)
    assert "smooth = roll(x=$close, hours=24, gap_hours=0, reducer=mean)" in text and "up = gt(x=smooth, threshold=0)" in text
