"""The loop on the fixture window's exploration snapshot, with real trials and reference portfolios."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from swarms.trading.approvals import Deployment
from swarms.trading.loop.backtests import SnapshotBacktests
from swarms.trading.loop.runner import Runner, Window
from swarms.trading.run_summary import replay, research_payload
from tests.checkouts import ROOT
from tests.journal_bot import local_with_bot
from tests.loop_harness import (CODE_VERSION, COMMIT, DEFINITION_SHA256, DRAFT, ROLES_SHA256, WINDOW_ID,
                                ScriptedInstallation, approvals, installed_host, leaks, planned_batch, scripted,
                                variation)

FIXTURE_DRAFT = DRAFT | {"timeframes": [4]}
NEIGHBOURHOODS = {1: [(72, 24), (48, 24), (60, 24), (96, 24), (100, 24)],
                  2: [(72, 48), (60, 48), (96, 48), (72, 24), (72, 60), (60, 24), (60, 60), (96, 24), (96, 60)]}


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture(scope="module")
def exploration(tmp_path_factory):
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.universe import build_eligibility
    from swarms.trading.window_manifest import WindowDefinition
    from tests.fixture_window import load_fixture_window
    from tests.test_window_manifest import definition_data

    window = load_fixture_window()
    template = definition_data()["symbol_map"][0]
    records = [template | {"symbol": symbol, "instrument_id": symbol.lower(), "base_asset": symbol[:-4],
                           "listed_at": info["listed_at"], "delisted_at": info["delisted_at"],
                           "settlement_price": info.get("settlement_price"),
                           "settlement_source": info.get("settlement_source")}
               for symbol, info in window.metadata["symbols"].items()]
    definition = WindowDefinition.model_validate(definition_data() | {
        "search_start": "2024-02-01T00:00:00Z", "holdout_start": "2024-03-01T00:00:00Z",
        "cutoff": "2025-03-01T00:00:00Z", "symbol_map": records, "input_starts": []})
    tables = {name: window.tables[name] for name in ("klines", "mark_prices", "funding", "premium_index", "metrics")}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start="2024-02-01T00:00:00Z",
                                              end="2024-03-01T00:00:00Z", settings=definition.settings)
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]
    directory = tmp_path_factory.mktemp("loop-fixture-window")
    manifest = write_snapshot(directory / "exploration", definition, tables, stage="exploration")
    return ExplorationData(directory / "exploration", expected_sha256=manifest.sha256, source_root=ROOT)


def momentum(lookback, horizon, cooldown=0, conditions=("gt", "lt")):
    return {"timeframe_hours": 4, "input_sets": ["P"],
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": lookback}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}},
                      {"id": "up", "block": conditions[0], "inputs": {"x": "rank"}, "params": {"threshold": .8}},
                      {"id": "down", "block": conditions[1], "inputs": {"x": "rank"}, "params": {"threshold": .2}}],
            "long": "up", "short": "down", "entry": {"trigger": "level", "cooldown_hours": cooldown,
                                                     "opposite": "ignore"},
            "exits": [{"kind": "horizon", "hours": horizon}]}


def momentum_plan(prompt, size):
    """Odd batches run 5 trials around their centre's lookback, even ones 9 around its lookback and horizon."""
    batch, campaign = planned_batch(prompt)
    conditions = ("gt", "lt") if batch % 2 else ("ge", "le")
    return {"hypothesis": "h1" if batch % 2 else "h2", "proposal": None,
            "centre": variation(momentum(72, 24 * batch, cooldown=4 * (campaign - 1), conditions=conditions)),
            "varied": ["nodes.ret.hours"] if batch % 2 else ["nodes.ret.hours", "exits.horizon.hours"],
            "size": 5 if batch % 2 else 9, "end_campaign": None}


def test_campaigns_run_unattended_on_the_fixture_window_and_every_trial_replays_in_the_verification_mode(
        exploration, tmp_path, monkeypatch):
    definition = exploration.manifest.definition
    store = local_with_bot(tmp_path / "ledger.sqlite3")
    adapter = scripted(draft=FIXTURE_DRAFT, planned=momentum_plan)
    try:
        store.bind_window(WINDOW_ID, DEFINITION_SHA256)
        built = Runner(store, window=Window.of(exploration), installation=ScriptedInstallation(
            approvals(definition), Deployment(CODE_VERSION, ROLES_SHA256)), deployed_commit=COMMIT, adapter=adapter,
                       backtests=SnapshotBacktests(exploration))
        ends = [built.run_campaign() for _ in range(3)]
        campaigns = store.cap_campaigns(WINDOW_ID)
        trials = {campaign.id: store.campaign_trials(campaign.id) for campaign in campaigns}
        batches = {campaign.id: store.batches(campaign.id) for campaign in campaigns}
        roles = [{record.caller.role for record in store.calls(WINDOW_ID, number)} for number in (1, 2, 3)]
        narratives = store.narratives(WINDOW_ID)
    finally:
        store.close()
    assert [(end.reason, end.trials) for end in ends] == [("budget", 14)] * 3
    for campaign in campaigns:
        sequences = {batch.id: batch.sequence for batch in batches[campaign.id]}
        assert {sequence: [(trial.spec["nodes"][0]["params"]["hours"], trial.spec["exits"][0]["hours"])
                           for trial in trials[campaign.id] if sequences[trial.batch_id] == sequence]
                for sequence in (1, 2)} == NEIGHBOURHOODS
    assert [campaign.declaration["provider"] for campaign in campaigns] == ["openai", "anthropic", "openai"]
    assert [{role.split(".")[0] for role in asked} for asked in roles] == [{"openai"}, {"anthropic"}, {"openai"}]
    assert all(narratives[campaign.id] for campaign in campaigns)
    prompts = [prompt for _, prompt in adapter.asked]
    assert len(prompts) == 3 * 6
    assert [leaks(prompt, definition.holdout_start) for prompt in prompts] == [[]] * len(prompts)
    assert [campaign.declaration["manifest_sha256"] for campaign in campaigns] == [exploration.manifest.sha256] * 3
    assert all((campaign.search_start, campaign.search_end) == (definition.search_start, definition.holdout_start)
               for campaign in campaigns)
    recorded = [trial for campaign in campaigns for trial in trials[campaign.id]]
    assert {trial.status for trial in recorded} == {"completed"} and all(trial.summary["trades"] for trial in recorded)
    assert {(len(trial.summary["days"]), trial.summary["pooled"]) for trial in recorded} == {(29, True)}
    assert [(end.verdict["pbo_status"], end.verdict["candidates"]) for end in ends] == [
        ("no trial passed the risk gate", [])] * 3
    monkeypatch.chdir(ROOT)
    replayed = {result["trial_id"]: result for result in replay({
        "snapshot": str(exploration.root), "manifest_sha256": exploration.manifest.sha256,
        "trials": [{"id": trial.id, "spec": trial.spec, "symbol": trial.symbol,
                    "start": campaign.search_start.isoformat(), "end": campaign.search_end.isoformat(),
                    "input_sets": campaign.declaration["input_sets"]}
                   for campaign in campaigns for trial in trials[campaign.id]]})}
    assert {trial.id: research_payload(trial.summary) for trial in recorded} == {
        trial_id: research_payload(result["summary"]) for trial_id, result in replayed.items()}


def test_pooled_and_single_coin_summaries_read_back_from_the_ledger_as_the_gate_inputs_their_runs_produced(
        exploration, tmp_path):
    from swarms.trading.campaign_data import CampaignData
    from swarms.trading.gates import evaluate_gates, gate_input as measured
    from swarms.trading.loop.backtests import CampaignSpan, gate_input
    from swarms.trading.store import RunDeclaration
    from swarms.trading.strategy import compile_spec, run_strategy

    definition = exploration.manifest.definition
    settings = definition.settings
    span = CampaignSpan(definition.search_start, definition.holdout_start, ("P",))
    runs = [(momentum(48, 24), None), (momentum(48, 24), "SYN003USDT")]
    store = local_with_bot(tmp_path / "ledger.sqlite3")
    try:
        campaign_id = store.declare_campaign(window_id=WINDOW_ID, kind="exploration", search_start=span.start,
                                             search_end=span.end, declaration={"input_sets": ["P"]})
        batch = store.declare_batch(campaign_id, sequence=1, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec=spec, symbol=symbol) for spec, symbol in runs])
        backtests = SnapshotBacktests(exploration)
        for trial in batch.pending:
            store.record_summary(trial.id, backtests.run(span, trial.spec, trial.symbol))
        recorded = store.campaign_trials(campaign_id)
    finally:
        store.close()
    campaign = CampaignData(exploration, start=span.start, end=span.end, input_sets=span.input_sets)
    references = campaign.references(start=span.start, end=span.end)
    for (spec, symbol), trial in zip(runs, recorded):
        market, inputs, eligible = campaign.strategy_inputs(4)
        result = run_strategy(market, compile_spec(spec), inputs, eligible, start=span.start, end=span.end,
                              settings=settings, symbol=symbol)
        direct, read_back = measured(result, pooled=symbol is None, settings=settings), gate_input(trial.summary)
        for name in ("daily_returns", "stressed_returns"):
            assert getattr(read_back, name).index.equals(getattr(direct, name).index)
            assert getattr(read_back, name).tolist() == getattr(direct, name).tolist()
        assert (read_back.trade_pnl, read_back.coin_pnl, read_back.pooled) == (direct.trade_pnl, direct.coin_pnl,
                                                                               symbol is None)
        assert {day.date() for day in read_back.entry_days} == {day.astimezone(timezone.utc).date()
                                                               for day in direct.entry_days}
        read_back_batch, direct_batch = [read_back.daily_returns], [direct.daily_returns]
        assert evaluate_gates(read_back, references, 10, read_back_batch, settings=settings) == evaluate_gates(
            direct, references, 10, direct_batch, settings=settings)


class Polled(Exception):
    pass


def runner_service(exploration, tmp_path, *arguments, adapter, seeded_cap_trials=None, changed=None,
                   sleep=lambda seconds: None):
    """The service on the fixture window's snapshot, reading a host tree that installs the checkout's approved host
    artifacts and approves its code version; `changed` edits the tree first."""
    from swarms.trading.approvals import (ApprovedModelConfiguration, Approvals, ModelConfigurations, read_roles)
    from swarms.trading.code_versions import code_version
    from swarms.trading.loop.__main__ import main
    from tests.test_loop_runner import seed_cap_trials

    definition = exploration.manifest.definition
    digest, assigned = read_roles(ROOT / "host" / "roles.toml")
    approved_at = datetime(2026, 10, 21, tzinfo=timezone.utc)
    approved = Approvals(approvals(definition, versions=(definition.code_version, code_version(ROOT))).code_versions,
                         ModelConfigurations(configurations=(ApprovedModelConfiguration(
                             roles_sha256=digest, approved_at=approved_at, roles=assigned),)))
    host = installed_host(tmp_path / "host", definition, approved)
    if changed is not None:
        changed(host)
    ledger = tmp_path / "ledger.sqlite3"
    seeded = local_with_bot(ledger)
    try:
        seeded.bind_window(definition.window_id, DEFINITION_SHA256)
        if seeded_cap_trials is not None:
            seed_cap_trials(seeded, seeded_cap_trials)
    finally:
        seeded.close()
    code = main(["--snapshot", str(exploration.root), "--manifest-sha256", exploration.manifest.sha256,
                 "--window", definition.window_id, "--ledger", "the fixture database", *arguments],
                open_store=lambda conninfo: local_with_bot(ledger), installation=host, adapter=adapter, sleep=sleep,
                restore_marker=tmp_path / "ledger-restored")
    return code, ledger


def test_the_runner_service_runs_the_fixture_window_on_the_deployed_checkout_until_the_window_stops(
        exploration, tmp_path, capsys):
    from swarms.trading.approvals import read_roles
    from swarms.trading.code_versions import code_version
    from swarms.trading.loop.__main__ import deployed_commit
    from swarms.trading.loop.settings import LOOP_SETTINGS

    code, ledger = runner_service(exploration, tmp_path, "--first-provider", "anthropic",
                                  adapter=scripted(draft=FIXTURE_DRAFT, planned=momentum_plan),
                                  seeded_cap_trials=LOOP_SETTINGS.trial_cap - 14)
    assert code == 0 and capsys.readouterr().out == f"{WINDOW_ID} stopped: trial_cap\n"
    store = local_with_bot(ledger)
    try:
        campaign = store.cap_campaigns(WINDOW_ID)[-1]
        assert (campaign.declaration["number"], campaign.declaration["provider"]) == (2, "openai")
        assert campaign.declaration["code_version"] == code_version(ROOT)
        assert campaign.declaration["roles_sha256"] == read_roles(ROOT / "host" / "roles.toml")[0]
        assert campaign.declaration["deployed_commit"] == deployed_commit(ROOT)
        assert campaign.declaration["manifest_sha256"] == exploration.manifest.sha256
        assert store.cap_trial_count(WINDOW_ID) == LOOP_SETTINGS.trial_cap
        assert [message.kind for message in store.operator_messages(WINDOW_ID)][-1] == "window_stopped"
    finally:
        store.close()


def failing(failure):
    from swarms.trading.loop.calls import ScriptedAdapter

    def answer(role, prompt):
        raise failure

    return ScriptedAdapter(answer)


def test_the_runner_service_exits_77_on_broken_credentials_once_the_reseed_alert_is_written(exploration, tmp_path):
    from swarms.trading.loop.calls import BrokenCredentials

    code, ledger = runner_service(exploration, tmp_path, adapter=failing(BrokenCredentials("Please sign in again")))
    store = local_with_bot(ledger)
    try:
        assert code == 77
        assert [(message.kind, message.payload) for message in store.operator_messages(WINDOW_ID)] == [
            ("reseed", {"provider": "openai", "detail": "Please sign in again"})]
    finally:
        store.close()


def test_the_runner_service_asks_failing_calls_again_in_process_and_idles_once_failed_campaigns_pause_the_window(
        exploration, tmp_path):
    from swarms.trading.loop.__main__ import PAUSE_POLL_SECONDS
    from swarms.trading.loop.calls import CallFailed
    from swarms.trading.loop.settings import LOOP_SETTINGS

    waits = []

    def sleep(seconds):
        if seconds == PAUSE_POLL_SECONDS:
            raise Polled
        waits.append(seconds)

    with pytest.raises(Polled):
        runner_service(exploration, tmp_path, adapter=failing(CallFailed("schwarma-ask exited 1: bad gateway")),
                       sleep=sleep)
    store = local_with_bot(tmp_path / "ledger.sqlite3")
    try:
        kinds = [message.kind for message in store.operator_messages(WINDOW_ID)]
        assert kinds.count("call_failures") == 2 and kinds[-1] == "paused"
        assert store.active_pauses(WINDOW_ID) == ["failures"]
        assert len(waits) == 2 * (LOOP_SETTINGS.call_failures_before_end - 1)
    finally:
        store.close()


def test_the_runner_service_exits_78_with_a_stopped_message_when_an_installed_artifact_is_not_the_approved_one(
        exploration, tmp_path, capsys):
    def edited(host):
        wrapper = host.installed["host/schwarma_ask.py"]
        wrapper.write_text(wrapper.read_text() + "\n# hand edit\n")

    adapter = scripted()
    code, ledger = runner_service(exploration, tmp_path, adapter=adapter, changed=edited)
    assert code == 78 and adapter.asked == []
    assert "Stopped on artifact_mismatch, which a restart does not fix" in capsys.readouterr().err
    store = local_with_bot(ledger)
    try:
        (message,) = store.operator_messages(WINDOW_ID)
        assert (message.kind, message.payload["reason"]) == ("stopped", "artifact_mismatch")
        assert "host/schwarma_ask.py" in message.payload["detail"]
    finally:
        store.close()


def test_the_runner_service_refuses_a_snapshot_of_another_window(exploration, tmp_path):
    from swarms.trading.loop.__main__ import main

    with pytest.raises(SystemExit, match="belongs to window fixture-2026, not window-1"):
        main(["--snapshot", str(exploration.root), "--manifest-sha256", exploration.manifest.sha256,
              "--window", "window-1"], open_store=None, restore_marker=tmp_path / "ledger-restored")


def test_the_runner_service_refuses_to_start_on_a_restored_ledger_until_the_journal_reconciles_it(tmp_path, capsys):
    from scripts.restore_ledger import mark
    from swarms.trading.loop.__main__ import STOPPED, main

    def opened(conninfo):
        raise AssertionError("the runner opened the ledger")

    marker = tmp_path / "ledger-restored"
    mark("schwarma_fixture", marker=marker)
    code = main(["--snapshot", str(tmp_path / "no snapshot is read"), "--manifest-sha256", "0" * 64,
                 "--window", WINDOW_ID], open_store=opened, restore_marker=marker)
    assert code == STOPPED == 78
    assert capsys.readouterr().err == (
        f"The ledger was restored, and {marker} stays until every journal line matches it; reconcile it first, as "
        "root: python -m scripts.restore_ledger reconcile --export <the journal chat's result.json>\n")


def test_the_runner_service_runs_the_code_of_the_checkout_it_imports():
    import swarms
    from swarms.trading.loop.__main__ import SOURCE_ROOT

    assert SOURCE_ROOT == ROOT == Path(swarms.__file__).resolve().parents[1]
