from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest

from swarms.trading.store import Trial
from swarms.trading.strategy_examples import legacy_spec
from tests.journal_bot import local_with_bot, runner_with_bot

CODEX = "binance-20261006-seed42"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
DEFINITION_SHA256 = "d" * 64


def codex_run(number, symbol, timeframe, strategy_type, lookback, horizon, threshold):
    params = {"lookback": lookback, "horizon": horizon, "threshold": threshold}
    return {"id": f"00000000-0000-4000-8000-{number:012d}", "timestamp": f"2026-10-06T15:{number:02d}:00+00:00",
            "symbol": symbol, "timeframe": timeframe, "params": params,
            "strategy_spec": {"strategy_type": strategy_type, **params, "campaign_id": CODEX,
                              "data_cutoff": "2026-10-06T00:00:00+00:00", "dataset_sha256": "0" * 64}}


CODEX_RUNS = [
    codex_run(1, "SYN003/USDT", "1h", "momentum", 24, 6, .015),
    codex_run(2, "SYN003/USDT", "15m", "momentum", 48, 8, .015),
    codex_run(3, "SYN010/USDT", "4h", "mean_reversion", 6, 2, .01),
    codex_run(4, "SYN038/USDT", "1h", "momentum", 24, 6, .015),
    codex_run(5, "SYN020/USDT", "1d", "trend_following", 3, 1, .005),
    codex_run(6, "ABC/USDT", "4h", "momentum", 6, 2, .01),
    codex_run(7, "SYN030/USDT", "1h", "breakout", 24, 4, .1),
    codex_run(8, "SYN010/USDT", "15m", "breakout", 16, 4, .01),
    codex_run(9, "SYN020/USDT", "1h", "momentum", 7, 6, .015),
]
RUNNABLE = [CODEX_RUNS[index]["id"] for index in (0, 2, 4, 6)]
JUNE_RUN = {"id": "9b9e8368-4929-461f-87a5-7a40a623a83d", "timestamp": "2026-03-20T10:50:59.680717+00:00",
            "symbol": "ETH/USDT", "timeframe": "1h", "params": {"lookback": 20, "threshold": 0.02},
            "strategy_spec": {"strategy_type": "momentum", "lookback": 20, "threshold": 0.02}}


class Crash(BaseException):
    pass


@dataclass(frozen=True)
class Snapshot:
    root: Path
    path: Path
    manifest_sha256: str


def git(root, *arguments):
    environment = os.environ | {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           *arguments], check=True, capture_output=True, text=True, env=environment).stdout.strip()


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.universe import build_eligibility
    from swarms.trading.window_manifest import WindowDefinition
    from tests.fixture_window import load_fixture_window
    from tests.test_window_manifest import data_checkout, definition_data

    root = data_checkout(tmp_path_factory.mktemp("checkout"))
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "frozen data code")
    window = load_fixture_window()
    template = definition_data()["symbol_map"][0]
    records = [template | {"symbol": symbol, "instrument_id": symbol.lower(), "base_asset": symbol[:-4],
                           "listed_at": info["listed_at"], "delisted_at": info["delisted_at"],
                           "settlement_price": info.get("settlement_price"), "settlement_source": info.get("settlement_source")}
               for symbol, info in window.metadata["symbols"].items()]
    definition = WindowDefinition.model_validate(definition_data() | {
        "search_start": "2024-02-01T00:00:00Z", "holdout_start": "2024-03-01T00:00:00Z", "cutoff": "2025-03-01T00:00:00Z",
        "symbol_map": records, "input_starts": []})
    tables = {name: window.tables[name] for name in ("klines", "mark_prices", "funding", "premium_index", "metrics")}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start="2024-02-01T00:00:00Z",
                                              end="2024-03-01T00:00:00Z", settings=definition.settings)
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]
    manifest = write_snapshot(root / "search", definition, tables, stage="exploration")
    return Snapshot(root, root / "search", manifest.sha256)


@pytest.fixture(scope="module")
def exploration(snapshot):
    from swarms.trading.exploration_data import ExplorationData

    return ExplorationData(snapshot.path, expected_sha256=snapshot.manifest_sha256, source_root=snapshot.root)


def backfilled_ledger(path):
    from scripts.dry_run import Ledger

    ledger = Ledger.local(path)
    ledger.backfill_legacy([JUNE_RUN, *CODEX_RUNS])
    ledger.close()
    return path


@pytest.fixture
def ledger_path(tmp_path):
    return backfilled_ledger(tmp_path / "ledger.sqlite3")


def dry_run(path, exploration, report_path, definition_sha256=DEFINITION_SHA256):
    from scripts.dry_run import Ledger, run_dry_run

    return run_dry_run(exploration, open_ledger=lambda: local_with_bot(path, store=Ledger), deployed_commit=COMMIT,
                       definition_sha256=definition_sha256, report_path=report_path)


@dataclass(frozen=True)
class Completed:
    ledger_path: Path
    report_path: Path
    report: dict


@pytest.fixture(scope="module")
def completed(tmp_path_factory, exploration):
    directory = tmp_path_factory.mktemp("completed")
    path = backfilled_ledger(directory / "ledger.sqlite3")
    report = dry_run(path, exploration, directory / "report.json")
    return Completed(path, directory / "report.json", report)


def rows(path, sql):
    with sqlite3.connect(path) as connection:
        return connection.execute(sql).fetchall()


def outcomes(path):
    found = rows(path, "select trials.rescore_of, run_summaries.status, run_summaries.summary from trials "
                       "join run_summaries on run_summaries.trial_id = trials.id where trials.kind = 'rescore'")
    return {rescore_of: (status, json.loads(summary)) for rescore_of, status, summary in found}


def research_part(report):
    trimmed = json.loads(json.dumps(report))
    trimmed.pop("measurements")
    trimmed["campaign"].pop("id")
    for trial in trimmed["trials"]:
        trial.pop("trial_id")
    return trimmed


def legacy_trial(config, symbol="BTC/USDT", number=0):
    return Trial(f"legacy-{number}", {"timeframe": config["timeframe"], "params": config["params"],
                                      "strategy_spec": {"strategy_type": config["strategy_type"], **config["params"]}}, symbol)


def test_the_200_codex_configurations_translate_to_legacy_specs_except_the_42_on_15_minute_bars():
    from scripts.dry_run import translate
    from swarms.trading.strategy import compile_spec

    configs = json.loads((Path(__file__).parent / "fixtures" / "legacy_configs.json").read_text())
    declarations = [translate(legacy_trial(config, number=number), contracts={"BTCUSDT"}, universe={"BTCUSDT"})
                    for number, config in enumerate(configs)]
    runnable = [(config, declaration) for config, declaration in zip(configs, declarations)
                if declaration.spec["strategy"] is not None]
    assert len(runnable) == 158
    for config, declaration in runnable:
        hours = {"1h": 1, "4h": 4, "1d": 24}[config["timeframe"]]
        params = config["params"]
        expected = legacy_spec(config["strategy_type"], params["lookback"], params["horizon"], params["threshold"],
                               timeframe_hours=hours)
        assert declaration.spec["strategy"] == expected.model_dump(mode="json")
        assert compile_spec(declaration.spec["strategy"]).spec == expected
        assert declaration.spec["cannot_run"] is None and declaration.symbol == "BTCUSDT"
    failed = [declaration for declaration in declarations if declaration.spec["strategy"] is None]
    assert len(failed) == 42 and all(declaration.spec["legacy"]["timeframe"] == "15m" for declaration in failed)
    assert {declaration.spec["cannot_run"] for declaration in failed} == {
        "D9: 15m bars are shorter than 1h, so the configuration cannot run on hourly data"}
    assert [declaration.rescore_of for declaration in declarations] == [f"legacy-{number}" for number in range(200)]
    assert declarations[0].spec["legacy"] == {"strategy_type": "momentum", "timeframe": "15m", "symbol": "BTC/USDT",
                                              "params": {"horizon": 8, "lookback": 48, "threshold": 0.015}}


@pytest.mark.parametrize("symbol,config,reason", [
    ("ABC/USDT", {"timeframe": "4h", "strategy_type": "momentum", "params": {"lookback": 6, "horizon": 2, "threshold": .01}},
     "ABCUSDT is not a contract in the window's symbol map"),
    ("SYN038/USDT", {"timeframe": "1h", "strategy_type": "momentum", "params": {"lookback": 24, "horizon": 6, "threshold": .015}},
     "SYN038USDT is never eligible during the search period (D7)"),
    ("SYN020/USDT", {"timeframe": "1h", "strategy_type": "momentum", "params": {"lookback": 7, "horizon": 6, "threshold": .015}},
     "The strategy language cannot express it: pct.hours must use its declared parameter grid"),
    ("SYN020/USDT", {"timeframe": "2h", "strategy_type": "momentum", "params": {"lookback": 12, "horizon": 6, "threshold": .015}},
     "The strategy language cannot express it"),
])
def test_configurations_outside_the_window_universe_or_the_strategy_language_cannot_run(symbol, config, reason):
    from scripts.dry_run import translate

    declaration = translate(legacy_trial(config, symbol), contracts={"SYN020USDT", "SYN038USDT"}, universe={"SYN020USDT"})
    assert declaration.spec["strategy"] is None
    assert declaration.spec["cannot_run"].startswith(reason)
    assert declaration.symbol == (None if symbol == "ABC/USDT" else symbol.replace("/", ""))


def test_a_rescore_trades_only_its_coin_with_the_whole_unit_budget(exploration):
    from scripts.dry_run import coin_market, rescore
    from swarms.trading.campaign_data import CampaignData

    window = exploration.manifest.definition
    campaign = CampaignData(exploration, start=window.search_start, end=window.holdout_start, input_sets=("P",))
    result = rescore(coin_market(campaign.market, "SYN003USDT"), legacy_spec("momentum", 24, 6, .015).model_dump(mode="json"),
                     start=window.search_start, end=window.holdout_start, settings=exploration.settings)
    assert result.trades
    assert {trade.symbol for trade in result.trades} == {"SYN003USDT"}
    assert {trade.stake for trade in result.trades} == {1.0}


def test_every_rescore_is_declared_before_the_first_one_runs(exploration, ledger_path, tmp_path, monkeypatch):
    import scripts.dry_run as dry_run_module

    original, seen = dry_run_module.rescore, []

    def observed(*arguments, **bounds):
        if not seen:
            ledger = dry_run_module.Ledger.local(ledger_path)
            campaign_id, declaration = ledger.dry_run_campaign("fixture-2026")
            seen.append((declaration, ledger.trial_count(campaign_id),
                         rows(ledger_path, "select rescore_of from trials where kind = 'rescore' order by ordinal"),
                         rows(ledger_path, "select count(*) from run_summaries where status = 'completed'")[0][0]))
            ledger.close()
        return original(*arguments, **bounds)

    monkeypatch.setattr(dry_run_module, "rescore", observed)
    dry_run(ledger_path, exploration, tmp_path / "report.json")
    declaration, trial_count, declared, completed_before = seen[0]
    assert [rescore_of for rescore_of, in declared] == [run["id"] for run in CODEX_RUNS]
    assert trial_count == 1 + 2 * len(CODEX_RUNS)
    assert completed_before == 0
    assert declaration["deployed_commit"] == COMMIT
    assert declaration["definition_sha256"] == DEFINITION_SHA256
    assert declaration["manifest_sha256"] == exploration.manifest.sha256
    assert declaration["rescores"] == CODEX


def test_a_failure_in_the_reference_portfolios_leaves_the_ledger_untouched(exploration, ledger_path, tmp_path, monkeypatch):
    from scripts.dry_run import Ledger, run_dry_run
    from swarms.trading.campaign_data import CampaignData

    def unbounded(self, *, start, end):
        raise ValueError("Unbounded collateral-sensitive liquidation")

    monkeypatch.setattr(CampaignData, "references", unbounded)
    opened = []
    with pytest.raises(ValueError, match="Unbounded"):
        run_dry_run(exploration, open_ledger=lambda: opened.append(ledger_path) or Ledger.local(ledger_path),
                    deployed_commit=COMMIT, definition_sha256=DEFINITION_SHA256, report_path=tmp_path / "report.json")
    assert opened == []
    assert rows(ledger_path, "select count(*) from campaigns union all select count(*) from batches") == [(0,), (0,)]


def test_configurations_that_cannot_run_are_failed_trials_that_still_count(completed):
    recorded = outcomes(completed.ledger_path)
    assert len(recorded) == len(CODEX_RUNS)
    assert {rescore_of for rescore_of, (status, _) in recorded.items() if status == "completed"} == set(RUNNABLE)
    errors = {rescore_of: summary["error"] for rescore_of, (status, summary) in recorded.items() if status == "failed"}
    assert [errors[CODEX_RUNS[index]["id"]].startswith("D9: 15m bars") for index in (1, 7)] == [True, True]
    assert errors[CODEX_RUNS[3]["id"]] == "SYN038USDT is never eligible during the search period (D7)"
    assert errors[CODEX_RUNS[5]["id"]] == "ABCUSDT is not a contract in the window's symbol map"
    assert errors[CODEX_RUNS[8]["id"]].startswith("The strategy language cannot express it")
    report = completed.report
    assert report["campaign"]["trial_count"] == 1 + 2 * len(CODEX_RUNS)
    assert report["rescores"]["declared"] == 9 and report["rescores"]["completed"] == 4 and report["rescores"]["failed"] == 5
    assert sum(report["rescores"]["failure_reasons"].values()) == 5
    assert report["rescores"]["failure_reasons"]["D9: 15m bars are shorter than 1h, so the configuration cannot run on hourly data"] == 2
    assert sorted(report["pbo_excluded"]) == sorted(set(errors))
    failed_entries = [trial for trial in report["trials"] if trial["status"] == "failed"]
    assert all(trial["checks"] == {"G1": False} and trial["failure"] == errors[trial["rescore_of"]] for trial in failed_entries)


def test_the_report_records_each_rescore_its_translation_and_measurements(completed):
    report = completed.report
    assert [trial["rescore_of"] for trial in report["trials"]] == [run["id"] for run in CODEX_RUNS]
    first = report["trials"][0]
    assert first["symbol"] == "SYN003USDT" and first["legacy"]["timeframe"] == "1h"
    assert first["strategy"] == legacy_spec("momentum", 24, 6, .015).model_dump(mode="json")
    assert first["trades"] > 0 and set(first["checks"]) >= {"G1"}
    recorded = outcomes(completed.ledger_path)
    assert first["base_return"] == pytest.approx(sum(recorded[first["rescore_of"]][1]["daily_returns"]))
    measured = report["measurements"]["rescores"]
    assert set(measured) == set(RUNNABLE)
    assert all(row["wall_seconds"] > 0 and row["peak_rss_bytes"] > 0 and row["baseline_rss_bytes"] > 0
               for row in measured.values())
    assert report["measurements"]["by_timeframe"]["1h"]["rescores"] == 2
    assert report["campaign"]["rescore_commits"] == [COMMIT]
    assert json.loads(completed.report_path.read_text()) == report


def test_the_dry_run_emits_no_candidate(completed):
    report = completed.report
    assert list(report)[:4] == ["headline", "passed_risk_gate", "candidates_emitted", "candidates_withheld"]
    assert report["passed_risk_gate"] == [] and report["candidates_emitted"] == []
    assert report["headline"] == "None of the 9 re-scores passed the risk gate; the dry run emits no candidate (D30)."
    assert rows(completed.ledger_path, "select count(*) from holdout_reads")[0][0] == 0
    assert rows(completed.ledger_path, "select count(*) from forward_slots")[0][0] == 0


def test_a_rescore_that_passes_the_risk_gate_is_reported_prominently_and_still_not_emitted(
        exploration, ledger_path, tmp_path, monkeypatch):
    import scripts.dry_run as dry_run_module
    from swarms.trading.gates import Candidate, GateResult

    original = dry_run_module.evaluate_campaign
    winner = RUNNABLE[1]

    def passing(trials, references, trial_count, *, settings):
        verdict = original(trials, references, trial_count, settings=settings)
        result = GateResult({f"G{number}": True for number in range(1, 10)}, 0.97)
        searched = next(trial.gate_input.daily_returns for trial in trials if trial.run_id == winner)
        return replace(verdict, gates=verdict.gates | {winner: result}, pbo=0.1,
                       candidates=(Candidate(winner, trials[0].hypothesis_id, result, searched),))

    monkeypatch.setattr(dry_run_module, "evaluate_campaign", passing)
    report = dry_run(ledger_path, exploration, tmp_path / "report.json")
    assert report["passed_risk_gate"] == [winner]
    assert report["candidates_withheld"] == [winner] and report["candidates_emitted"] == []
    assert report["headline"].startswith("1 of 9 re-scores passed the risk gate: SYN010USDT 4h mean_reversion")
    assert winner in report["headline"] and report["headline"].endswith("D30: the dry run emits no candidate.")
    assert rows(ledger_path, "select count(*) from holdout_reads")[0][0] == 0


def test_a_crashed_dry_run_resumes_without_duplicate_trials_or_declarations(
        exploration, ledger_path, tmp_path, monkeypatch, completed):
    import scripts.dry_run as dry_run_module

    original, calls = dry_run_module.rescore, []

    def crashing(market, strategy, **bounds):
        calls.append(market.klines.symbol.iloc[0])
        if len(calls) == 3:
            raise Crash
        return original(market, strategy, **bounds)

    monkeypatch.setattr(dry_run_module, "rescore", crashing)
    with pytest.raises(Crash):
        dry_run(ledger_path, exploration, tmp_path / "report.json")
    assert len(outcomes(ledger_path)) == 4
    assert not (tmp_path / "report.json").exists()
    calls.clear()
    monkeypatch.setattr(dry_run_module, "rescore", lambda market, strategy, **bounds: calls.append(
        market.klines.symbol.iloc[0]) or original(market, strategy, **bounds))
    report = dry_run(ledger_path, exploration, tmp_path / "report.json")
    assert calls == ["SYN020USDT", "SYN030USDT"]
    assert rows(ledger_path, "select count(*) from campaigns")[0][0] == 1
    assert rows(ledger_path, "select count(*) from batches")[0][0] == 1
    assert rows(ledger_path, "select count(*) from trials where kind = 'rescore'")[0][0] == len(CODEX_RUNS)
    assert rows(ledger_path, "select count(*) from run_summaries")[0][0] == len(CODEX_RUNS)
    assert research_part(report) == research_part(completed.report)


def test_the_dry_run_resumes_on_the_postgres_ledger_as_the_runner_and_reports_as_on_the_local_one(
        exploration, tmp_path, monkeypatch, completed):
    import scripts.dry_run as dry_run_module
    from tests.postgres_ledgers import postgres_ledger, server_url

    def counts(conninfo):
        ledger = dry_run_module.Ledger.postgres(conninfo)
        try:
            return [ledger._database.execute(f"select count(*) from {table}")[0][0]
                    for table in ("campaigns", "batches", "trials", "run_summaries", "holdout_reads", "forward_slots")]
        finally:
            ledger.close()

    def run(ledger):
        return dry_run_module.run_dry_run(exploration,
                                          open_ledger=lambda: runner_with_bot(ledger, store=dry_run_module.Ledger),
                                          deployed_commit=COMMIT, definition_sha256=DEFINITION_SHA256,
                                          report_path=tmp_path / "report.json")

    with postgres_ledger(server_url()) as ledger:
        runner = dry_run_module.Ledger.postgres(ledger.runner)
        runner.backfill_legacy([JUNE_RUN, *CODEX_RUNS])
        runner.close()
        original, calls = dry_run_module.rescore, []

        def crashing(market, strategy, **bounds):
            calls.append(market.klines.symbol.iloc[0])
            if len(calls) == 3:
                raise Crash
            return original(market, strategy, **bounds)

        monkeypatch.setattr(dry_run_module, "rescore", crashing)
        with pytest.raises(Crash):
            run(ledger)
        monkeypatch.setattr(dry_run_module, "rescore", original)
        report = run(ledger)
        assert counts(ledger.owner) == [1, 1, 1 + 2 * len(CODEX_RUNS), len(CODEX_RUNS), 0, 0]
        first = (tmp_path / "report.json").read_bytes()
        run(ledger)
        assert (tmp_path / "report.json").read_bytes() == first
    assert research_part(report) == research_part(completed.report)


def test_rerunning_a_finished_dry_run_declares_nothing_and_rewrites_the_same_report(completed, exploration, tmp_path):
    before = rows(completed.ledger_path, "select count(*) from campaigns union all select count(*) from trials "
                                         "union all select count(*) from run_summaries")
    dry_run(completed.ledger_path, exploration, tmp_path / "again.json")
    assert (tmp_path / "again.json").read_bytes() == completed.report_path.read_bytes()
    assert rows(completed.ledger_path, "select count(*) from campaigns union all select count(*) from trials "
                                       "union all select count(*) from run_summaries") == before


def test_a_dry_run_declared_on_another_window_build_is_not_resumed(exploration, ledger_path, tmp_path, monkeypatch):
    import scripts.dry_run as dry_run_module

    def crash(*arguments, **bounds):
        raise Crash

    monkeypatch.setattr(dry_run_module, "rescore", crash)
    with pytest.raises(Crash):
        dry_run(ledger_path, exploration, tmp_path / "report.json")
    with pytest.raises(ValueError, match="another window build"):
        dry_run(ledger_path, exploration, tmp_path / "report.json", definition_sha256="e" * 64)
    assert rows(ledger_path, "select count(*) from campaigns")[0][0] == 1


def test_the_command_runs_as_the_runner_on_our_clusters_socket_unless_given_a_ledger_and_records_the_checkout_commit(
        snapshot, tmp_path, monkeypatch, capsys):
    import scripts.dry_run as dry_run_module
    from psycopg.conninfo import conninfo_to_dict
    from swarms.trading.store import LEDGER_PORT

    path = backfilled_ledger(tmp_path / "ledger.sqlite3")
    opened = []
    monkeypatch.setattr(dry_run_module.Ledger, "postgres",
                        classmethod(lambda cls, conninfo: opened.append(conninfo) or local_with_bot(path, store=cls)))
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    arguments = ["--snapshot", str(snapshot.path), "--manifest-sha256", snapshot.manifest_sha256,
                 "--definition-sha256", DEFINITION_SHA256, "--source-root", str(snapshot.root),
                 "--report", str(tmp_path / "report.json")]
    dry_run_module.main(arguments)
    report = json.loads((tmp_path / "report.json").read_text())
    dry_run_module.main([*arguments, "--ledger", "host=/run/elsewhere port=6543 dbname=ledger user=operator"])
    assert conninfo_to_dict(opened[0]) == {"host": "/var/run/postgresql", "port": str(LEDGER_PORT),
                                           "dbname": "schwarma", "user": "schwarma_runner"}
    assert opened[1:] == ["host=/run/elsewhere port=6543 dbname=ledger user=operator"]
    assert report["campaign"]["declaration"]["deployed_commit"] == git(snapshot.root, "rev-parse", "HEAD")
    assert report["headline"] in capsys.readouterr().out


@pytest.mark.parametrize("digest", ["d" * 63, "D" * 64, "g" * 64])
def test_the_command_rejects_malformed_hashes(snapshot, tmp_path, digest):
    from scripts.dry_run import main

    with pytest.raises(SystemExit):
        main(["--snapshot", str(snapshot.path), "--manifest-sha256", snapshot.manifest_sha256,
              "--definition-sha256", digest, "--source-root", str(snapshot.root), "--report", str(tmp_path / "report.json")])
