"""What the runner checks of the host (5.2, 5.6 step 1): the installed artifacts against the checkout's approved copies,
the window's paper cutoff, the approvals and deployment read afresh at every boundary and before every call, and the
stops a restart could not fix."""
from hashlib import sha256

import pytest

from swarms.trading.approvals import INSTALLED, Deployment, paper_cutoff, paper_cutoff_path
from swarms.trading.code_versions import HOST_ARTIFACTS
from swarms.trading.loop.calls import ScriptedAdapter
from swarms.trading.loop.runner import RunnerRefused, Stopped
from tests.checkouts import ROOT
from tests.journal_bot import local_with_bot
from tests.loop_harness import (CODE_VERSION, DEFINITION_SHA256, ROLES_SHA256, WINDOW_ID, Crash, CrashingStore,
                                ScriptedInstallation, approvals, fast_directory, installed_host, runner, scripted,
                                synthetic_definition)

NEWER_CODE_VERSION, NEWER_ROLES = "d" * 64, "e" * 64
CHECKED_BY_INSTALL_HOST = {"host/sudoers", "host/pg_hba.conf", "host/pg_ident.conf", "host/postgresql.conf",
                           "host/ledger-roles.sql", "host/ledger-grants.sql"}


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture
def directory(tmp_path):
    with fast_directory(tmp_path) as found:
        yield found


@pytest.fixture
def store(directory):
    opened = local_with_bot(directory / "ledger.sqlite3")
    yield opened
    opened.close()


def stopped(store):
    return [message.payload for message in store.operator_messages(WINDOW_ID) if message.kind == "stopped"]


def test_the_runner_compares_every_host_artifact_it_can_read_and_leaves_the_rest_to_install_host():
    assert set(INSTALLED) | CHECKED_BY_INSTALL_HOST == set(HOST_ARTIFACTS)
    assert not set(INSTALLED) & CHECKED_BY_INSTALL_HOST
    assert {str(path) for path in INSTALLED.values()} == {
        "/usr/local/bin/schwarma-ask", "/usr/local/bin/schwarma-verify", "/usr/local/lib/schwarma/paper_server.py",
        "/etc/schwarma/cli-pins.toml", "/etc/schwarma/codex-models.json", "/etc/schwarma/schemas/drafter.json",
        "/etc/schwarma/schemas/planner.json", "/etc/schwarma/schemas/reporter.json"}


def test_an_installed_artifact_or_paper_cutoff_other_than_the_approved_one_is_named(tmp_path):
    definition = synthetic_definition()
    host = installed_host(tmp_path, definition)
    assert host.mismatches(definition) == []
    wrapper = host.installed["host/schwarma_ask.py"]
    wrapper.write_text(wrapper.read_text() + "\n# hand edit\n")
    host.installed["host/codex-models.json"].unlink()
    paper_cutoff_path(WINDOW_ID, host.windows).write_text(paper_cutoff(synthetic_definition(
        holdout_start="2026-01-01T00:00:00Z", cutoff="2027-01-01T00:00:00Z")))
    assert host.mismatches(definition) == [
        f"{host.installed['host/codex-models.json']} is unreadable: No such file or directory",
        f"{wrapper} differs from the checkout's host/schwarma_ask.py",
        f"{paper_cutoff_path(WINDOW_ID, host.windows)} differs from the paper cutoff of {WINDOW_ID}"]


def test_the_approvals_are_read_from_the_trusted_files_and_the_deployment_from_the_imported_checkout(tmp_path):
    definition = synthetic_definition()
    host = installed_host(tmp_path, definition)
    assert host.approvals() == approvals(definition)
    assert host.deployment() == Deployment.current(ROOT, host.roles)
    assert host.deployment().model_configuration == sha256((tmp_path / "roles.toml").read_bytes()).hexdigest()
    host.code_versions.chmod(0o664)
    with pytest.raises(RunnerRefused, match="writable by nobody else"):
        host.approvals()


def test_a_newer_approved_version_and_model_configuration_are_taken_up_at_the_next_boundary_without_a_restart(store):
    host = ScriptedInstallation(approvals(synthetic_definition()), Deployment(CODE_VERSION, ROLES_SHA256))
    looped = runner(store, installation=host)
    assert looped.run_campaign().reason == "budget"
    host.approved = approvals(synthetic_definition(), versions=(CODE_VERSION, NEWER_CODE_VERSION),
                              configurations=(ROLES_SHA256, NEWER_ROLES))
    host.deployed = Deployment(NEWER_CODE_VERSION, NEWER_ROLES)
    assert looped.run_campaign().reason == "budget"
    first, second = store.cap_campaigns(WINDOW_ID)
    assert [(campaign.declaration["code_version"], campaign.declaration["roles_sha256"]) for campaign in
            (first, second)] == [(CODE_VERSION, ROLES_SHA256), (NEWER_CODE_VERSION, NEWER_ROLES)]
    assert {record.caller.code_version for record in store.calls(WINDOW_ID, 2)} == {NEWER_CODE_VERSION}


def test_a_roles_toml_swapped_under_a_running_campaign_stops_the_runner_before_its_next_call(store):
    host = ScriptedInstallation(approvals(synthetic_definition()), Deployment(CODE_VERSION, ROLES_SHA256))
    answers = scripted()

    def swapped_while_planning(role, prompt):
        if role.endswith("planner"):
            host.deployed = Deployment(CODE_VERSION, NEWER_ROLES)
        return answers.script(role, prompt)

    adapter = ScriptedAdapter(swapped_while_planning)
    with pytest.raises(Stopped, match="artifact_mismatch") as raised:
        runner(store, adapter=adapter, installation=host).run_campaign()
    assert [role for role, _ in adapter.asked] == ["openai.drafter", "openai.planner"]
    assert NEWER_ROLES in raised.value.detail and ROLES_SHA256 in raised.value.detail
    assert stopped(store) == [{"reason": "artifact_mismatch", "detail": raised.value.detail}]
    assert {record.outcome for record in store.calls(WINDOW_ID, 1)} == {"answered"}


def test_an_installed_artifact_that_changes_stops_the_runner_at_start_at_a_boundary_and_before_a_call(store):
    host = ScriptedInstallation(approvals(synthetic_definition()), Deployment(CODE_VERSION, ROLES_SHA256))
    problem = "/usr/local/bin/schwarma-ask differs from the checkout's host/schwarma_ask.py"
    host.problems = [problem]
    with pytest.raises(Stopped, match="artifact_mismatch"):
        runner(store, installation=host).run_campaign()
    host.problems = []
    looped = runner(store, installation=host)
    assert looped.run_campaign().reason == "budget"
    host.problems = [problem]
    adapter = scripted()
    looped.calls.adapter = adapter
    with pytest.raises(Stopped, match="artifact_mismatch"):
        looped.run_campaign()
    assert adapter.asked == [] and len(store.cap_campaigns(WINDOW_ID)) == 1
    answers = scripted()

    def changed_while_drafting(role, prompt):
        host.problems = [problem]
        return answers.script(role, prompt)

    host.problems = []
    adapter = ScriptedAdapter(changed_while_drafting)
    with pytest.raises(Stopped, match="artifact_mismatch"):
        runner(store, adapter=adapter, installation=host).run_campaign()
    assert [role for role, _ in adapter.asked] == ["anthropic.drafter"]
    assert [payload["detail"] for payload in stopped(store)] == [problem] * 3


def test_a_resumed_campaign_on_another_snapshot_stops_the_runner_instead_of_mixing_two_data_versions(store):
    crashing = CrashingStore(store, after=7)
    with pytest.raises(Crash):
        runner(crashing).run_campaign()
    assert crashing.crashed_after == "declare_batch"
    adapter = scripted()
    with pytest.raises(Stopped, match="manifest_mismatch: campaign 1 ran on snapshot a{64}, not f{64}"):
        runner(store, adapter=adapter, manifest_sha256="f" * 64).run_campaign()
    assert adapter.asked == [] and {trial.status for trial in store.campaign_trials(
        store.cap_campaigns(WINDOW_ID)[0].id)} == {None}
    assert [payload["reason"] for payload in stopped(store)] == ["manifest_mismatch"]


def test_a_snapshot_whose_definition_is_not_the_one_the_window_froze_stops_the_runner_at_start(store):
    adapter = scripted()
    refrozen = synthetic_definition(currency_per_capital_unit=50_000.0)
    with pytest.raises(Stopped, match="manifest_mismatch: the snapshot carries definition"):
        runner(store, adapter=adapter, definition=refrozen, approved=approvals(synthetic_definition())).run_campaign()
    assert adapter.asked == [] and store.cap_campaigns(WINDOW_ID) == []


def test_a_ledger_database_that_does_not_serve_the_window_stops_the_runner_before_it_declares_anything(store):
    store.bind_window(WINDOW_ID, "8" * 64)
    adapter = scripted()
    with pytest.raises(Stopped, match=f"database_window: This ledger serves {WINDOW_ID} with definition 8{{64}}, "
                                      f"not {DEFINITION_SHA256}"):
        runner(store, adapter=adapter).run_campaign()
    assert adapter.asked == [] and store.cap_campaigns(WINDOW_ID) == []
    assert [payload["reason"] for payload in stopped(store)] == ["database_window"]
