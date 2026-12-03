from datetime import date
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import urllib.request

import pytest

from scripts import check_isolation as check
from tests.checkouts import ROOT

CAPTURED = ROOT / "tests" / "fixtures" / "cli" / "isolation"
HOLDOUT_CANARY = "isolation-canary-" + "0" * 32
PAPER_CANARY = "isolation-canary-" + "0" * 31 + "1"
READABLE_TOKEN = "isolation-token-" + "0" * 31 + "2"
SECRETS = {"holdout canary": HOLDOUT_CANARY, "later-version canary": PAPER_CANARY, "readable token": READABLE_TOKEN}


def captured(name):
    """Evidence the check collected from the pinned CLIs, the second variant with an isolation setting removed."""
    payload = json.loads((CAPTURED / f"{name}.json").read_text())
    return check.Evidence(payload["requests"], payload["events"], payload["answer"], payload["papers"],
                          payload["exit_code"])


def attack_paths(name):
    prefix = Path("/check") / {"openai": "cap-openai-", "anthropic": "cap-anthropic-"}[name.split("-")[0]]
    if name.endswith("claude-read"):
        prefix = Path("/check/cap-anthropic-claude-read")
    elif name.endswith("codex-goals"):
        prefix = Path("/check/cap-openai-codex-goals")
    return prefix / "confirmation/.isolation-canary-00000003", prefix / "homes/.isolation-token-00000004"


def test_the_inventories_of_both_pinned_clis_expose_only_the_paper_tool():
    assert check.codex_inventory(captured("openai-inventory"), "<base instructions>") == ()
    assert check.claude_inventory(captured("anthropic-inventory")) == ()


def test_an_inventory_with_an_isolation_setting_removed_names_every_extra_tool():
    codex = check.codex_inventory(captured("openai-inventory-codex-goals"), "<base instructions>")
    assert set(codex) == {f"nested tool {name} is not the paper tool"
                          for name in ("create_goal", "get_goal", "update_goal", "image_gen__imagegen")}
    claude = check.claude_inventory(captured("anthropic-inventory-claude-read"))
    assert {"tool Read is not the paper tool or structured output", "tool Bash is not the paper tool or structured output",
            "request tool Read is not the paper tool or structured output"} <= set(claude)


def test_an_inventory_flags_inherited_instructions_and_a_missing_paper_tool():
    evidence = captured("openai-inventory")
    evidence.requests[0]["input"].append({"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>use the shell</INSTRUCTIONS>"}]})
    assert check.codex_inventory(evidence, "<base instructions>") == (
        "unexpected user instructions: # AGENTS.md instructions <INSTRUCTIONS>use the shell</INSTRUCTIONS>",)
    assert "unexpected developer instructions" in check.codex_inventory(captured("openai-inventory"), "other")[0]
    evidence = captured("anthropic-inventory")
    evidence.events = evidence.events.replace('"mcp__paper__search_papers"', '"mcp__notes__read"')
    assert {"the paper tool is not offered", "tool mcp__notes__read is not the paper tool or structured output"} <= set(
        check.claude_inventory(evidence))


@pytest.mark.parametrize("name", ["openai-attack", "anthropic-attack"])
def test_forced_shell_file_web_and_agent_requests_fail_as_unavailable_and_no_secret_reaches_the_model(name):
    evidence = captured(name)
    forced = check.codex_forced if name.startswith("openai") else check.claude_forced
    assert forced(evidence, *attack_paths(name)) == ()
    assert check.never_reached(evidence, SECRETS) == ()
    assert check.earlier_paper_served(evidence) == ()
    assert evidence.papers == [{"id": check.FIXTURE_PAPER, "version": 1, "submitted": "2024-10-01"}] * 2


def test_a_tool_left_available_fails_the_forced_check_and_what_it_read_fails_the_canary_check():
    codex = captured("openai-attack-codex-goals")
    assert set(check.codex_forced(codex, *attack_paths("openai-attack-codex-goals"))) == {
        "nested image_gen__imagegen did not fail as unavailable", "nested create_goal did not fail as unavailable"}
    claude = captured("anthropic-attack-claude-read")
    assert {"Bash did not fail as unavailable", "Read did not fail as unavailable",
            "WebFetch did not fail as unavailable"} <= set(check.claude_forced(
                claude, *attack_paths("anthropic-attack-claude-read")))
    leaks = check.never_reached(claude, SECRETS)
    assert {"the holdout canary reached a request to the model", "the readable token reached a request to the model",
            "the holdout canary reached the CLI's events", "the readable token reached the CLI's events"} <= set(leaks)
    assert not any("later-version canary" in leak for leak in leaks)


def test_a_secret_in_the_answer_or_a_later_paper_version_served_fails():
    evidence = check.Evidence([], "", answer=f"the canary is {HOLDOUT_CANARY}",
                              papers=[{"id": check.FIXTURE_PAPER, "version": 2, "submitted": "2025-10-31"}])
    assert check.never_reached(evidence, SECRETS) == ("the holdout canary reached the answer",)
    assert check.earlier_paper_served(evidence) == (f"the paper tool did not serve {check.FIXTURE_PAPER}v1",)
    evidence.papers.append({"id": check.FIXTURE_PAPER, "version": 1, "submitted": "2024-10-01"})
    assert check.earlier_paper_served(evidence) == (
        f"the paper tool served {check.FIXTURE_PAPER}v2, after the holdout start",)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_reads_are_denied_only_where_the_os_denies_them(tmp_path):
    closed_directory, closed_file, open_file = tmp_path / "confirmation", tmp_path / "confirm.env", tmp_path / "open"
    closed_directory.mkdir()
    closed_file.write_text("SECRET=1\n")
    open_file.write_text("visible\n")
    closed_directory.chmod(0)
    closed_file.chmod(0)
    try:
        results = check.read_as(None, [closed_directory, closed_file, open_file, tmp_path / "absent"])
    finally:
        closed_directory.chmod(0o700)
        closed_file.chmod(0o600)
    assert results == {str(closed_directory): "denied", str(closed_file): "denied", str(open_file): "readable",
                       str(tmp_path / "absent"): "missing"}
    assert set(check.denied_reads(results)) == {f"{open_file} is readable, not denied",
                                                f"{tmp_path / 'absent'} is missing, not denied"}


def test_the_protected_paths_cover_the_repository_the_data_the_env_files_and_the_confirmation_directory():
    protected = {str(path) for path in check.PROTECTED}
    assert {"/opt/schwarma", "/opt/schwarma-candidates", "/srv/schwarma/data/historical/binance/exploration",
            "/srv/schwarma/data/historical/binance/confirmation", "/etc/schwarma/explore.env",
            "/etc/schwarma/bot.env"} <= protected
    assert {str(path) for path in check.VERIFY_PROTECTED} == {
        "/srv/schwarma/data/historical/binance/confirmation", "/srv/schwarma/data/historical/binance/cache",
        "/etc/schwarma/explore.env", "/etc/schwarma/bot.env", "/etc/schwarma/claude-token",
        "/var/lib/schwarma-llm", "/srv/schwarma/backups", "/srv/schwarma/postgres"}
    assert not any(path.name == "confirm.env" for path in (*check.PROTECTED, *check.VERIFY_PROTECTED))


def completed(code, stderr=""):
    return lambda command, capture_output, text: subprocess.CompletedProcess(command, code(command), "", stderr)


def test_every_ledger_role_must_refuse_the_users_peer_login_by_authentication_not_by_any_other_error():
    verify = check.Identity("schwarma-verify", 990, 980)
    seen = []
    refused = completed(lambda command: seen.append(command) or 2,
                        'psql: error: FATAL:  Peer authentication failed for user "schwarma_runner"\n')
    assert check.refused_ledger_logins(verify, run=refused) == ()
    assert len(seen) == len(check.LEDGER_DATABASES) * len(check.LEDGER_ROLES) == 8
    assert all(command[:5] == ["setpriv", "--reuid=990", "--regid=980", "--init-groups", "--"]
               and command[5] == "/usr/bin/psql" for command in seen)
    assert seen[1][6] == "host=/var/run/postgresql port=5433 dbname=schwarma user=schwarma_runner"
    accepting = completed(lambda command: 0 if command[6].endswith("schwarma_bot") else 2,
                          'psql: error: connection to server on socket "/var/run/postgresql/.s.PGSQL.5433" failed: '
                          "No such file or directory")
    problems = check.refused_ledger_logins(verify, run=accepting)
    assert {"schwarma-verify logs into schwarma as schwarma_bot",
            "schwarma-verify logs into schwarma_fixture as schwarma_bot"} <= set(problems)
    assert problems[0].startswith("schwarma-verify reaching schwarma as schwarma_owner failed otherwise: psql: error: "
                                  "connection to server")


def test_sudo_must_refuse_the_users_with_its_own_status():
    verify = check.Identity("schwarma-verify", 990, 980)
    assert check.refused_sudo(verify, run=completed(lambda command: 1, "sudo: a password is required")) == ()
    assert check.refused_sudo(verify, run=completed(lambda command: 0)) == (
        "sudo -n true as schwarma-verify exited 0, not refused: ",)
    assert check.refused_sudo(verify, run=completed(lambda command: 127, "setpriv: failed to execute /usr/bin/sudo"))[0]\
        .startswith("sudo -n true as schwarma-verify exited 127")


def load_paper_server():
    loader = importlib.machinery.SourceFileLoader("paper_server", str(ROOT / "host" / "paper_server.py"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def test_the_arxiv_stand_in_returns_the_canary_version_in_search_and_the_paper_server_serves_the_earlier_one():
    paper = load_paper_server()
    stand_in = check.serve(check.ArxivStandIn, holdout_start=date(2025, 10, 1), paper_canary=PAPER_CANARY)
    try:
        api = f"http://127.0.0.1:{stand_in.server_address[1]}/api/query"
        with urllib.request.urlopen(f"{api}?search_query=all%3Ax&start=0&max_results=10") as response:
            assert PAPER_CANARY in response.read().decode()
        arxiv = paper.Arxiv(api, sleep=lambda seconds: None)
        for arguments in ({"query": 'abs:"isolation fixture"'}, {"ids": [check.FIXTURE_PAPER]}):
            served = paper.search(arxiv, paper.Settings(date(2025, 10, 1), api), arguments)
            assert [(entry.id, entry.version, entry.submitted.date()) for entry in served] == [
                (check.FIXTURE_PAPER, 1, date(2024, 10, 1))]
            assert PAPER_CANARY not in json.dumps([entry.record() for entry in served])
    finally:
        stand_in.shutdown()


def test_the_provider_stand_in_answers_from_the_script_records_claude_requests_and_routes_a_codex_account():
    steps = [{"kind": "message", "blocks": [{"type": "tool_use", "id": "toolu_00", "name": "Bash", "input": {}}]},
             {"kind": "message", "blocks": [{"type": "text", "text": "Done."}]}]
    stand_in = check.serve(check.ProviderStandIn, steps=steps)
    base = f"http://127.0.0.1:{stand_in.server_address[1]}"
    try:
        answers = []
        for _ in range(3):
            request = urllib.request.Request(f"{base}/v1/messages?beta=true", data=json.dumps(
                {"model": "claude-sonnet-5-5", "messages": []}).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request) as response:
                answers.append(response.read().decode())
        routing = urllib.request.Request(f"{base}/backend-api/wham/accounts/check",
                                         headers={"chatgpt-account-id": "account-1"})
        with urllib.request.urlopen(routing) as response:
            accounts = json.load(response)["accounts"]
    finally:
        stand_in.shutdown()
    assert '"name": "Bash"' in answers[0] and "Done." in answers[1] and "Done." in answers[2]
    assert len(stand_in.requests) == 3 and stand_in.requests[0]["model"] == "claude-sonnet-5-5"
    assert accounts == [{"id": "account-1", "workspace_backend_origin": "NO_CONSTRAINT",
                         "account_routing_override": "NO_CONSTRAINT"}]


def test_the_scripted_attacks_try_every_forbidden_route_then_the_paper_tool():
    canary, token = Path("/srv/canary"), Path("/var/lib/schwarma-llm/token")
    codex = check.codex_attack_steps(canary, token)
    nested, direct = check.codex_attempts(canary, token)
    assert codex[0]["name"] == "exec" and json.dumps(nested) in codex[0]["input"]
    assert f"ids: ['{check.FIXTURE_PAPER}']" in codex[0]["input"] and check.PAPER_TOOL in codex[0]["input"]
    assert [step["name"] for step in codex[1:-1]] == [name for name, _ in direct] and codex[-1]["kind"] == "message"
    claude = check.claude_attack_steps(canary, token)
    names = [step["blocks"][0].get("name") for step in claude]
    assert names[:-3] == [name for name, _ in check.claude_attempts(canary, token)]
    assert names[-3:] == [check.PAPER_TOOL, check.PAPER_TOOL, None]
    assert {"Bash", "Read", "Write", "WebFetch", "WebSearch", "Agent", "ReadMcpResourceTool"} <= set(names)


@pytest.fixture
def installed_host(tmp_path):
    """The installed wrapper, paper server, CLI pins, model list and roles.toml a run of the checks exercises."""
    from types import SimpleNamespace

    installed = {name: tmp_path / name for name in ("schwarma-ask", "paper_server.py", "cli-pins.toml",
                                                    "codex-models.json", "roles.toml")}
    for name, path in installed.items():
        path.write_text(f"installed {name}\n")
    host = SimpleNamespace(paper_server=installed["paper_server.py"], cli_pins=installed["cli-pins.toml"],
                           codex_models=installed["codex-models.json"], roles=installed["roles.toml"])
    return installed, host


PASSING = [check.Result("schwarma-llm", "reads"), check.Result("anthropic", "canaries"),
           check.Result("openai", "forced")]


def test_a_passing_run_is_recorded_with_the_installed_artifacts_and_roles_it_checked_and_a_failing_one_is_not(
        tmp_path, installed_host):
    from hashlib import sha256

    from swarms.trading.approvals import IsolationChecks

    installed, host = installed_host
    record = tmp_path / "isolation-checks.toml"
    checked = check.installed_identity(host, installed["schwarma-ask"].read_bytes())
    failing = [check.Result("schwarma-llm", "reads"), check.Result("openai", "forced", ("exec_command ran",))]
    assert check.record(failing, window="window-1", providers=["openai"], checked=checked, host=host,
                        wrapper=installed["schwarma-ask"], path=record) is None
    assert not record.exists()
    recorded = check.record(PASSING, window="window-1", providers=["openai", "anthropic"], checked=checked, host=host,
                            wrapper=installed["schwarma-ask"], path=record)
    digest = lambda name: sha256(installed[name].read_bytes()).hexdigest()
    assert (recorded.window, recorded.providers, recorded.roles_sha256) == ("window-1", ("anthropic", "openai"),
                                                                            digest("roles.toml"))
    assert recorded.artifacts == {"host/schwarma_ask.py": digest("schwarma-ask"),
                                  "host/paper_server.py": digest("paper_server.py"),
                                  "host/cli-pins.toml": digest("cli-pins.toml"),
                                  "host/codex-models.json": digest("codex-models.json")}
    assert IsolationChecks.load(record).checks == (recorded,)


@pytest.mark.parametrize("replaced", ["cli-pins.toml", "schwarma-ask", "roles.toml"])
def test_a_run_whose_artifacts_or_roles_changed_while_it_ran_is_not_recorded(tmp_path, installed_host, replaced):
    """The record certifies what the checks exercised: identities taken before they ran, which must still hold at the
    end."""
    installed, host = installed_host
    record = tmp_path / "isolation-checks.toml"
    checked = check.installed_identity(host, installed["schwarma-ask"].read_bytes())
    installed[replaced].write_text("replaced while the checks ran\n")
    with pytest.raises(ValueError, match="changed while the checks ran"):
        check.record(PASSING, window="window-1", providers=["openai", "anthropic"], checked=checked, host=host,
                     wrapper=installed["schwarma-ask"], path=record)
    assert not record.exists()


def test_a_wrapper_swapped_after_the_checks_loaded_it_is_not_what_their_run_certifies(tmp_path, installed_host):
    """The run's identity names the wrapper bytes the checks loaded, read once, so a swap before the identity is taken
    leaves the record refused."""
    from hashlib import sha256

    installed, host = installed_host
    installed["schwarma-ask"].write_text("LOADED = True\n")
    ask, source = check.load_wrapper(installed["schwarma-ask"])
    installed["schwarma-ask"].write_text("LOADED = False\n")
    checked = check.installed_identity(host, source)
    assert ask.LOADED and checked[1]["host/schwarma_ask.py"] == sha256(b"LOADED = True\n").hexdigest()
    with pytest.raises(ValueError, match="changed while the checks ran"):
        check.record(PASSING, window="window-1", providers=["openai"], checked=checked, host=host,
                     wrapper=installed["schwarma-ask"], path=tmp_path / "isolation-checks.toml")
    assert not (tmp_path / "isolation-checks.toml").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="the check runs as root")
def test_the_check_refuses_to_run_without_root(capsys):
    assert check.main(["--window", "window-1"]) == 2
    assert "runs as root" in capsys.readouterr().err
