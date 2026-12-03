"""ask() through the wrapper (5.3): the adapter's command, its input and environment, and how it reads every exit."""
from datetime import date, datetime, timedelta, timezone
import json
import sys

import pytest

from swarms.trading.loop.answers import Report
from swarms.trading.loop.calls import AnswerRefused, BrokenCredentials, CallFailed, Calls, Reply, UsageLimited
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.loop.wrapper import ASK, WrapperAdapter, reported_tokens
from swarms.trading.store import Caller, CallStep, Store
from tests.checkouts import ROOT

PROMPT = "Review batch 1 of campaign 1 of window fixture-2026.\nnaïve ✓"
WINDOW = "fixture-2026"
PAPERS = [{"id": "2212.06888", "version": 6, "submitted": "2024-08-21"},
          {"id": "q-fin/0601001", "version": 1, "submitted": "2006-01-02"}]
CODEX_USAGE = {"input_tokens": 2400, "cached_input_tokens": 400, "cache_write_input_tokens": 0, "output_tokens": 600,
               "reasoning_output_tokens": 240}
CLAUDE_USAGE = {"usage": {"input_tokens": 4500, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 20,
                          "output_tokens": 750},
                "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 4500, "outputTokens": 750,
                                                     "cacheReadInputTokens": 20, "cacheCreationInputTokens": 10},
                               "claude-haiku-5": {"inputTokens": 100, "outputTokens": 5, "cacheReadInputTokens": 0,
                                                  "cacheCreationInputTokens": 0}}}
FAKE = """
import json, os, sys
from pathlib import Path
here = Path(sys.argv[0])
behaviour = json.loads(here.with_suffix(".json").read_text())
environment = Path("/proc/self/environ").read_bytes().split(b"\\0")
here.with_suffix(".record").write_text(json.dumps({
    "argv": sys.argv, "stdin": sys.stdin.buffer.read().decode(),
    "environment": sorted(entry.decode() for entry in environment if entry)}))
sys.stdout.write(behaviour.get("stdout", ""))
sys.stderr.write(behaviour.get("stderr", ""))
sys.exit(behaviour.get("code", 0))
"""


class Fake:
    def __init__(self, root):
        self.path = root / "schwarma-ask"
        self.path.write_text(f"#!{sys.executable}\n{FAKE}")
        self.path.chmod(0o755)

    def answers(self, *, stdout="", stderr="", code=0):
        self.path.with_suffix(".json").write_text(json.dumps({"stdout": stdout, "stderr": stderr, "code": code}))
        return WrapperAdapter(WINDOW, command=(str(self.path),))

    def recorded(self):
        return json.loads(self.path.with_suffix(".record").read_text())


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


def envelope(answer, usage=CODEX_USAGE, papers=PAPERS):
    return json.dumps({"answer": answer, "usage": usage, "duration_seconds": 1.25, "papers": papers}) + "\n"


def paper_lines(papers=PAPERS):
    return "".join(f"paper={json.dumps(paper, sort_keys=True)}\n" for paper in papers)


def test_the_runner_calls_the_installed_wrapper_through_sudo_as_the_model_user_with_the_role_and_the_window():
    assert WrapperAdapter("window-1").command == ASK == ("/usr/bin/sudo", "-n", "-u", "schwarma-llm", "--",
                                                         "/usr/local/bin/schwarma-ask")


def test_an_answer_comes_back_from_the_envelope_with_the_cli_usage_its_tokens_and_the_papers_served(fake):
    adapter = fake.answers(stdout=envelope('{"text": "flat"}'), stderr=paper_lines())
    reply = adapter.ask("openai.reporter", PROMPT, Report)
    assert reply == Reply('{"text": "flat"}', usage=CODEX_USAGE, tokens=3000, papers=tuple(PAPERS))
    recorded = fake.recorded()
    assert recorded["argv"] == [str(fake.path), "openai.reporter", WINDOW]
    assert recorded["stdin"] == PROMPT and recorded["environment"] == []


@pytest.mark.parametrize("stdout", ["", "not json", json.dumps({"usage": None}), json.dumps({"answer": 7}),
                                    json.dumps({"answer": "{}", "usage": "lots"})],
                         ids=["empty", "malformed", "no-answer", "answer-not-text", "usage-not-a-record"])
def test_an_unreadable_envelope_is_a_call_failure_not_a_model_error(fake, stdout):
    with pytest.raises(CallFailed, match="envelope") as raised:
        fake.answers(stdout=stdout, stderr=paper_lines()).ask("openai.reporter", PROMPT, Report)
    assert raised.value.papers == tuple(PAPERS)


def test_an_answer_the_wrapper_withheld_comes_back_with_its_reason_its_usage_and_the_papers_served(fake):
    withheld = json.dumps({"answer": None, "refused": "the answer is 91,234 bytes; an answer may hold at most 65,536",
                           "usage": CODEX_USAGE, "duration_seconds": 9.5, "papers": PAPERS}) + "\n"
    with pytest.raises(AnswerRefused, match="91,234 bytes") as raised:
        fake.answers(stdout=withheld, stderr=paper_lines()).ask("openai.drafter", PROMPT, Report)
    assert (raised.value.usage, raised.value.tokens, raised.value.papers) == (CODEX_USAGE, 3000, tuple(PAPERS))


def test_exit_75_is_a_usage_limit_until_its_reset_and_one_without_a_readable_reset_is_a_call_failure(fake):
    stderr = paper_lines() + "reset_at=2026-10-21T04:00:00Z\nschwarma-ask: You've hit your usage limit.\n"
    with pytest.raises(UsageLimited) as raised:
        fake.answers(stderr=stderr, code=75).ask("openai.planner", PROMPT, Report)
    assert raised.value.reset_at == datetime(2026, 10, 21, 4, tzinfo=timezone.utc)
    assert raised.value.papers == tuple(PAPERS)
    for unreadable in ("", "reset_at=soon\n", "reset_at=2026-10-21T04:00:00\n"):
        with pytest.raises(CallFailed, match="usage limit without a readable reset time: You've hit"):
            fake.answers(stderr=unreadable + "schwarma-ask: You've hit your usage limit.\n", code=75).ask(
                "openai.planner", PROMPT, Report)


def test_exit_77_is_broken_credentials_with_the_wrappers_reason(fake):
    with pytest.raises(BrokenCredentials, match="^the Claude token /etc/schwarma/claude-token is unreadable$"):
        fake.answers(stderr="schwarma-ask: the Claude token /etc/schwarma/claude-token is unreadable\n",
                     code=77).ask("anthropic.drafter", PROMPT, Report)


@pytest.mark.parametrize("code", [1, 2, 70, 127])
def test_any_other_exit_is_a_call_failure_with_the_wrappers_reason(fake, code):
    with pytest.raises(CallFailed, match=f"schwarma-ask exited {code}: the call exceeded its 3600 s bound"):
        fake.answers(stderr="schwarma-ask: the call exceeded its 3600 s bound\n", code=code).ask(
            "openai.drafter", PROMPT, Report)


def test_the_real_wrapper_run_as_anyone_but_the_model_user_refuses_and_the_runner_reads_a_call_failure():
    adapter = WrapperAdapter(WINDOW, command=("/usr/bin/python3", "-I", str(ROOT / "host" / "schwarma_ask.py")))
    with pytest.raises(CallFailed, match="schwarma-ask exited 1: runs (only as schwarma-llm|as schwarma-llm, which)"):
        adapter.ask("openai.drafter", PROMPT, Report)


@pytest.mark.parametrize("usage,tokens", [
    (CODEX_USAGE, 3000), (CLAUDE_USAGE, 4500 + 750 + 20 + 10 + 105), ({"usage": CLAUDE_USAGE["usage"]}, 5280),
    (None, None), ({"input_tokens": 10}, None), ({"input_tokens": 10, "output_tokens": True}, None),
    ({"modelUsage": {"claude-opus-5-5": {"inputTokens": 5}}}, None), ("lots", None)])
def test_tokens_count_every_input_and_output_token_the_cli_reports_and_nothing_when_it_reports_none(usage, tokens):
    assert reported_tokens(usage) == tokens


def test_the_paper_log_is_stored_with_the_call_record_on_every_outcome(fake, tmp_path):
    store = Store.local(tmp_path / "ledger.sqlite3")
    clock = datetime(2026, 10, 21, 1, tzinfo=timezone.utc)
    calls = Calls(store, None, settings=LOOP_SETTINGS, clock=lambda: clock, sleep=lambda seconds: None)
    caller = Caller(role="openai.drafter", model="gpt-6-astra", knowledge_cutoff=date(2026, 4, 30),
                    code_version="c" * 64, roles_sha256="b" * 64)
    try:
        for sequence, behaviour in enumerate((dict(stderr=paper_lines() + "schwarma-ask: bad gateway\n", code=1),
                                              dict(stdout=envelope('{"text": "flat"}'), stderr=paper_lines())), 1):
            calls.adapter = fake.answers(**behaviour)
            step = CallStep(window_id="fixture-2026", campaign_number=1, batch_sequence=sequence, name="review")
            try:
                calls.ask(step, caller, PROMPT, Report, wait=False)
            except CallFailed:
                pass
        failed, answered = store.calls("fixture-2026", 1)
        assert (failed.outcome, failed.papers, answered.outcome, answered.papers, answered.tokens) == (
            "call_failure", PAPERS, "answered", PAPERS, 3000)
        assert failed.error == "schwarma-ask exited 1: bad gateway"
        calls.adapter = fake.answers(stderr="reset_at=2026-10-21T09:00:00Z\n", code=75)
        step = CallStep(window_id="fixture-2026", campaign_number=1, batch_sequence=3, name="review")
        with pytest.raises(UsageLimited):
            calls.ask(step, caller, PROMPT, Report, wait=False)
        assert store.calls("fixture-2026", 1)[-1].reset_at == clock + timedelta(hours=8)
    finally:
        store.close()
