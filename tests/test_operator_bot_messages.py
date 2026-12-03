from datetime import date, datetime, timedelta, timezone
from html import unescape
from html.parser import HTMLParser
import json

import pytest

from operator_bot import messages

WINDOW = "window-1"
MODEL_TEXT = '<b>bold</b> & <a href="https://example.invalid">link</a> </pre> _under_score_ *star* `tick` &amp;'
TELEGRAM_TEXT_LIMIT = 4096
MODELS = {"anthropic.reporter": "claude-sonnet-5-5", "anthropic.drafter": "claude-opus-5-5",
          "anthropic.planner": "claude-opus-5-5"}
DECLARED = {"campaign": 3, "provider": "anthropic", "provider_note": "openai waits for its usage limit",
            "models": MODELS, "holdout_overlap_months": 9, "theme": "carry and momentum", "hypotheses": 2,
            "input_sets": ["P", "F"], "timeframes": [4, 24], "cap_trials_left": 1950, "campaigns_left": 7,
            "drafting_failure": None}
ENDED = {"campaign": 3, "reason": "batch_limit", "batches": 20, "trials_completed": 187, "trials_failed": 3,
         "trial_count": 1244, "bar": 1.23456, "best_dsr": 0.7123, "pbo": 0.42, "candidates": 0,
         "narrative": "Momentum held in 2021 and faded after."}
CANDIDATE = {"campaign": 3, "trial": "0f8c7a6e-1d2b-4c3a-9e8f-7a6b5c4d3e2f", "hypothesis": "h2", "rank": 1,
             "dsr": 0.9712, "pbo": 0.12}
STOPPED = {"stop": "trial_cap", "cap_trials": 1996, "campaigns": 10, "forward_slots_used": 2}
REVIEW_PAUSE = {"kind": "review", "proposals": ["funding_skew", "basis_momentum"], "failures": []}
FAILURE_PAUSE = {"kind": "failures", "proposals": [],
                 "failures": [{"campaign": 4, "reason": "drafter answer invalid"},
                              {"campaign": 5, "reason": "planner answer invalid"}]}
RESEED = {"provider": "openai", "detail": "token refresh failed"}
USAGE_WAIT = {"provider": "openai", "role": "openai.planner", "reset_at": "2026-10-21T14:00:00+00:00"}
JOURNAL = {"sequence": 41, "campaign": 3, "batch": 7, "trials_sha256": "9f" * 32, "trial_count": 1244}
CALL_FAILURES = {"provider": "openai", "role": "openai.planner", "step": {"campaign": 3, "batch": 2, "name": "planning"},
                 "failures": 8, "last_error": "schwarma-ask exited 1: the answer is over 64 KiB"}
RUNNER_STOPPED = {"reason": "artifact_mismatch",
                  "detail": "/usr/local/bin/schwarma-ask does not match host/schwarma_ask.py of the code version"}
STATUS = {"campaign": 3, "batch": 7, "trial_count": 1244, "bar": 1.23456, "cap_trials_left": 756, "campaigns_left": 7,
          "forward_slots_used": 0, "pauses": ["operator"], "stop": None, "waiting_until": None,
          "campaign_running": True}
NOTHING_WAITS = (("the operator's chat", 0, None), ("the journal chat", 0, None))
REVIEWS = [{"campaign": 3, "batch": 7, "hypothesis": "h2", "review": "Flat after costs.",
            "reviewed_at": "2026-10-20T14:03:09+00:00"},
           {"campaign": 3, "batch": 6, "hypothesis": "h1", "review": "Best Sharpe 1.1 ± 0.42.",
            "reviewed_at": datetime(2026, 10, 20, 15, 40, 59, tzinfo=timezone(timedelta(hours=2)))}]


class TelegramHtml(HTMLParser):
    """Telegram's HTML parse mode as the templates use it: balanced b, code and pre tags without attributes, and
    every other <, > and & written as an entity."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.open, self.visible = [], []

    def handle_starttag(self, tag, attributes):
        assert tag in ("b", "code", "pre") and not attributes, f"unexpected tag {tag} {attributes}"
        self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open and self.open.pop() == tag, f"unbalanced </{tag}>"

    def handle_data(self, data):
        assert not set(data) & set("<>&"), f"unescaped markup in {data!r}"
        self.visible.append(data)

    def handle_entityref(self, name):
        assert name in ("lt", "gt", "amp", "quot"), f"entity &{name};"
        self.visible.append(unescape(f"&{name};"))

    def handle_charref(self, name):
        self.visible.append(unescape(f"&#{name};"))


def visible_text(html):
    """The text Telegram shows for a message, after checking the message parses as Telegram's HTML."""
    parser = TelegramHtml()
    parser.feed(html)
    parser.close()
    assert parser.open == [] and parser.rawdata == ""
    return "".join(parser.visible)


def telegram_length(text):
    return len(text.encode("utf-16-le")) // 2


def outbox_samples(text=None):
    """One payload per outbox kind and variant, with `text` in every field a model writes when given."""
    model = (lambda value: value) if text is None else (lambda value: text)
    return {
        "campaign_declared": ("campaign_declared", DECLARED | {"theme": model(DECLARED["theme"]),
                                                               "provider_note": model(DECLARED["provider_note"])}),
        "drafting_failure": ("campaign_declared", DECLARED | {"theme": None, "hypotheses": None, "input_sets": None,
                                                              "timeframes": None, "provider_note": None,
                                                              "drafting_failure": model("drafter answer invalid")}),
        "campaign_ended": ("campaign_ended", ENDED | {"narrative": model(ENDED["narrative"])}),
        "campaign_ended_early": ("campaign_ended", ENDED | {"reason": "workflow_failure", "batches": 0,
                                                            "trials_completed": 0, "trials_failed": 0,
                                                            "best_dsr": None, "pbo": None, "narrative": None}),
        "candidate_queued": ("candidate_queued", CANDIDATE | {"hypothesis": model(CANDIDATE["hypothesis"])}),
        "window_stopped": ("window_stopped", STOPPED),
        "review_pause": ("paused", REVIEW_PAUSE | {"proposals": [model(name) for name in REVIEW_PAUSE["proposals"]]}),
        "failure_pause": ("paused", FAILURE_PAUSE | {"failures": [failure | {"reason": model(failure["reason"])}
                                                                  for failure in FAILURE_PAUSE["failures"]]}),
        "reseed": ("reseed", RESEED | {"detail": model(RESEED["detail"])}),
        "usage_wait": ("usage_wait", USAGE_WAIT),
        "journal": ("journal", JOURNAL),
        "call_failures": ("call_failures", CALL_FAILURES | {"last_error": model(CALL_FAILURES["last_error"])}),
        "stopped": ("stopped", RUNNER_STOPPED | {"detail": model(RUNNER_STOPPED["detail"])}),
    }


EXPECTED = {
    "campaign_declared": (
        "<b>Campaign 3 declared</b> in window-1\n"
        "Theme: carry and momentum\n"
        "Hypotheses: 2\n"
        "Input sets: P, F\n"
        "Timeframes: 4h, 24h\n"
        "Provider: anthropic (openai waits for its usage limit)\n"
        "Models: anthropic.drafter claude-opus-5-5, anthropic.planner claude-opus-5-5, "
        "anthropic.reporter claude-sonnet-5-5\n"
        "Holdout overlap: 9 months\n"
        "Cap trials left: 1,950\n"
        "Campaigns left: 7"),
    "drafting_failure": (
        "<b>Campaign 3 declared without a hypothesis bank</b> in window-1\n"
        "Drafting failed: drafter answer invalid\n"
        "It ends at once with zero trials.\n"
        "Provider: anthropic\n"
        "Models: anthropic.drafter claude-opus-5-5, anthropic.planner claude-opus-5-5, "
        "anthropic.reporter claude-sonnet-5-5\n"
        "Holdout overlap: 9 months\n"
        "Cap trials left: 1,950\n"
        "Campaigns left: 7"),
    "campaign_ended": (
        "<b>Campaign 3 ended: batch limit</b> in window-1\n"
        "<pre>Batches              20\n"
        "Trials completed    187\n"
        "Trials failed         3\n"
        "Trial count       1,244\n"
        "Sharpe bar        1.235\n"
        "Best DSR          0.712\n"
        "PBO               0.420\n"
        "Candidates            0</pre>\n"
        "Momentum held in 2021 and faded after."),
    "campaign_ended_early": (
        "<b>Campaign 3 ended: workflow failure</b> in window-1\n"
        "<pre>Batches               0\n"
        "Trials completed      0\n"
        "Trials failed         0\n"
        "Trial count       1,244\n"
        "Sharpe bar        1.235\n"
        "Best DSR            n/a\n"
        "PBO                 n/a\n"
        "Candidates            0</pre>"),
    "candidate_queued": (
        "<b>Candidate queued</b> in window-1\n"
        "Campaign 3, rank 1, hypothesis h2\n"
        "DSR 0.971, PBO 0.120\n"
        "Trial 0f8c7a6e-1d2b-4c3a-9e8f-7a6b5c4d3e2f"),
    "window_stopped": (
        "<b>Window stopped: trial cap reached</b> in window-1\n"
        "Cap trials: 1,996\n"
        "Campaigns: 10\n"
        "Forward slots used: 2\n"
        "Only a protocol change or the next window lifts this stop."),
    "review_pause": (
        "<b>Review pause</b> in window-1\n"
        "Building-block proposals waiting for a disposition:\n"
        "- funding_skew\n"
        "- basis_momentum\n"
        "Approve or decline each on the host, then send /resume."),
    "failure_pause": (
        "<b>Paused after workflow failures</b> in window-1\n"
        "Campaign 4: drafter answer invalid\n"
        "Campaign 5: planner answer invalid\n"
        "Fix the cause, then send /resume."),
    "reseed": (
        "<b>Reseed the Codex login</b> in window-1\n"
        "token refresh failed\n"
        "The runner exited 77 and stays stopped. Reseed it as deploy.md's provisioning section describes, then "
        "start the runner."),
    "usage_wait": (
        "<b>Usage-limit wait</b> in window-1\n"
        "openai.planner waits for the openai usage limit until 2026-10-21 14:00 UTC."),
    "journal": f"journal window=window-1 sequence=41 campaign=3 batch=7 trials_sha256={'9f' * 32} trial_count=1244",
    "call_failures": (
        "<b>Model calls failed 8 times in a row</b> in window-1\n"
        "Step: planning in campaign 3, batch 2\n"
        "Role: openai.planner\n"
        "Last error: schwarma-ask exited 1: the answer is over 64 KiB"),
    "stopped": (
        "<b>Runner stopped: installed host artifacts differ from the code version</b> in window-1\n"
        "/usr/local/bin/schwarma-ask does not match host/schwarma_ask.py of the code version\n"
        "The runner exited 78 and stays stopped. Put the host back as the window and its campaign recorded it, as "
        "deploy.md's Updates section describes, then start the runner."),
}


@pytest.mark.parametrize("sample", sorted(EXPECTED))
def test_every_outbox_kind_renders_its_deterministic_template(sample):
    kind, payload = outbox_samples()[sample]
    assert messages.outbox_text(kind, WINDOW, payload) == EXPECTED[sample]
    visible_text(EXPECTED[sample])


@pytest.mark.parametrize("sample", sorted(EXPECTED))
def test_model_text_in_every_outbox_kind_reaches_the_operator_escaped(sample):
    kind, payload = outbox_samples(MODEL_TEXT)[sample]
    rendered = messages.outbox_text(kind, WINDOW, payload)
    shown = visible_text(rendered)
    if payload != outbox_samples()[sample][1]:
        assert MODEL_TEXT in shown
    assert "<a" not in rendered and "</pre> _" not in rendered


@pytest.mark.parametrize("sample", sorted(EXPECTED))
def test_long_model_text_is_clipped_so_every_message_fits_telegrams_limit(sample):
    kind, payload = outbox_samples("𝄞<" * 10_000)[sample]
    assert telegram_length(visible_text(messages.outbox_text(kind, WINDOW, payload))) <= TELEGRAM_TEXT_LIMIT


@pytest.mark.parametrize("sample", sorted(EXPECTED))
def test_the_plain_text_of_a_message_is_what_telegram_shows_of_its_html(sample):
    kind, payload = outbox_samples(MODEL_TEXT)[sample]
    rendered = messages.outbox_text(kind, WINDOW, payload)
    assert messages.plain_text(rendered) == visible_text(rendered)


def test_call_failures_of_a_campaigns_own_step_name_no_batch():
    drafting = CALL_FAILURES | {"step": {"campaign": 3, "batch": 0, "name": "drafting"}, "role": "anthropic.drafter",
                                "provider": "anthropic", "failures": 1}
    assert messages.outbox_text("call_failures", WINDOW, drafting).splitlines()[:3] == [
        "<b>Model calls failed 1 time in a row</b> in window-1", "Step: drafting in campaign 3",
        "Role: anthropic.drafter"]


@pytest.mark.parametrize(("reason", "headline"), [
    ("unapproved_resume", "the campaign to resume is not approved for what is deployed"),
    ("artifact_mismatch", "installed host artifacts differ from the code version"),
    ("manifest_mismatch", "the snapshot is not the one the window and campaign recorded"),
    ("database_window", "the ledger database does not serve this window"),
    ("some_new_reason", "some new reason")])
def test_a_stopped_runner_names_its_reason(reason, headline):
    rendered = messages.outbox_text("stopped", WINDOW, RUNNER_STOPPED | {"reason": reason})
    assert rendered.splitlines()[0] == f"<b>Runner stopped: {headline}</b> in window-1"


def test_a_long_list_of_proposals_shows_the_first_twenty_and_counts_the_rest():
    names = [f"block_{number}" for number in range(25)]
    rendered = messages.outbox_text("paused", WINDOW, REVIEW_PAUSE | {"proposals": names})
    assert "- block_19\n- and 5 more\n" in rendered and "block_20" not in rendered


def test_an_unknown_kind_or_an_unreadable_payload_still_renders_so_it_cannot_block_the_outbox():
    unknown = messages.outbox_text("holdout_read", WINDOW, {"trial": "t1", "note": MODEL_TEXT})
    assert unknown.startswith("<b>holdout_read</b> in window-1\n<pre>")
    assert json.dumps(MODEL_TEXT, ensure_ascii=False) in visible_text(unknown)
    unreadable = messages.outbox_text("campaign_ended", WINDOW, {"campaign": 3})
    assert unreadable.startswith("<b>campaign_ended</b> in window-1\n<pre>")
    visible_text(unreadable)
    huge = messages.outbox_text("holdout_read", WINDOW, {"note": "𝄞" * 10_000})
    assert telegram_length(visible_text(huge)) <= TELEGRAM_TEXT_LIMIT


def test_the_journal_line_keeps_unknown_keys_in_a_fixed_order_after_the_batch_keys():
    line = messages.outbox_text("journal", WINDOW, {"trial_count": 9, "venue": "binance", "campaign": 1, "batch": 2,
                                                    "trials_sha256": "ab", "read": "h1"})
    assert line == "journal window=window-1 campaign=1 batch=2 trials_sha256=ab trial_count=9 read=h1 venue=binance"


def test_status_shows_the_windows_campaign_counts_pauses_stop_usage_limit_wait_and_what_waits_for_each_chat():
    assert messages.status_text(WINDOW, STATUS, NOTHING_WAITS) == (
        "<b>Status of window-1</b>\n"
        "Campaign 3, batch 7\n"
        "Trial count 1,244, Sharpe bar 1.235\n"
        "Cap trials left: 756\n"
        "Campaigns left: 7\n"
        "Forward slots used: 0\n"
        "Pauses: operator (pending until campaign 3 ends)\n"
        "Stop: none\n"
        "Undelivered to the operator's chat: none\n"
        "Undelivered to the journal chat: none")
    waiting = messages.status_text(WINDOW, STATUS | {"campaign": None, "batch": None, "pauses": [],
                                                     "stop": "campaign_limit",
                                                     "waiting_until": "2026-10-21T16:00:00+02:00"}, NOTHING_WAITS)
    assert waiting.splitlines()[1] == "No campaign yet"
    assert waiting.splitlines()[-5:-2] == ["Pauses: none", "Stop: campaign limit reached",
                                           "Usage-limit wait until 2026-10-21 14:00 UTC"]
    assert messages.status_text(WINDOW, STATUS | {"batch": None}, NOTHING_WAITS).splitlines()[1] == (
        "Campaign 3, no batch yet")


def test_status_says_whether_the_pauses_are_pending_until_the_running_campaign_ends_or_in_effect():
    def pauses(**changes):
        return messages.status_text(WINDOW, STATUS | changes, NOTHING_WAITS).splitlines()[6]

    assert pauses() == "Pauses: operator (pending until campaign 3 ends)"
    assert pauses(campaign_running=False, pauses=["operator", "review"]) == "Pauses: operator, review (in effect)"
    assert pauses(pauses=[]) == pauses(campaign_running=False, pauses=[]) == "Pauses: none"


@pytest.mark.parametrize(("waiting", "age", "shown"), [
    (1, timedelta(seconds=59), "1, the oldest 0 min old"),
    (3, timedelta(hours=2, minutes=5, seconds=59), "3, the oldest 2 h 5 min old"),
    (1_204, timedelta(days=3, hours=4, minutes=59), "1,204, the oldest 3 d 4 h old")])
def test_status_shows_how_many_messages_wait_for_a_chat_and_how_old_the_oldest_is(waiting, age, shown):
    undelivered = [("the operator's chat", 0, None), ("the journal chat", waiting, age)]
    assert messages.status_text(WINDOW, STATUS, undelivered).splitlines()[-2:] == [
        "Undelivered to the operator's chat: none", f"Undelivered to the journal chat: {shown}"]


def test_batches_shows_the_latest_reviews_newest_first_with_their_text_escaped_and_clipped():
    assert messages.batches_text(WINDOW, REVIEWS) == (
        "<b>Latest batch reviews in window-1</b>\n"
        "<b>Campaign 3, batch 7</b>, hypothesis h2, 2026-10-20 14:03 UTC\n"
        "Flat after costs.\n"
        "\n"
        "<b>Campaign 3, batch 6</b>, hypothesis h1, 2026-10-20 13:40 UTC\n"
        "Best Sharpe 1.1 ± 0.42.")
    assert messages.batches_text(WINDOW, []) == "No batch of window-1 has a review yet."
    hostile = [review | {"review": MODEL_TEXT, "hypothesis": MODEL_TEXT} for review in REVIEWS]
    assert visible_text(messages.batches_text(WINDOW, hostile)).count(MODEL_TEXT) == 4
    long = [review | {"review": "𝄞" * 10_000, "hypothesis": "𝄞" * 10_000} for review in REVIEWS * 2][:3]
    assert telegram_length(visible_text(messages.batches_text(WINDOW, long))) <= TELEGRAM_TEXT_LIMIT


def test_a_review_stored_as_the_reporters_structured_answer_shows_its_fields():
    structured = [REVIEWS[0] | {"review": {"review": "Flat after costs.", "next": "Try 4h."}}]
    assert messages.batches_text(WINDOW, structured).splitlines()[2:] == ["next: Try 4h.", "review: Flat after costs."]


def test_resume_says_what_it_cleared_and_whether_it_was_pending_which_proposals_hold_the_review_pause_and_the_stop():
    between_campaigns = STATUS | {"campaign_running": False}
    assert messages.resume_text({"cleared": ["operator", "failures"], "waiting_proposals": []}, between_campaigns) == (
        "Cleared: operator, failures (in effect).")
    assert messages.resume_text({"cleared": ["operator"], "waiting_proposals": []}, STATUS) == (
        "Cleared: operator (pending until campaign 3 ends).")
    assert messages.resume_text({"cleared": [], "waiting_proposals": ["funding_skew", MODEL_TEXT]},
                                between_campaigns | {"stop": "trial_cap"}) == (
        "The review pause stays until every proposal has a disposition: funding_skew, "
        + MODEL_TEXT.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") + ".\n"
        "The window stays stopped (trial cap reached); only a protocol change or the next window lifts that.")
    assert messages.resume_text({"cleared": [], "waiting_proposals": []}, STATUS) == "No pause to clear."


def test_pause_and_help_replies_are_one_line():
    assert messages.PAUSE_STORED == "Pause stored. The runner stops at the next campaign boundary; /resume clears it."
    assert messages.HELP == "Commands: /status, /batches, /pause, /resume."


def test_a_stuck_chats_alert_names_the_chat_what_waits_since_when_and_telegrams_last_error():
    oldest, since = datetime(2026, 10, 20, 11, 58, tzinfo=timezone.utc), datetime(2026, 10, 20, 12, tzinfo=timezone.utc)
    assert messages.stuck_chat_text("the journal chat", 2, oldest, since, "Telegram sendMessage failed: Forbidden: "
                                    "bot was kicked from the group chat") == (
        "<b>Messages for the journal chat are stuck</b>\n"
        "Waiting: 2, the oldest since 2026-10-20 11:58 UTC.\n"
        "Every send since 2026-10-20 12:00 UTC failed; the bot keeps trying.\n"
        "Last error: Telegram sendMessage failed: Forbidden: bot was kicked from the group chat")
    hostile = messages.stuck_chat_text("the operator's chat", 1, oldest, since, MODEL_TEXT + "𝄞" * 5000)
    assert MODEL_TEXT in visible_text(hostile) and telegram_length(visible_text(hostile)) <= TELEGRAM_TEXT_LIMIT


def test_the_bots_own_alerts_name_the_failed_unit_and_the_claude_tokens_expiry():
    assert messages.unit_failed_text("schwarma-runner.service") == (
        "<b>schwarma-runner.service failed</b>\n"
        "systemd will not restart it. Its log: journalctl -u schwarma-runner.service")
    assert messages.claude_token_text(date(2027, 10, 20), today=date(2027, 9, 20)) == (
        "<b>The Claude token expires on 2027-10-20</b>, in 30 days.\n"
        "Create a new one with claude setup-token and install it as deploy.md describes.")
    assert messages.claude_token_text(date(2027, 10, 20), today=date(2027, 10, 21)).startswith(
        "<b>The Claude token expired on 2027-10-20</b>.\n")
    visible_text(messages.unit_failed_text("<odd>&unit"))


READ = {"trial": CANDIDATE["trial"], "campaign": 3, "rank": 1, "hypothesis": "h2", "outcome": "passed",
        "gates": {"G2": True, "G5": True, "G7": True, "G9": True},
        "numbers": {"G2": {"stressed_return": 0.1234}, "G5": {"drawdown": 0.0567, "limit": 0.2011},
                    "G7": {"without_best_days": 0.0512, "without_best_month": 0.0211},
                    "G9": {"without_best_coin": 0.0876}},
        "preflight": {"requested_venue": "binance", "admitted": True, "reasons": [],
                      "recorded_unknowns": {"funding": {"tolerated": 1}}},
        "delisting_fallbacks": [], "routing": "slot", "slot": 2, "slots": 5, "near_copy_of": None, "attempts": None}
UNREAD = {"gates": None, "numbers": None, "preflight": None, "delisting_fallbacks": None, "routing": None,
          "slot": None, "slots": None}
READ_LINE = {"read": 4, "trial": CANDIDATE["trial"], "venue": "binance",
             "declared_at": "2026-10-23T12:00:00.123456+00:00", "definition_sha256": "7" * 64,
             "confirmation_manifest_sha256": "6" * 64, "code_version": "c" * 64}
KILL_SWITCH = "A holdout result can only kill a candidate; money comes only from the forward record."
PASSED_TABLE = ("<pre>G2 return after stressed costs  +12.34%  pass\n"
                "G5 worst drawdown                 5.67%  pass\n"
                "   its limit                     20.11%\n"
                "G7 without its best days         +5.12%  pass\n"
                "   without its best month        +2.11%\n"
                "G9 without its best coin         +8.76%  pass</pre>")
SUBJECT = f"Campaign 3, rank 1, hypothesis h2, trial {CANDIDATE['trial']}"


def confirmation_samples(text=None):
    """One payload per kind and variant of confirmation's outbox, with `text` in every field a model or an error
    writes when given."""
    model = (lambda value: value) if text is None else (lambda value: text)
    return {
        "journal": ("journal", READ_LINE),
        "slot": ("read", READ | {"hypothesis": model("h2")}),
        "overflow": ("read", READ | {"routing": "overflow", "slot": None}),
        "near_copy": ("read", READ | {"routing": "near_copy", "slot": None, "near_copy_of": "1a2b3c"}),
        "failed": ("read", READ | {"outcome": "failed", "routing": None, "slot": None,
                                   "gates": {"G2": False, "G5": True, "G7": False, "G9": True},
                                   "numbers": {"G2": {"stressed_return": -0.031},
                                               "G5": {"drawdown": 0.25, "limit": 0.68},
                                               "G7": {"without_best_trades": 0.0}, "G9": None},
                                   "delisting_fallbacks": ["SYN040USDT"]}),
        "refused_preflight": ("read", READ | {"outcome": "failed", "routing": None, "slot": None, "gates": {},
                                              "numbers": {}, "preflight": {
                                                  "requested_venue": "binance", "admitted": False,
                                                  "reasons": ["SYN005USDT: incomplete premium_index coverage"]}}),
        "failed_data": ("read", READ | UNREAD | {"outcome": "failed_data", "attempts": 3}),
        "lost_in_restore": ("read", READ | UNREAD | {"outcome": "lost_in_restore", "campaign": None, "rank": None,
                                                     "hypothesis": None, "routing": "slot", "slot": 1, "slots": 5}),
        "expired_at_roll": ("read", READ | UNREAD | {"outcome": "expired_at_roll"}),
        "read_failures": ("read_failures", {"trial": CANDIDATE["trial"], "campaign": 3, "rank": 1, "attempts": 3,
                                            "last_error": model("ValueError: Missing delisting settlement")}),
        "stopped": ("stopped", {"reason": "execution_identity", "trial": None,
                                "detail": model("/etc/schwarma/windows/window-1/paper.toml differs")}),
    }


CONFIRMATION_EXPECTED = {
    "journal": (f"journal window=window-1 read=4 trial={CANDIDATE['trial']} venue=binance "
                f"declared_at=2026-10-23T12:00:00.123456+00:00 definition_sha256={'7' * 64} "
                f"confirmation_manifest_sha256={'6' * 64} code_version={'c' * 64}"),
    "slot": "\n".join(["<b>Holdout read passed</b> in window-1", SUBJECT, PASSED_TABLE, "Preflight on binance: passed",
                       "Delisting fallback: none", "Admitted to forward slot 2 of 5.", KILL_SWITCH]),
    "overflow": "\n".join(["<b>Holdout read passed</b> in window-1", SUBJECT, PASSED_TABLE,
                           "Preflight on binance: passed", "Delisting fallback: none",
                           "Overflow: the window's 5 forward slots are taken; it expires at the window's roll.",
                           KILL_SWITCH]),
    "near_copy": "\n".join(["<b>Holdout read passed</b> in window-1", SUBJECT, PASSED_TABLE,
                            "Preflight on binance: passed", "Delisting fallback: none",
                            "Refused as a near-copy of slot-holder 1a2b3c.", KILL_SWITCH]),
    "failed": "\n".join(["<b>Holdout read failed</b> in window-1", SUBJECT,
                         "<pre>G2 return after stressed costs       -3.10%  FAIL\n"
                         "G5 worst drawdown                    25.00%  pass\n"
                         "   its limit                         68.00%\n"
                         "G7 without its best trades           +0.00%  FAIL\n"
                         "G9 without its best coin        single coin</pre>",
                         "Preflight on binance: passed", "Delisting fallback: SYN040USDT", KILL_SWITCH]),
    "refused_preflight": "\n".join(["<b>Holdout read failed</b> in window-1", SUBJECT,
                                    "Preflight on binance: failed: SYN005USDT: incomplete premium_index coverage",
                                    "The run never executed.", "Delisting fallback: none", KILL_SWITCH]),
    "failed_data": "\n".join(["<b>Holdout read failed on its own data</b> in window-1", SUBJECT,
                              "The operator recorded it as failed on its own data after 3 attempts; the candidate "
                              "drops.", KILL_SWITCH]),
    "lost_in_restore": "\n".join(["<b>Holdout read lost in a restore</b> in window-1", f"Trial {CANDIDATE['trial']}",
                                  "A restore lost what happened to it, so it is never read again. It consumed forward "
                                  "slot position 1 of 5.", KILL_SWITCH]),
    "expired_at_roll": "\n".join(["<b>Holdout read expired at the window's roll</b> in window-1", SUBJECT,
                                  "The window closed before it was read, so it never will be.", KILL_SWITCH]),
    "read_failures": "\n".join(["<b>Confirmation stopped: a read failed 3 times</b> in window-1",
                                f"Campaign 3, rank 1, trial {CANDIDATE['trial']}",
                                "Last error: ValueError: Missing delisting settlement",
                                "The service exited 78 and stays stopped. If the candidate's own data caused it, "
                                "record that with fail-read; if the confirmation code did, approve a repair version "
                                "and resume with resume-reads, as deploy.md's Confirmation section describes."]),
    "stopped": "\n".join(["<b>Confirmation stopped: execution identity differs</b> in window-1", "Before any read",
                          "/etc/schwarma/windows/window-1/paper.toml differs",
                          "The service exited 78 and stays stopped. Put the host and ledger back as the read was "
                          "declared, as deploy.md's Confirmation section describes, then start it."]),
}


@pytest.mark.parametrize("sample", sorted(CONFIRMATION_EXPECTED))
def test_every_kind_of_confirmations_outbox_renders_its_deterministic_template(sample):
    kind, payload = confirmation_samples()[sample]
    assert messages.confirmation_text(kind, WINDOW, payload) == CONFIRMATION_EXPECTED[sample]
    visible_text(CONFIRMATION_EXPECTED[sample])


@pytest.mark.parametrize("sample", sorted(CONFIRMATION_EXPECTED))
def test_text_in_confirmations_messages_reaches_the_operator_escaped_clipped_and_as_telegram_shows_it(sample):
    kind, payload = confirmation_samples(MODEL_TEXT)[sample]
    rendered = messages.confirmation_text(kind, WINDOW, payload)
    if payload != confirmation_samples()[sample][1]:
        assert MODEL_TEXT in visible_text(rendered)
    assert "<a" not in rendered and messages.plain_text(rendered) == visible_text(rendered)
    long_kind, long_payload = confirmation_samples("𝄞<" * 10_000)[sample]
    assert telegram_length(visible_text(messages.confirmation_text(long_kind, WINDOW, long_payload))) <= (
        TELEGRAM_TEXT_LIMIT)


def test_the_read_message_shows_the_numbers_evaluate_holdout_returned_and_computes_none():
    import numpy as np
    import pandas as pd

    from swarms.trading.gates import GateInput, evaluate_holdout
    from swarms.trading.protocol_settings import ProtocolSettings

    settings = ProtocolSettings.load("plans/protocol-settings.json")
    days = pd.date_range("2025-10-01", "2026-10-01", inclusive="left", tz="UTC")
    returns = pd.Series(np.random.default_rng(7).normal(0.0012, 0.01, len(days)), index=days)
    decided = evaluate_holdout(GateInput(returns, returns - 0.0002, tuple(days[::5]), (0.1, 0.05, -0.02),
                                         {"AAAUSDT": 0.3, "BBBUSDT": 0.1, "CCCUSDT": -0.05}), settings=settings)
    payload = READ | {"gates": decided.checks, "numbers": decided.numbers}
    shown = messages.plain_text(messages.confirmation_text("read", WINDOW, payload)).splitlines()
    numbers = decided.numbers
    for label, value in (("G2 return after stressed costs", f"{numbers['G2']['stressed_return']:+.2%}"),
                         ("G5 worst drawdown", f"{numbers['G5']['drawdown']:.2%}"),
                         ("   its limit", f"{numbers['G5']['limit']:.2%}"),
                         ("G7 without its best days", f"{numbers['G7']['without_best_days']:+.2%}"),
                         ("   without its best month", f"{numbers['G7']['without_best_month']:+.2%}"),
                         ("G9 without its best coin", f"{numbers['G9']['without_best_coin']:+.2%}")):
        (row,) = [row for row in shown if row.startswith(label)]
        assert row.split()[len(label.split())] == value
    assert numbers["G9"]["without_best_coin"] == pytest.approx(0.05)
