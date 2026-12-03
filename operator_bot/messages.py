"""The operator's Telegram messages (5.7): deterministic HTML built from the numbers runtime code put in the ledger,
from the runner's outbox and from confirmation's.

Every interpolated value is escaped, so model text (themes, narratives, failure reasons, proposal names, reviews,
errors) can't change a message's markup, and long text is clipped so a message fits Telegram's 4,096 characters. A
message whose kind has no template, or whose payload its template can't read, goes out as its raw payload instead:
each chat's outbox is sent in order, so a message that can't render would hold up everything behind it in its chat.
"""
from datetime import date, datetime, timezone
from html import escape, unescape
import json
import logging
import re

logger = logging.getLogger(__name__)

HELP = "Commands: /status, /batches, /pause, /resume."
PAUSE_STORED = "Pause stored. The runner stops at the next campaign boundary; /resume clears it."
TELEGRAM_LIMIT = 4096
SHORT, NAME, LONG, NARRATIVE, RAW = 300, 120, 1000, 3000, 3500
REVIEW_HYPOTHESIS = 100
LISTED = 20
STOPS = {"trial_cap": "trial cap reached", "campaign_limit": "campaign limit reached",
         "forward_slots": "forward slots filled"}
RUNNER_STOPS = {"unapproved_resume": "the campaign to resume is not approved for what is deployed",
                "artifact_mismatch": "installed host artifacts differ from the code version",
                "manifest_mismatch": "the snapshot is not the one the window and campaign recorded",
                "database_window": "the ledger database does not serve this window"}
RESEED_SUBJECTS = {"openai": "the Codex login", "anthropic": "the Claude token"}
JOURNAL_KEYS = ("sequence", "campaign", "batch", "trials_sha256", "trial_count")
READ_JOURNAL_KEYS = ("read", "trial", "venue", "declared_at", "definition_sha256", "confirmation_manifest_sha256",
                     "code_version")
READ_OUTCOMES = {"passed": "passed", "failed": "failed", "failed_data": "failed on its own data",
                 "lost_in_restore": "lost in a restore", "expired_at_roll": "expired at the window's roll"}
KILL_SWITCH = "A holdout result can only kill a candidate; money comes only from the forward record."
_TAGS = re.compile(r"</?(?:b|code|pre)>")


def outbox_text(kind, window_id, payload) -> str:
    """The message for an outbox row."""
    template = _TEMPLATES.get(kind)
    if template is None:
        logger.warning("No template for outbox kind %s; sending its raw payload", kind)
        return _raw(kind, window_id, payload)
    return _safely(kind, window_id, payload, lambda: template(_shown(window_id), payload))


def confirmation_text(kind, window_id, payload) -> str:
    """The message for a row of confirmation's outbox."""
    template = _CONFIRMATION_TEMPLATES.get(kind)
    if template is None:
        logger.warning("No template for confirmation's outbox kind %s; sending its raw payload", kind)
        return _raw(kind, window_id, payload)
    return _safely(kind, window_id, payload, lambda: template(_shown(window_id), payload))


def status_text(window_id, status, undelivered) -> str:
    """The /status reply from `store.window_status` and, per chat, how many messages wait for it and how long the oldest
    has, as (chat, count, age or None)."""
    def render():
        if status["campaign"] is None:
            position = "No campaign yet"
        elif status["batch"] is None:
            position = f"Campaign {_shown(status['campaign'])}, no batch yet"
        else:
            position = f"Campaign {_shown(status['campaign'])}, batch {_shown(status['batch'])}"
        lines = [f"<b>Status of {_shown(window_id)}</b>", position,
                 f"Trial count {_count(status['trial_count'])}, Sharpe bar {_ratio(status['bar'])}",
                 f"Cap trials left: {_count(status['cap_trials_left'])}",
                 f"Campaigns left: {_count(status['campaigns_left'])}",
                 f"Forward slots used: {_count(status['forward_slots_used'])}",
                 f"Pauses: {_pauses(status['pauses'], status) if status['pauses'] else 'none'}",
                 f"Stop: {'none' if status['stop'] is None else _stop(status['stop'])}"]
        if status.get("waiting_until") is not None:
            lines.append(f"Usage-limit wait until {_time(status['waiting_until'])}")
        lines.extend(f"Undelivered to {_shown(chat)}: " + ("none" if not waiting else
                                                            f"{_count(waiting)}, the oldest {_age(age)} old")
                     for chat, waiting, age in undelivered)
        return "\n".join(lines)
    return _safely("status", window_id, {"status": status, "undelivered": undelivered}, render)


def batches_text(window_id, reviews) -> str:
    """The /batches reply from `store.latest_reviews`, newest first."""
    def render():
        if not reviews:
            return f"No batch of {_shown(window_id)} has a review yet."
        blocks = [f"<b>Campaign {_shown(review['campaign'])}, batch {_shown(review['batch'])}</b>, hypothesis "
                  f"{_model(review['hypothesis'], REVIEW_HYPOTHESIS)}, {_time(review['reviewed_at'])}\n"
                  f"{_model(_review(review['review']), LONG)}" for review in reviews]
        return f"<b>Latest batch reviews in {_shown(window_id)}</b>\n" + "\n\n".join(blocks)
    return _safely("batches", window_id, reviews, render)


def resume_text(result, status) -> str:
    """The /resume reply from `store.resume_window`'s result and the window's status after it: whether what it cleared
    was still pending, and the window's stop, which /resume never lifts."""
    def render():
        stop = status["stop"]
        lines = []
        if result["cleared"]:
            lines.append(f"Cleared: {_pauses(result['cleared'], status)}.")
        if result["waiting_proposals"]:
            lines.append("The review pause stays until every proposal has a disposition: "
                         f"{', '.join(_listed(result['waiting_proposals']))}.")
        lines = lines or ["No pause to clear."]
        if stop is not None:
            lines.append(f"The window stays stopped ({_stop(stop)}); only a protocol change or the next window lifts "
                         "that.")
        return "\n".join(lines)
    return _safely("resume", "", {"result": result, "status": status}, render)


def plain_text(html) -> str:
    """What Telegram shows of a message's HTML, without the formatting: the text to send without a parse mode."""
    return unescape(_TAGS.sub("", html))


def unit_failed_text(unit, restored=False) -> str:
    """The alert the OnFailure= unit sends when systemd gives up on one of our units, noting a restored ledger that
    waits for its journal reconciliation, which stops the runner, the bot and confirmation."""
    text = f"<b>{_shown(unit)} failed</b>\nsystemd will not restart it. Its log: journalctl -u {_shown(unit)}"
    if restored:
        text += ("\nThe ledger was restored and waits for its journal reconciliation: seal the journal chat and "
                 "reconcile as root, as deploy.md's restore section describes, before starting anything.")
    return text


def stuck_chat_text(chat, waiting, oldest: datetime, failing_since: datetime, error) -> str:
    """The alert the other chat gets once every send to `chat` failed for a while with messages waiting for it."""
    def render():
        return "\n".join([f"<b>Messages for {_shown(chat)} are stuck</b>",
                          f"Waiting: {_count(waiting)}, the oldest since {_time(oldest)}.",
                          f"Every send since {_time(failing_since)} failed; the bot keeps trying.",
                          f"Last error: {_model(error, LONG)}"])
    return _safely("stuck_chat", "", {"chat": chat, "waiting": waiting, "oldest": oldest,
                                      "failing_since": failing_since, "error": error}, render)


def claude_token_text(expires: date, today: date) -> str:
    days = (expires - today).days
    headline = (f"<b>The Claude token expired on {expires.isoformat()}</b>." if days < 0 else
                f"<b>The Claude token expires on {expires.isoformat()}</b>, in {_plural(days, 'day')}.")
    return headline + "\nCreate a new one with claude setup-token and install it as deploy.md describes."


def _campaign_declared(window, payload):
    campaign = f"Campaign {_shown(payload['campaign'])} declared"
    failure = payload.get("drafting_failure")
    if failure is None:
        lines = [f"<b>{campaign}</b> in {window}",
                 f"Theme: {_model(payload['theme'], SHORT)}",
                 f"Hypotheses: {_count(payload['hypotheses'])}",
                 f"Input sets: {', '.join(_shown(name) for name in payload['input_sets'])}",
                 f"Timeframes: {', '.join(_timeframe(value) for value in payload['timeframes'])}"]
    else:
        lines = [f"<b>{campaign} without a hypothesis bank</b> in {window}",
                 f"Drafting failed: {_model(failure, LONG)}",
                 "It ends at once with zero trials."]
    note = payload.get("provider_note")
    models = ", ".join(f"{_shown(role)} {_shown(model)}" for role, model in sorted(payload["models"].items()))
    return "\n".join(lines + [
        f"Provider: {_shown(payload['provider'])}" + ("" if note is None else f" ({_model(note, SHORT)})"),
        f"Models: {models}",
        f"Holdout overlap: {_plural(payload['holdout_overlap_months'], 'month')}",
        f"Cap trials left: {_count(payload['cap_trials_left'])}",
        f"Campaigns left: {_count(payload['campaigns_left'])}"])


def _campaign_ended(window, payload):
    table = _table([("Batches", _count(payload["batches"])),
                    ("Trials completed", _count(payload["trials_completed"])),
                    ("Trials failed", _count(payload["trials_failed"])),
                    ("Trial count", _count(payload["trial_count"])),
                    ("Sharpe bar", _ratio(payload["bar"])),
                    ("Best DSR", _ratio(payload["best_dsr"])),
                    ("PBO", _ratio(payload["pbo"])),
                    ("Candidates", _count(payload["candidates"]))])
    lines = [f"<b>Campaign {_shown(payload['campaign'])} ended: {_shown(payload['reason']).replace('_', ' ')}</b> "
             f"in {window}", f"<pre>{table}</pre>"]
    if payload.get("narrative") is not None:
        lines.append(_model(payload["narrative"], NARRATIVE))
    return "\n".join(lines)


def _candidate_queued(window, payload):
    return "\n".join([
        f"<b>Candidate queued</b> in {window}",
        f"Campaign {_shown(payload['campaign'])}, rank {_shown(payload['rank'])}, hypothesis "
        f"{_model(payload['hypothesis'], SHORT)}",
        f"DSR {_ratio(payload['dsr'])}, PBO {_ratio(payload['pbo'])}",
        f"Trial {_shown(payload['trial'])}"])


def _window_stopped(window, payload):
    return "\n".join([
        f"<b>Window stopped: {_stop(payload['stop'])}</b> in {window}",
        f"Cap trials: {_count(payload['cap_trials'])}",
        f"Campaigns: {_count(payload['campaigns'])}",
        f"Forward slots used: {_count(payload['forward_slots_used'])}",
        "Only a protocol change or the next window lifts this stop."])


def _paused(window, payload):
    if payload["kind"] == "review":
        return "\n".join([f"<b>Review pause</b> in {window}", "Building-block proposals waiting for a disposition:",
                          *(f"- {name}" for name in _listed(payload["proposals"])),
                          "Approve or decline each on the host, then send /resume."])
    if payload["kind"] == "failures":
        return "\n".join([f"<b>Paused after workflow failures</b> in {window}",
                          *(f"Campaign {_shown(failure['campaign'])}: {_model(failure['reason'], LONG)}"
                            for failure in payload["failures"]),
                          "Fix the cause, then send /resume."])
    raise ValueError(f"No template for a {payload['kind']} pause")


def _reseed(window, payload):
    subject = RESEED_SUBJECTS.get(payload["provider"], f"the {_shown(payload['provider'])} login")
    return "\n".join([f"<b>Reseed {subject}</b> in {window}", _model(payload["detail"], LONG),
                      "The runner exited 77 and stays stopped. Reseed it as deploy.md's provisioning section "
                      "describes, then start the runner."])


def _usage_wait(window, payload):
    return "\n".join([f"<b>Usage-limit wait</b> in {window}",
                      f"{_shown(payload['role'])} waits for the {_shown(payload['provider'])} usage limit until "
                      f"{_time(payload['reset_at'])}."])


def _call_failures(window, payload):
    step = payload["step"]
    batch = f", batch {_shown(step['batch'])}" if step["batch"] else ""
    return "\n".join([f"<b>Model calls failed {_plural(payload['failures'], 'time')} in a row</b> in {window}",
                      f"Step: {_shown(step['name'])} in campaign {_shown(step['campaign'])}{batch}",
                      f"Role: {_shown(payload['role'])}",
                      f"Last error: {_model(payload['last_error'], LONG)}"])


def _stopped(window, payload):
    reason = RUNNER_STOPS.get(payload["reason"]) or _shown(payload["reason"]).replace("_", " ")
    return "\n".join([f"<b>Runner stopped: {reason}</b> in {window}", _model(payload["detail"], LONG),
                      "The runner exited 78 and stays stopped. Put the host back as the window and its campaign "
                      "recorded it, as deploy.md's Updates section describes, then start the runner."])


def _journal(window, payload, order=JOURNAL_KEYS):
    keys = [key for key in order if key in payload] + sorted(set(payload) - set(order))
    return " ".join(["journal", f"window={window}", *(f"{_shown(key)}={_model(payload[key], SHORT)}" for key in keys)])


def _read_journal(window, payload):
    return _journal(window, payload, READ_JOURNAL_KEYS)


def _read(window, payload):
    """A terminal holdout result: the numbers evaluate_holdout returned, the preflight, any delisting fallback and the
    routing, formatted and never computed."""
    outcome = payload["outcome"]
    lines = [f"<b>Holdout read {READ_OUTCOMES.get(outcome) or _shown(outcome)}</b> in {window}", _read_subject(payload)]
    if outcome in ("passed", "failed"):
        if payload["gates"]:
            lines.append(f"<pre>{_holdout_table(payload['gates'], payload['numbers'])}</pre>")
        lines.append(_preflight(payload["preflight"]))
        if not payload["gates"]:
            lines.append("The run never executed.")
        fallbacks = payload["delisting_fallbacks"]
        lines.append("Delisting fallback: " + (", ".join(_listed(fallbacks)) if fallbacks else "none"))
    if outcome == "passed":
        lines.append(_routing(payload))
    elif outcome == "failed_data":
        attempts = _plural(payload["attempts"], "attempt")
        lines.append(f"The operator recorded it as failed on its own data after {attempts}; the candidate drops.")
    elif outcome == "lost_in_restore":
        lines.append("A restore lost what happened to it, so it is never read again. " + (
            f"It consumed forward slot position {_shown(payload['slot'])} of {_shown(payload['slots'])}."
            if payload["slot"] is not None else "No forward slot position was left for it to consume."))
    elif outcome == "expired_at_roll":
        lines.append("The window closed before it was read, so it never will be.")
    lines.append(KILL_SWITCH)
    return "\n".join(lines)


def _read_failures(window, payload):
    return "\n".join([
        f"<b>Confirmation stopped: a read failed {_plural(payload['attempts'], 'time')}</b> in {window}",
        f"Campaign {_shown(payload['campaign'])}, rank {_shown(payload['rank'])}, trial {_shown(payload['trial'])}",
        f"Last error: {_model(payload['last_error'], LONG)}",
        "The service exited 78 and stays stopped. If the candidate's own data caused it, record that with fail-read; "
        "if the confirmation code did, approve a repair version and resume with resume-reads, as deploy.md's "
        "Confirmation section describes."])


def _confirmation_stopped(window, payload):
    subject = (f"Trial {_shown(payload['trial'])}" if payload["trial"] is not None else "Before any read")
    return "\n".join([
        f"<b>Confirmation stopped: {_shown(payload['reason']).replace('_', ' ')} differs</b> in {window}", subject,
        _model(payload["detail"], LONG),
        "The service exited 78 and stays stopped. Put the host and ledger back as the read was declared, as "
        "deploy.md's Confirmation section describes, then start it."])


def _read_subject(payload):
    if payload["campaign"] is None:
        return f"Trial {_shown(payload['trial'])}"
    return (f"Campaign {_shown(payload['campaign'])}, rank {_shown(payload['rank'])}, hypothesis "
            f"{_model(payload['hypothesis'], SHORT)}, trial {_shown(payload['trial'])}")


def _holdout_table(gates, numbers):
    def verdict(name):
        return "pass" if gates[name] else "FAIL"

    rows = [("G2 return after stressed costs", _signed(numbers["G2"]["stressed_return"]), verdict("G2")),
            ("G5 worst drawdown", _percent(numbers["G5"]["drawdown"]), verdict("G5")),
            ("   its limit", _percent(numbers["G5"]["limit"]), "")]
    if "without_best_days" in numbers["G7"]:
        rows += [("G7 without its best days", _signed(numbers["G7"]["without_best_days"]), verdict("G7")),
                 ("   without its best month", _signed(numbers["G7"]["without_best_month"]), "")]
    else:
        rows.append(("G7 without its best trades", _signed(numbers["G7"]["without_best_trades"]), verdict("G7")))
    if numbers["G9"] is None:
        rows.append(("G9 without its best coin", "single coin", ""))
    else:
        rows.append(("G9 without its best coin", _signed(numbers["G9"]["without_best_coin"]), verdict("G9")))
    label_width = max(len(label) for label, _, _ in rows)
    value_width = max(len(value) for _, value, _ in rows)
    return "\n".join(f"{label:<{label_width}}  {value:>{value_width}}  {mark}".rstrip() for label, value, mark in rows)


def _preflight(evidence):
    venue = _shown(evidence["requested_venue"])
    if evidence["admitted"]:
        return f"Preflight on {venue}: passed"
    return f"Preflight on {venue}: failed: " + _model("; ".join(evidence["reasons"]), LONG)


def _routing(payload):
    if payload["routing"] == "slot":
        return f"Admitted to forward slot {_shown(payload['slot'])} of {_shown(payload['slots'])}."
    if payload["routing"] == "overflow":
        return (f"Overflow: the window's {_shown(payload['slots'])} forward slots are taken; it expires at the "
                "window's roll.")
    return f"Refused as a near-copy of slot-holder {_shown(payload['near_copy_of'])}."


_TEMPLATES = {"campaign_declared": _campaign_declared, "campaign_ended": _campaign_ended,
              "candidate_queued": _candidate_queued, "window_stopped": _window_stopped, "paused": _paused,
              "reseed": _reseed, "usage_wait": _usage_wait, "call_failures": _call_failures, "stopped": _stopped,
              "journal": _journal}
_CONFIRMATION_TEMPLATES = {"journal": _read_journal, "read": _read, "read_failures": _read_failures,
                           "stopped": _confirmation_stopped}


def _safely(title, window_id, data, render):
    try:
        text = render()
    except Exception:
        logger.exception("The %s template cannot render its data; sending it raw", title)
        return _raw(title, window_id, data)
    if _visible_length(text) > TELEGRAM_LIMIT:
        logger.error("The %s message is longer than Telegram allows; sending its data raw", title)
        return _raw(title, window_id, data)
    return text


def _raw(title, window_id, data):
    dumped = json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False, default=str)
    where = f" in {_shown(window_id)}" if window_id else ""
    return f"<b>{_shown(title)}</b>{where}\n<pre>{_model(dumped, RAW)}</pre>"


def _shown(value):
    return escape(str(value), quote=False)


def _model(text, limit):
    """Text a model may have written, escaped and cut to `limit` UTF-16 code units, the unit Telegram counts."""
    encoded = str(text).encode("utf-16-le", "surrogatepass")
    if len(encoded) > 2 * limit:
        text = encoded[:2 * (limit - 3)].decode("utf-16-le", "ignore") + "..."
    return _shown(text)


def _listed(names):
    shown = [_model(name, NAME) for name in names[:LISTED]]
    return shown + ([f"and {len(names) - LISTED} more"] if len(names) > LISTED else [])


def _pauses(kinds, status):
    """Pauses with whether they wait for the running campaign's end, as the runner only stops at a boundary."""
    state = f"pending until campaign {_shown(status['campaign'])} ends" if status["campaign_running"] else "in effect"
    return f"{', '.join(_shown(kind) for kind in kinds)} ({state})"


def _review(review):
    if isinstance(review, dict):
        return "\n".join(f"{key}: {value}" for key, value in sorted(review.items()))
    return review


def _table(rows):
    label_width = max(len(label) for label, _ in rows)
    value_width = max(len(value) for _, value in rows)
    return "\n".join(f"{label:<{label_width}}  {value:>{value_width}}" for label, value in rows)


def _count(value):
    return "n/a" if value is None else f"{value:,}"


def _ratio(value):
    return "n/a" if value is None else f"{value:.3f}"


def _signed(value):
    return f"{value:+.2%}"


def _percent(value):
    return f"{value:.2%}"


def _plural(count, unit):
    return f"{count} {unit}" + ("" if count == 1 else "s")


def _timeframe(value):
    return f"{value}h" if isinstance(value, int) else _shown(value)


def _stop(stop):
    return STOPS.get(stop) or _shown(stop).replace("_", " ")


def _time(value):
    instant = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _age(elapsed):
    days, minutes = divmod(max(0, int(elapsed.total_seconds() // 60)), 24 * 60)
    hours, minutes = divmod(minutes, 60)
    if days:
        return f"{days} d {hours} h"
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def _visible_length(text):
    return len(plain_text(text).encode("utf-16-le", "surrogatepass")) // 2
