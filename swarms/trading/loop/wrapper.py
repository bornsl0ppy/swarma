"""ask() through the installed wrapper (5.3): the runner runs schwarma-ask as schwarma-llm through sudo, with the role
and the window as its only arguments, the prompt on stdin and no environment, and maps its exit codes onto the call
outcomes. The window picks the paper cutoff the wrapper hands the paper server."""
from datetime import datetime, timezone
import json
import subprocess

from swarms.trading.loop.calls import AnswerRefused, BrokenCredentials, CallFailed, Reply, UsageLimited

ASK = ("/usr/bin/sudo", "-n", "-u", "schwarma-llm", "--", "/usr/local/bin/schwarma-ask")
ANSWER, USAGE_LIMIT, BROKEN_CREDENTIALS = 0, 75, 77
CLAUDE_TOKEN_FIELDS = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
CLAUDE_MAIN_LOOP_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
CODEX_TOKEN_FIELDS = ("input_tokens", "output_tokens")


class WrapperAdapter:
    def __init__(self, window_id, command=ASK):
        self.window_id, self.command = window_id, tuple(command)

    def ask(self, role, prompt, schema) -> Reply:
        completed = subprocess.run([*self.command, role, self.window_id], input=prompt.encode(), capture_output=True,
                                   env={})
        stderr = completed.stderr.decode(errors="replace")
        papers = served_papers(stderr)
        reason = next((line.removeprefix("schwarma-ask: ") for line in reversed(stderr.splitlines())
                       if line.startswith("schwarma-ask: ")), f"schwarma-ask exited {completed.returncode}")
        if completed.returncode == ANSWER:
            return _reply(completed.stdout, papers)
        if completed.returncode == USAGE_LIMIT:
            reset_at = _reset_at(stderr)
            if reset_at is None:
                raise CallFailed(f"a usage limit without a readable reset time: {reason}", papers)
            raise UsageLimited(reset_at, papers)
        if completed.returncode == BROKEN_CREDENTIALS:
            raise BrokenCredentials(reason, papers)
        raise CallFailed(f"schwarma-ask exited {completed.returncode}: {reason}", papers)


def reported_tokens(usage) -> int | None:
    """The tokens a call cost by its CLI's own report, cached input included: Claude Code's per-model usage (its usage
    counts only the main loop), else its main-loop usage, else Codex's turn usage. None when the report lacks a count."""
    if not isinstance(usage, dict):
        return None
    if isinstance(usage.get("modelUsage"), dict) and usage["modelUsage"]:
        counts = [model.get(field) if isinstance(model, dict) else None for model in usage["modelUsage"].values()
                  for field in CLAUDE_TOKEN_FIELDS]
    elif isinstance(usage.get("usage"), dict):
        counts = [usage["usage"].get(field) for field in CLAUDE_MAIN_LOOP_FIELDS]
    else:
        counts = [usage.get(field) for field in CODEX_TOKEN_FIELDS]
    if not all(isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in counts):
        return None
    return sum(counts)


def served_papers(stderr) -> tuple:
    """The paper log the wrapper relays on every exit: each paper served as id, version and submission date."""
    papers = []
    for line in stderr.splitlines():
        if not line.startswith("paper="):
            continue
        try:
            paper = json.loads(line.removeprefix("paper="))
        except ValueError:
            continue
        if (isinstance(paper, dict) and isinstance(paper.get("id"), str) and isinstance(paper.get("version"), int)
                and isinstance(paper.get("submitted"), str)):
            papers.append({"id": paper["id"], "version": paper["version"], "submitted": paper["submitted"]})
    return tuple(papers)


def _reply(stdout, papers):
    """The envelope's answer, or the wrapper's reason for withholding it, which the model gets back."""
    try:
        envelope = json.loads(stdout)
    except ValueError:
        envelope = None
    if not (isinstance(envelope, dict) and isinstance(envelope.get("usage"), (dict, type(None)))
            and (isinstance(envelope.get("answer"), str) or isinstance(envelope.get("refused"), str))):
        raise CallFailed("schwarma-ask answered without a readable envelope", papers)
    usage = envelope.get("usage")
    if isinstance(envelope.get("refused"), str):
        raise AnswerRefused(envelope["refused"], usage=usage, tokens=reported_tokens(usage), papers=papers)
    return Reply(envelope["answer"], usage=usage, tokens=reported_tokens(usage), papers=papers)


def _reset_at(stderr):
    for line in stderr.splitlines():
        if line.startswith("reset_at="):
            try:
                reset_at = datetime.fromisoformat(line.removeprefix("reset_at="))
            except ValueError:
                return None
            return reset_at.astimezone(timezone.utc) if reset_at.tzinfo is not None else None
    return None
