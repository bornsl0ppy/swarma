#!/usr/bin/python3 -I
"""Run one research model call: the role and the window are the only arguments and the prompt comes on stdin.

Installed as /usr/local/bin/schwarma-ask (root 0755) and run by the runner through sudo as schwarma-llm, which sudoers
allows per role and window. Standard library only, because schwarma-llm can read neither the repository nor its
virtual environment. The paper server gets the window's own cutoff, /etc/schwarma/windows/<window>/paper.toml.

On success it prints the envelope {"answer", "refused", "usage", "duration_seconds", "papers"} on stdout and exits 0;
an answer over the output bound is withheld, with "answer" null and "refused" saying why, so the runner hands the
reason back to the model. A usage limit exits 75 with reset_at=<UTC ISO time> on stderr, broken credentials exit 77,
anything else exits 1. Every exit relays the papers the paper server served as paper=<json> lines on stderr.
"""
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib

LLM_USER = "schwarma-llm"
ANSWER = 0
FAILURE = 1
USAGE_LIMIT = 75
BROKEN_CREDENTIALS = 77
ANSWER_LIMIT_BYTES = 65_536
EVENT_LIMIT_BYTES = 32 * 1024 * 1024
STDERR_TAIL_BYTES = 64 * 1024
EXIT_GRACE_SECONDS = 5
OVERRIDE_PREFIXES = ("SCHWARMA_", "CODEX_", "OPENAI_", "ANTHROPIC_", "CLAUDE_", "PYTHON", "LD_")
PROVIDER_CLIS = {"openai": "codex", "anthropic": "claude"}
PAPER_TOOL = "search_papers"
WINDOW_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")

# The D23 feature flags, plus every other Codex 0.163.0 feature that adds a tool or loads instructions; the isolation
# checks prove the effective set.
CODEX_DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "view_image", "browser_use", "browser_use_external", "in_app_browser",
    "computer_use", "apps", "plugins", "multi_agent", "hooks", "daemon_auto_start", "sleep_tool", "image_generation",
    "goals", "memories", "tool_suggest", "skill_search", "skill_mcp_dependency_install", "shell_snapshot",
)
CODEX_SETTINGS = (
    'web_search="disabled"', "agents.enabled=false", "tools.experimental_request_user_input.enabled=false",
    "skills.bundled.enabled=false", "skills.include_instructions=false", "project_doc_max_bytes=0",
)
# Codex reads these from CODEX_HOME even with --ignore-user-config.
CODEX_HOME_INSTRUCTIONS = ("AGENTS.md", "AGENTS.override.md")
CODEX_USAGE_LIMIT = re.compile(r"hit your usage limit.*try again at (?P<when>[^.]+)\.\s*$", re.S)
CODEX_BROKEN_CREDENTIALS = ("could not be refreshed", "Please log out and sign in again", "Please sign in again",
                            "401 Unauthorized", "To use Codex with your ChatGPT plan")
CLAUDE_BROKEN_CREDENTIALS = ("authentication_failed", "oauth_org_not_allowed", "account_on_hold",
                             "verification_required", "billing_error")


@dataclass(frozen=True)
class Host:
    """Where the installed pieces live; tests point it at a temporary tree."""
    roles: Path = Path("/etc/schwarma/roles.toml")
    cli_pins: Path = Path("/etc/schwarma/cli-pins.toml")
    claude_token: Path = Path("/etc/schwarma/claude-token")
    codex_models: Path = Path("/etc/schwarma/codex-models.json")
    paper_server: Path = Path("/usr/local/lib/schwarma/paper_server.py")
    windows: Path = Path("/etc/schwarma/windows")
    calls: Path = Path("/var/lib/schwarma-llm/calls")
    python: str = "/usr/bin/python3"
    user: str = LLM_USER


class Refused(Exception):
    exit_code = FAILURE


class CredentialsMissing(Refused):
    exit_code = BROKEN_CREDENTIALS


@dataclass(frozen=True)
class Role:
    name: str
    cli: str
    model: str
    reasoning_effort: str
    knowledge_cutoff: date
    schema: Path
    home: Path
    timeout_seconds: int


@dataclass(frozen=True)
class Pin:
    version: str
    executable: Path
    files: dict


@dataclass(frozen=True)
class CallDirectory:
    """A call's private tree; the CLI runs in the empty workspace and the paper server logs beside it."""
    root: Path

    @property
    def workspace(self):
        return self.root / "workspace"

    @property
    def home(self):
        return self.root / "home"

    @property
    def tmp(self):
        return self.root / "tmp"

    @property
    def paper_log(self):
        return self.root / "papers.jsonl"

    @classmethod
    def create(cls, calls):
        call = cls(Path(tempfile.mkdtemp(prefix="call-", dir=calls)))
        for directory in (call.workspace, call.home, call.tmp):
            directory.mkdir(mode=0o700)
        return call


@dataclass(frozen=True)
class Completed:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    duration_seconds: float
    stopped: str | None = None


@dataclass(frozen=True)
class Outcome:
    exit_code: int
    answer: str | None = None
    usage: dict | None = None
    reset_at: datetime | None = None
    message: str = ""
    refused: str | None = None


def refuse_identity(effective_uid, user):
    if effective_uid == 0:
        raise Refused("refuses to run as root")
    try:
        expected = pwd.getpwnam(user).pw_uid
    except KeyError:
        raise Refused(f"runs as {user}, which does not exist") from None
    if effective_uid != expected:
        raise Refused(f"runs only as {user}")


def refuse_overrides(environ):
    overrides = sorted(name for name in environ if name.startswith(OVERRIDE_PREFIXES))
    if overrides:
        raise Refused(f"refuses environment overrides: {', '.join(overrides)}")


def read_toml(path):
    try:
        return tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise Refused(f"{path} is not readable TOML: {error}") from None


def load_role(path, name) -> Role:
    roles = read_toml(path).get("roles", {})
    if name not in roles:
        raise Refused(f"unknown role {name!r}")
    entry = roles[name]
    try:
        role = Role(name=name, cli=entry["cli"], model=entry["model"], reasoning_effort=entry["reasoning_effort"],
                    knowledge_cutoff=entry["knowledge_cutoff"], schema=Path(entry["schema"]),
                    home=Path(entry["home"]), timeout_seconds=entry["timeout_seconds"])
    except KeyError as missing:
        raise Refused(f"role {name} has no {missing.args[0]}") from None
    if PROVIDER_CLIS.get(name.split(".")[0]) != role.cli:
        raise Refused(f"role {name} cannot run on the {role.cli} CLI")
    if not (isinstance(role.timeout_seconds, int) and role.timeout_seconds > 0
            and isinstance(role.knowledge_cutoff, date) and role.model and role.reasoning_effort):
        raise Refused(f"role {name} needs a model, a reasoning effort, a knowledge cutoff and a positive timeout")
    return role


def paper_cutoff(host, window) -> Path:
    """The window's paper cutoff, which the paper server filters on."""
    if not WINDOW_ID.fullmatch(window):
        raise Refused(f"{window!r} is no window id")
    path = host.windows / window / "paper.toml"
    holdout_start = read_toml(path).get("holdout_start")
    if not isinstance(holdout_start, date) or isinstance(holdout_start, datetime):
        raise Refused(f"{path} needs holdout_start as a TOML date")
    return path


def load_pin(path, cli) -> Pin:
    try:
        entry = read_toml(path)[cli]
        pin = Pin(entry["version"], Path(entry["executable"]),
                  {Path(file["path"]): file["sha256"] for file in entry["files"]})
    except (KeyError, TypeError) as error:
        raise Refused(f"{path} has no usable pin for {cli}: {error!r}") from None
    if pin.executable not in pin.files:
        raise Refused(f"the {cli} pin does not cover its executable")
    return pin


def verify_pin(pin):
    for path, expected in pin.files.items():
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as file:
                for block in iter(lambda: file.read(1 << 20), b""):
                    digest.update(block)
        except OSError as error:
            raise Refused(f"pinned file {path} is unreadable: {error.strerror}") from None
        if digest.hexdigest() != expected:
            raise Refused(f"{path} does not match its pinned sha256")


def read_schema(path):
    try:
        text = Path(path).read_text()
        json.loads(text)
    except (OSError, ValueError) as error:
        raise Refused(f"schema {path} is not readable JSON: {error}") from None
    return text


def read_claude_token(path):
    try:
        token = Path(path).read_text().strip()
    except OSError as error:
        raise CredentialsMissing(f"the Claude token {path} is unreadable: {error.strerror}") from None
    if not token or any(character.isspace() for character in token):
        raise CredentialsMissing(f"the Claude token {path} must hold exactly one token")
    return token


def paper_command(host, call, paper_arguments=()):
    return [host.python, "-I", str(host.paper_server), "--log", str(call.paper_log), *paper_arguments]


def base_environment(call):
    return {"PATH": "/usr/bin:/bin", "HOME": str(call.home), "TMPDIR": str(call.tmp), "TZ": "UTC",
            "LANG": "C.UTF-8"}


def codex_command(role, pin, call, host, paper_arguments=()):
    for name in CODEX_HOME_INSTRUCTIONS:
        if os.path.lexists(role.home / name):
            raise Refused(f"{role.home / name} would reach every prompt; remove it")
    paper = paper_command(host, call, paper_arguments)
    argv = [str(pin.executable), "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
            "--ignore-rules", "-C", str(call.workspace), "--output-schema", str(role.schema), "-m", role.model,
            "-s", "read-only", "-c", f"model_reasoning_effort={json.dumps(role.reasoning_effort)}",
            "-c", f"model_catalog_json={json.dumps(str(host.codex_models))}"]
    for setting in CODEX_SETTINGS:
        argv += ["-c", setting]
    for feature in CODEX_DISABLED_FEATURES:
        argv += ["--disable", feature]
    argv += ["-c", f"mcp_servers.paper.command={json.dumps(paper[0])}",
             "-c", f"mcp_servers.paper.args={json.dumps(paper[1:])}",
             "-c", 'mcp_servers.paper.omit_tools_from=["deferred"]', "-c", "mcp_servers.paper.required=true", "-"]
    environment = base_environment(call) | {"CODEX_HOME": str(role.home), "CODEX_SSH_SKIP_APP_SERVER_BOOT": "true"}
    return argv, environment


def claude_command(role, pin, call, host, token, schema_text, paper_arguments=()):
    paper = paper_command(host, call, paper_arguments)
    servers = {"mcpServers": {"paper": {"type": "stdio", "command": paper[0], "args": paper[1:]}}}
    argv = [str(pin.executable), "-p", "--output-format", "stream-json", "--verbose", "--restricted", "--tools", "",
            "--strict-mcp-config", "--mcp-config", json.dumps(servers),
            "--allowedTools", f"mcp__paper__{PAPER_TOOL}", "--permission-mode", "dontAsk",
            "--disable-slash-commands", "--no-session-persistence",
            "--settings", json.dumps({"switchModelsOnFlag": False}),
            "--model", role.model, "--effort", role.reasoning_effort, "--json-schema", schema_text]
    environment = base_environment(call) | {
        "CLAUDE_CONFIG_DIR": str(role.home), "CLAUDE_CODE_OAUTH_TOKEN": token,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1"}
    return argv, environment


def run_cli(argv, environment, cwd, prompt, timeout_seconds, event_limit=None) -> Completed:
    """Run the CLI in its own process group, bounded in time and in event output, and reap everything it started."""
    event_limit = EVENT_LIMIT_BYTES if event_limit is None else event_limit
    started = time.monotonic()
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               cwd=cwd, env=environment, start_new_session=True)
    threading.Thread(target=_feed, args=(process.stdin, prompt), daemon=True).start()
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    output = {"stdout": bytearray(), "stderr": bytearray()}
    deadline, exited_at, stopped = started + timeout_seconds, None, None
    while selector.get_map():
        now = time.monotonic()
        if now >= deadline:
            stopped = f"the call exceeded its {timeout_seconds} s bound"
            break
        if exited_at is None and process.poll() is not None:
            exited_at = now
        if exited_at is not None and now - exited_at > EXIT_GRACE_SECONDS:
            break
        for key, _ in selector.select(min(deadline - now, 1.0)):
            chunk = os.read(key.fileobj.fileno(), 1 << 16)
            if not chunk:
                selector.unregister(key.fileobj)
                continue
            output[key.data] += chunk
            if key.data == "stderr" and len(output["stderr"]) > 2 * STDERR_TAIL_BYTES:
                del output["stderr"][:-STDERR_TAIL_BYTES]
        if len(output["stdout"]) > event_limit:
            stopped = f"the CLI wrote more than {event_limit} bytes of events"
            break
    _stop_group(process)
    returncode = None if stopped else process.wait()
    selector.close()
    return Completed(returncode, bytes(output["stdout"]), bytes(output["stderr"][-STDERR_TAIL_BYTES:]),
                     time.monotonic() - started, stopped)


def _feed(pipe, prompt):
    try:
        pipe.write(prompt)
        pipe.close()
    except (OSError, ValueError):
        pass


def _stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def events(text):
    parsed = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            parsed.append(event)
    return parsed


def codex_outcome(text, now) -> Outcome:
    answer, usage, completed, failure = None, None, False, None
    for event in events(text):
        kind = event.get("type")
        item = event.get("item") or {}
        if kind == "item.completed" and item.get("type") == "agent_message":
            answer = item.get("text", "")
        elif kind == "turn.completed":
            completed, usage = True, event.get("usage")
        elif kind == "turn.failed":
            failure = (event.get("error") or {}).get("message", "")
        elif kind == "error" and not event.get("message", "").startswith("Reconnecting"):
            failure = failure or event.get("message", "")
    if completed:
        return Outcome(ANSWER, answer or "", usage)
    if failure is None:
        return Outcome(FAILURE, message="Codex ended without finishing the turn")
    limited = CODEX_USAGE_LIMIT.search(failure)
    if limited:
        return _usage_limit(_codex_reset(limited["when"].strip(), now), now, failure)
    if any(marker in failure for marker in CODEX_BROKEN_CREDENTIALS):
        return Outcome(BROKEN_CREDENTIALS, message=failure)
    return Outcome(FAILURE, message=failure)


def _codex_reset(when, now):
    """Codex prints the reset in local time, which TZ=UTC makes UTC, without the date when it is today."""
    when = re.sub(r"(\d)(st|nd|rd|th),", r"\1,", when)
    for form in ("%I:%M %p", "%b %d, %Y %I:%M %p"):
        try:
            parsed = datetime.strptime(when, form)
        except ValueError:
            continue
        if form == "%I:%M %p":
            parsed = datetime.combine(now.date(), parsed.time())
        return parsed.replace(tzinfo=timezone.utc)
    return None


def claude_outcome(text, now) -> Outcome:
    result, reset, credential_error, attempted = None, None, None, None
    for event in events(text):
        kind = event.get("type")
        if kind == "result":
            result = event
        elif kind == "rate_limit_event":
            info = event.get("rate_limit_info") or {}
            if info.get("status") == "rejected":
                reset = info.get("resetsAt", reset)
        elif kind == "assistant":
            if event.get("error") in CLAUDE_BROKEN_CREDENTIALS:
                credential_error = event.get("error")
            info = (event.get("api_error_params") or {}).get("rate_limit_info") or {}
            reset = info.get("resetsAt", reset)
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use" and block.get("name") == "StructuredOutput":
                    attempted = block.get("input")
    if result is None:
        return Outcome(FAILURE, message="Claude Code ended without a result")
    message = str(result.get("result") or "; ".join(result.get("errors") or ()) or result.get("subtype", ""))
    usage = {key: result[key] for key in ("usage", "modelUsage") if result.get(key) is not None} or None
    if result.get("api_error") == "usage_limit_reached":
        reset_at = datetime.fromtimestamp(reset, timezone.utc) if isinstance(reset, (int, float)) else None
        return _usage_limit(reset_at, now, message)
    if credential_error or result.get("api_error_status") in (401, 403):
        return Outcome(BROKEN_CREDENTIALS, message=message)
    if result.get("subtype") == "success" and not result.get("is_error"):
        structured = result.get("structured_output")
        if structured is None:
            return Outcome(ANSWER, result.get("result") or "", usage)
        return Outcome(ANSWER, _compact(structured), usage)
    if result.get("subtype") == "error_max_structured_output_retries":
        return Outcome(ANSWER, "" if attempted is None else _compact(attempted), usage)
    return Outcome(FAILURE, message=message)


def _usage_limit(reset_at, now, message):
    if reset_at is None or reset_at <= now:
        return Outcome(FAILURE, message=f"usage limit without a future reset time: {message}")
    return Outcome(USAGE_LIMIT, reset_at=reset_at, message=message)


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def served_papers(path):
    papers = []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return papers
    for line in lines:
        try:
            paper = json.loads(line)
        except ValueError:
            continue
        if (isinstance(paper, dict) and isinstance(paper.get("id"), str) and isinstance(paper.get("version"), int)
                and isinstance(paper.get("submitted"), str)):
            papers.append({"id": paper["id"], "version": paper["version"], "submitted": paper["submitted"]})
    return papers


@dataclass(frozen=True)
class Call:
    outcome: Outcome
    duration_seconds: float = 0.0
    papers: tuple = ()
    events: str = ""


def ask(role, prompt, host, now=None, paper_arguments=()) -> Call:
    """Run one call in a fresh call directory and delete it afterwards, whatever happened."""
    pin = load_pin(host.cli_pins, role.cli)
    verify_pin(pin)
    schema_text = read_schema(role.schema)
    token = read_claude_token(host.claude_token) if role.cli == "claude" else None
    call = CallDirectory.create(host.calls)
    try:
        if role.cli == "codex":
            argv, environment = codex_command(role, pin, call, host, paper_arguments)
            classify = codex_outcome
        else:
            argv, environment = claude_command(role, pin, call, host, token, schema_text, paper_arguments)
            classify = claude_outcome
        completed = run_cli(argv, environment, call.workspace, prompt, role.timeout_seconds)
    finally:
        papers = tuple(served_papers(call.paper_log))
        shutil.rmtree(call.root, ignore_errors=True)
    text = completed.stdout.decode(errors="replace")
    if completed.stopped:
        return Call(Outcome(FAILURE, message=completed.stopped), completed.duration_seconds, papers, text)
    try:
        outcome = classify(text, now or datetime.now(timezone.utc))
    except (AttributeError, TypeError, ValueError) as error:
        outcome = Outcome(FAILURE, message=f"unreadable {role.cli} events: {error!r}")
    if outcome.exit_code == FAILURE and not outcome.message:
        outcome = Outcome(FAILURE, message=completed.stderr.decode(errors="replace").strip()[-2000:])
    if outcome.exit_code == ANSWER and len(outcome.answer.encode()) > ANSWER_LIMIT_BYTES:
        outcome = Outcome(ANSWER, usage=outcome.usage, refused=f"the answer is {len(outcome.answer.encode()):,} bytes; "
                                                               f"an answer may hold at most {ANSWER_LIMIT_BYTES:,}")
    return Call(outcome, completed.duration_seconds, papers, text)


def main(argv=None, environ=None, stdin=None, stdout=None, stderr=None, host=Host(), effective_uid=None,
         now=None) -> int:
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    stdin, stdout, stderr = stdin or sys.stdin.buffer, stdout or sys.stdout, stderr or sys.stderr
    try:
        refuse_identity(os.geteuid() if effective_uid is None else effective_uid, host.user)
        if len(argv) != 3:
            raise Refused("takes exactly two arguments, the role and the window")
        refuse_overrides(environ)
        role = load_role(host.roles, argv[1])
        cutoff = paper_cutoff(host, argv[2])
        prompt = stdin.read()
        if not prompt.strip():
            raise Refused("the prompt on stdin is empty")
        call = ask(role, prompt, host, now, paper_arguments=("--config", str(cutoff)))
    except Refused as refusal:
        call = Call(Outcome(refusal.exit_code, message=str(refusal)))
    outcome = call.outcome
    for paper in call.papers:
        stderr.write(f"paper={json.dumps(paper, sort_keys=True)}\n")
    if outcome.exit_code == ANSWER:
        stdout.write(json.dumps({"answer": outcome.answer, "refused": outcome.refused, "usage": outcome.usage,
                                 "duration_seconds": round(call.duration_seconds, 3),
                                 "papers": list(call.papers)}) + "\n")
    elif outcome.exit_code == USAGE_LIMIT:
        stderr.write(f"reset_at={outcome.reset_at.strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
    if outcome.message and outcome.exit_code != ANSWER:
        stderr.write(f"schwarma-ask: {outcome.message}\n")
    stdout.flush()
    stderr.flush()
    return outcome.exit_code


if __name__ == "__main__":
    sys.exit(main())
