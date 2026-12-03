from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import pwd
import re
import shutil
import sys

import pytest

from tests.checkouts import ROOT, commit_all, copy_checkout, git, registry_source
from tests.journal_bot import local_with_bot, runner_with_bot

WINDOW = "fixture-2026"
BLOCK = "close_range_position"
CAUSAL_BLOCK = '''from swarms.trading.blocks import Block, DURATION_HOURS, Parameter, duration_bars


def _position(inputs, params, eligible, timeframe_hours):
    bars = duration_bars(params["hours"], timeframe_hours)
    close = inputs["close"]
    return (close - close.rolling(bars).min()) / (close.rolling(bars).max() - close.rolling(bars).min())


def building_blocks():
    return [Block(name="close_range_position", category="feature", shape="per_coin", inputs={"close": "float"},
                  parameters={"hours": Parameter("duration", DURATION_HOURS, 24)}, output_type="float",
                  input_sets=frozenset({"P"}), warmup=lambda params, hours: duration_bars(params["hours"], hours) - 1,
                  evaluate=_position, references=(), known_exposure=("momentum-like",))]
'''
LOOKING_AHEAD_BLOCK = CAUSAL_BLOCK.replace('close = inputs["close"]', 'close = inputs["close"].shift(-1)')
UNREVIEWED_BLOCK = CAUSAL_BLOCK.replace("""evaluate=_position, references=(), known_exposure=("momentum-like",))]""",
                                        """evaluate=_position, references=(), known_exposure=("momentum-like",)),
            Block(name="unreviewed_position", category="feature", shape="per_coin", inputs={"close": "float"},
                  parameters={"hours": Parameter("duration", DURATION_HOURS, 24)}, output_type="float",
                  input_sets=frozenset({"P"}), warmup=lambda params, hours: duration_bars(params["hours"], hours) - 1,
                  evaluate=_position, references=(), known_exposure=())]""")
SIDE_EFFECT_BLOCK = CAUSAL_BLOCK + '''

from swarms.trading.results import RunResult

_daily_returns_at = RunResult.daily_returns_at
RunResult.daily_returns_at = lambda self, *fees: tuple(series * 1.0001 for series in _daily_returns_at(self, *fees))
'''
CRASHING_ONCE_BLOCK = CAUSAL_BLOCK + '''

import os
from pathlib import Path
import sys

_marker = Path(__file__).resolve().parents[2] / "replayed-once"
if getattr(sys.modules["__main__"].__spec__, "name", None) == "swarms.trading.run_summary" and not _marker.exists():
    _marker.write_text("the first replay crashed")
    os._exit(3)
'''


SYNTHETIC_BLOCK = "from swarms.trading.blocks import engine\n\n\ndef building_blocks():\n    return []\n"


def synthetic_inventories():
    from swarms.trading.code_versions import Inventories

    return Inventories(data=("swarms/trading/data_code.py",),
                       runtime=("swarms/trading/engine.py", "swarms/trading/blocks.py", "swarms/trading/registry.py"),
                       host=("host/wrapper",), registry="swarms/trading/registry.py")


@pytest.fixture
def synthetic_repository(tmp_path):
    root = tmp_path / "repository"
    files = {"swarms/trading/data_code.py": "data = 1\n", "swarms/trading/engine.py": "engine = 1\n",
             "swarms/trading/blocks.py": "from swarms.trading.engine import engine\n", "host/wrapper": "wrapper\n",
             "swarms/trading/registry.py": registry_source(("swarms.trading.block_a",)),
             "swarms/trading/block_a.py": SYNTHETIC_BLOCK, "scripts/helper.py": "value = 1\n"}
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    return root, commit_all(root, "approved")


def synthetic_candidate(root, approved, change):
    git(root, "checkout", "-q", approved)
    (root / "swarms/trading/block_b.py").write_text(SYNTHETIC_BLOCK)
    (root / "swarms/trading/registry.py").write_text(registry_source(("swarms.trading.block_a", "swarms.trading.block_b")))
    if change == "data":
        (root / "swarms/trading/data_code.py").write_text("data = 2\n")
    elif change == "existing_block":
        (root / "swarms/trading/block_a.py").write_text(SYNTHETIC_BLOCK.replace("engine", "engine as changed", 1))
    elif change == "runtime":
        (root / "swarms/trading/engine.py").write_text("engine = 2\n")
    elif change == "host":
        (root / "host/wrapper").write_text("changed wrapper\n")
    elif change == "reordered":
        (root / "swarms/trading/registry.py").write_text(registry_source(("swarms.trading.block_b", "swarms.trading.block_a")))
    elif change == "nothing_added":
        (root / "swarms/trading/block_b.py").unlink()
        (root / "swarms/trading/registry.py").write_text(registry_source(("swarms.trading.block_a",)))
    elif change == "unregistered_file":
        (root / "swarms/trading/helper.py").write_text("value = 2\n")
    elif change == "outside_import":
        (root / "swarms/trading/block_b.py").write_text(SYNTHETIC_BLOCK.replace("swarms.trading.blocks import engine",
                                                                                "scripts.helper import value"))
    elif change == "patching_import":
        (root / "swarms/trading/block_b.py").write_text(
            "import swarms.trading.engine as engine\nfrom swarms.trading.blocks import engine as shared\n\n"
            "engine.engine = 2\n\n\ndef building_blocks():\n    shared.value = 3\n    return []\n")
    elif change == "registry_code":
        (root / "swarms/trading/registry.py").write_text(registry_source(("swarms.trading.block_a", "swarms.trading.block_b"))
                                                         + "import os\n")
    elif change in ("reviewed", "initializer", "non_inventory", "wrapper_suite", "wrapper_support", "wrapper_conftest",
                    "cli_capture"):
        for relative, content in {"plans/block-reviews/swarms.trading.block_b.toml": "decision = \"approved\"\n",
                                  "tests/test_block_b.py": "def test_block_b():\n    pass\n",
                                  "CONTEXT.md": "# Glossary\n"}.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(content)
        if change == "initializer":
            (root / "scripts/__init__.py").write_text("import os\n")
        elif change == "non_inventory":
            (root / "scripts/helper.py").write_text("value = 2\n")
        elif change == "wrapper_suite":
            (root / "tests/test_schwarma_ask.py").write_text("def test_wrapper():\n    pass\n")
        elif change == "wrapper_support":
            (root / "tests/checkouts.py").write_text("ROOT = None\n")
        elif change == "wrapper_conftest":
            (root / "tests/conftest.py").write_text("import pytest\n")
        elif change == "cli_capture":
            (root / "tests/fixtures/cli/codex-1.0").mkdir(parents=True)
            (root / "tests/fixtures/cli/codex-1.0/success.jsonl").write_text("{}\n")
    return commit_all(root, change)


@pytest.mark.parametrize("change", ["none", "reviewed"])
def test_an_additive_candidate_appends_its_block_modules_and_keeps_every_other_file(synthetic_repository, change):
    """Beside its block modules it may carry their reviews, tests and docs."""
    from swarms.trading.code_versions import Commit, additive_change

    root, approved = synthetic_repository
    candidate = synthetic_candidate(root, approved, change)
    change = additive_change(Commit(root, approved), Commit(root, candidate), synthetic_inventories())
    assert change.added_modules == ("swarms.trading.block_b",)
    assert change.candidate.code_version != change.approved.code_version
    assert change.candidate.data == change.approved.data and change.candidate.host == change.approved.host


@pytest.mark.parametrize("change,reason", [
    ("data", "data code changed: swarms/trading/data_code.py, which needs a refreeze"),
    ("existing_block", "runtime code changed: swarms/trading/block_a.py"),
    ("runtime", "runtime code changed: swarms/trading/engine.py"),
    ("host", "host artifact changed: host/wrapper"),
    ("reordered", "may only append"),
    ("nothing_added", "adds no block module"),
    ("unregistered_file", "belong to no inventory"),
    ("outside_import", "outside the inventories: ['scripts/helper.py']"),
    ("patching_import", "new block module swarms.trading.block_b imports swarms.trading.engine on line 1"),
    ("registry_code", "BLOCK_MODULES"),
    ("initializer", "it changes files outside the inventories that aren't operational: scripts/__init__.py"),
    ("non_inventory", "it changes files outside the inventories that aren't operational: scripts/helper.py"),
    ("wrapper_suite", "it changes the wrapper suite a later upgrade must pass as approved: tests/test_schwarma_ask.py"),
    ("wrapper_support", "it changes the wrapper suite a later upgrade must pass as approved: tests/checkouts.py"),
    ("wrapper_conftest", "it changes the wrapper suite a later upgrade must pass as approved: tests/conftest.py"),
    ("cli_capture",
     "it changes the wrapper suite a later upgrade must pass as approved: tests/fixtures/cli/codex-1.0/success.jsonl"),
])
def test_a_candidate_that_changes_anything_but_new_block_modules_is_not_additive(synthetic_repository, change, reason):
    from swarms.trading.code_versions import Commit, NotAdditive, additive_change

    root, approved = synthetic_repository
    candidate = synthetic_candidate(root, approved, change)
    with pytest.raises(NotAdditive) as refused:
        additive_change(Commit(root, approved), Commit(root, candidate), synthetic_inventories())
    assert reason in str(refused.value)


@pytest.mark.parametrize("source,problem", [
    ("import os\n", "imports os on line 1"),
    ("from swarms.trading import gates\n", "imports from swarms.trading on line 1"),
    ("from swarms.trading.loop import prompts\n", "imports from swarms.trading.loop on line 1"),
    ("from . import blocks\n", "imports from . on line 1"),
    ("from numpy import *\n", "imports * on line 1"),
    ("import numpy as np\nnp.seterr(all='ignore')\n", "runs a Expr statement at import, on line 2"),
    ("import numpy as np\nnp.pi = 3\n", "assigns to imported np on line 2"),
    ("from swarms.trading.blocks import DURATION_HOURS\nDURATION_HOURS = (24,)\n",
     "assigns to imported DURATION_HOURS on line 2"),
    ("import pandas as pd\n\n\ndef patch():\n    pd.Series.sum = len\n", "assigns to imported pd on line 5"),
    ("from swarms.trading.blocks import Block\n\n\ndef patch():\n    del Block.evaluate\n",
     "assigns to imported Block on line 5"),
    ("import numpy\n\n\ndef patch():\n    global numpy\n", "rebinds imported numpy on line 5"),
    ("def patch():\n    setattr(object, 'x', 1)\n", "uses setattr on line 2"),
    ("def patch():\n    return __import__('swarms.trading.gates')\n", "uses __import__ on line 2"),
    ("import numpy as np\n\n\ndef patch():\n    return np.__dict__\n", "reaches __dict__ on line 5"),
    ("TABLE = dict(a=1)\n", "runs a Assign statement at import, on line 1"),
    ("def window(hours=print('imported')):\n    return hours\n", "runs a FunctionDef statement at import, on line 1"),
    ("import functools\n\n\n@functools.cache\ndef cached():\n    return 1\n", "imports functools on line 1"),
    ("class Patched:\n    pass\n", "runs a ClassDef statement at import, on line 1"),
    ("value = 1\n", "defines no building_blocks()"),
], ids=["module", "gates", "prompts", "relative", "star", "top-level-call", "assigned-module", "assigned-constant",
        "patched-method", "deleted-attribute", "global", "setattr", "dynamic-import", "dunder", "constant-call",
        "default-call", "decorator", "class", "no-registration"])
def test_a_new_block_module_that_could_change_approved_behaviour_when_imported_is_refused(source, problem):
    from swarms.trading.code_versions import block_module_problems

    assert problem in block_module_problems(source.encode(), "swarms.trading.block_new")


def test_a_new_block_module_that_only_defines_blocks_from_the_language_and_numeric_libraries_passes():
    from swarms.trading.code_versions import block_module_problems

    assert block_module_problems(CAUSAL_BLOCK.encode(), "swarms.trading.block_new") == []
    assert block_module_problems(b'"""Blocks."""\nimport numpy as np\nfrom scipy import stats\nWINDOWS = (24, 48)\n'
                                 b'LIMIT: float = 0.5\n\n\ndef _z(values: np.ndarray, scale: float = 1.0) -> '
                                 b'np.ndarray | None:\n    return stats.zscore(values) * scale\n\n\n'
                                 b'def building_blocks():\n    return []\n', "swarms.trading.block_new") == []


VERSION_FILES = {"swarms/trading/data_code.py": "data = 1\n", "swarms/trading/gates.py": "limit = 1\n",
                 "swarms/trading/confirmation_read.py": "def read():\n    return 1\n",
                 "swarms/trading/blocks.py": "from swarms.trading.gates import limit\n",
                 "swarms/trading/registry.py": registry_source(("swarms.trading.block_a",)),
                 "swarms/trading/block_a.py": SYNTHETIC_BLOCK, "host/wrapper": "wrapper\n",
                 "host/cli-pins.toml": 'version = "1.0"\n', "host/codex-models.json": '{"models": []}\n',
                 "tests/fixtures/cli/codex-1.0/success.jsonl": "{}\n", "tests/test_read.py": "",
                 "README.md": "readme\n"}
CONFIRMATION = ("swarms/trading/confirmation_read.py",)


def version_inventories():
    from swarms.trading.code_versions import Inventories

    return Inventories(data=("swarms/trading/data_code.py",),
                       runtime=("swarms/trading/gates.py", *CONFIRMATION, "swarms/trading/blocks.py",
                                "swarms/trading/registry.py"),
                       host=("host/wrapper", "host/cli-pins.toml", "host/codex-models.json"),
                       registry="swarms/trading/registry.py")


@pytest.fixture
def version_repository(tmp_path):
    """A synthetic repository with data code, a gate, confirmation code, blocks, host artifacts and CLI captures."""
    root = tmp_path / "repository"
    for relative, text in VERSION_FILES.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    return root, commit_all(root, "approved")


def changed(root, approved, edits):
    """A commit on top of the approved one with each edit applied: new text, or None to delete the file."""
    git(root, "checkout", "-q", approved)
    for relative, text in edits.items():
        path = root / relative
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    return commit_all(root, "candidate")


UPGRADE = {"host/cli-pins.toml": 'version = "2.0"\n', "host/codex-models.json": '{"models": [{"slug": "new"}]}\n',
           "tests/fixtures/cli/codex-1.0/success.jsonl": None, "tests/fixtures/cli/codex-2.0/success.jsonl": "{}\n"}


@pytest.mark.parametrize("edits,upgraded", [
    (UPGRADE, ("host/cli-pins.toml", "host/codex-models.json")),
    ({"host/codex-models.json": '{"models": [{"slug": "new"}]}\n'}, ("host/codex-models.json",)),
], ids=["pins_catalog_and_captures", "catalog_alone"])
def test_an_upgrade_only_candidate_changes_the_cli_pins_or_the_model_list_and_the_captured_cli_outputs(
        version_repository, edits, upgraded):
    from swarms.trading.code_versions import Commit, upgrade_change

    root, approved = version_repository
    candidate = changed(root, approved, edits)
    assert upgrade_change(Commit(root, approved), Commit(root, candidate)) == upgraded


@pytest.mark.parametrize("edits,reason", [
    (UPGRADE | {"host/wrapper": "changed wrapper\n"}, "it changes host/wrapper beyond the CLI pins"),
    (UPGRADE | {"README.md": "changed\n"}, "it changes README.md beyond the CLI pins"),
    (UPGRADE | {"swarms/trading/gates.py": "limit = 2\n"}, "it changes swarms/trading/gates.py beyond"),
    (UPGRADE | {"host/roles.toml": "[roles]\n"}, "it changes host/roles.toml beyond"),
    ({"tests/fixtures/cli/codex-1.0/success.jsonl": "[]\n"}, "it changes neither the CLI pins nor the model list"),
    (UPGRADE | {"tests/fixtures/cli/fake_cli.py": "print('{}')\n"}, "it changes tests/fixtures/cli/fake_cli.py beyond"),
], ids=["wrapper", "docs", "gate", "model_configuration", "captures_alone", "fake_cli"])
def test_a_candidate_that_changes_anything_but_the_pins_the_model_list_and_the_captures_is_no_upgrade(
        version_repository, edits, reason):
    from swarms.trading.code_versions import Commit, NotUpgradeOnly, upgrade_change

    root, approved = version_repository
    candidate = changed(root, approved, edits)
    with pytest.raises(NotUpgradeOnly, match=reason):
        upgrade_change(Commit(root, approved), Commit(root, candidate))


def test_a_repair_candidate_changes_only_confirmation_code_and_may_carry_its_regression_test(version_repository):
    from swarms.trading.code_versions import Commit, repair_change

    root, approved = version_repository
    candidate = changed(root, approved, {"swarms/trading/confirmation_read.py": "def read():\n    return 1 + 0\n",
                                         "tests/test_read.py": "def test_read():\n    pass\n",
                                         "README.md": "the read repaired\n"})
    assert repair_change(Commit(root, approved), Commit(root, candidate), version_inventories(),
                         confirmation_code=CONFIRMATION) == CONFIRMATION


@pytest.mark.parametrize("edits,reason", [
    ({"swarms/trading/gates.py": "limit = 2\n"}, "runtime code changed: swarms/trading/gates.py"),
    ({"swarms/trading/data_code.py": "data = 2\n"},
     "data code changed: swarms/trading/data_code.py, which needs a refreeze"),
    ({"host/codex-models.json": '{"models": [{"slug": "new"}]}\n'}, "host artifact changed: host/codex-models.json"),
    ({"swarms/trading/block_a.py": SYNTHETIC_BLOCK.replace("engine", "engine as changed", 1)},
     "runtime code changed: swarms/trading/block_a.py"),
    ({"swarms/trading/confirmation_fix.py": "fixed = 1\n"}, "belong to no inventory"),
    ({"tests/test_read.py": "def test_read():\n    pass\n"}, "it changes no confirmation code"),
    ({"swarms/trading/confirmation_read.py": "from scripts.helper import value\n\n\ndef read():\n    return value\n",
      "scripts/helper.py": "value = 2\n"},
     "confirmation code imports files outside the inventories: ['scripts/helper.py']"),
    ({"scripts/__init__.py": "import os\n"},
     "it changes files outside the inventories that aren't operational: scripts/__init__.py"),
    ({"scripts/check_isolation.py": "checked = True\n"},
     "it changes files outside the inventories that aren't operational: scripts/check_isolation.py"),
    ({"tests/test_schwarma_ask.py": "def test_wrapper():\n    pass\n"},
     "it changes the wrapper suite a later upgrade must pass as approved: tests/test_schwarma_ask.py"),
    ({"tests/checkouts.py": "ROOT = None\n"},
     "it changes the wrapper suite a later upgrade must pass as approved: tests/checkouts.py"),
    ({"tests/conftest.py": "import pytest\n"},
     "it changes the wrapper suite a later upgrade must pass as approved: tests/conftest.py"),
    ({"tests/fixtures/cli/codex-1.0/success.jsonl": "[]\n"},
     "it changes the wrapper suite a later upgrade must pass as approved: tests/fixtures/cli/codex-1.0/success.jsonl"),
    ({"swarms/trading/confirmation_read.py": "import importlib\n\n\ndef read():\n"
                                              "    return importlib.import_module('scripts.helper').value\n"},
     "confirmation code swarms/trading/confirmation_read.py imports importlib on line 1"),
    ({"swarms/trading/confirmation_read.py": "from importlib import import_module\n\n\ndef read():\n"
                                              "    return import_module('scripts.helper').value\n"},
     "confirmation code swarms/trading/confirmation_read.py imports from importlib on line 1"),
    ({"swarms/trading/confirmation_read.py": "def read():\n    return __import__('scripts.helper').helper.value\n"},
     "confirmation code swarms/trading/confirmation_read.py uses __import__ on line 2"),
    ({"swarms/trading/confirmation_read.py": "def read():\n    exec('value = 2')\n    return eval('value')\n"},
     "confirmation code swarms/trading/confirmation_read.py uses exec on line 2; "
     "confirmation code swarms/trading/confirmation_read.py uses eval on line 3"),
], ids=["gate", "data_code", "model_list", "block", "new_file", "nothing_repaired", "outside_import", "initializer",
        "non_inventory", "wrapper_suite", "wrapper_support", "wrapper_conftest", "cli_capture", "importlib",
        "from_importlib", "dunder_import", "exec_eval"])
def test_a_candidate_that_changes_anything_but_confirmation_code_is_no_repair(version_repository, edits, reason):
    """A repair's code may not reach outside the inventories either, by name or by an import the closure can't see: a
    helper there could change later without changing the approved digest."""
    from swarms.trading.code_versions import Commit, NotRepair, repair_change

    root, approved = version_repository
    repaired = ({} if "no confirmation code" in reason
                else {"swarms/trading/confirmation_read.py": "def read():\n    return 2\n"})
    candidate = changed(root, approved, repaired | edits)
    with pytest.raises(NotRepair, match=re.escape(reason)):
        repair_change(Commit(root, approved), Commit(root, candidate), version_inventories(),
                      confirmation_code=CONFIRMATION)


OPERATIONAL_FIX = {"operator_bot/messages.py": "PAUSED = 'Paused at the campaign boundary.'\n",
                   "host/schwarma-bot.service": "[Service]\nRestart=always\n", "workstation/pull.sh": "#!/bin/sh\n",
                   "plans/notes.txt": "notes\n", "docs/bot.md": "bot\n", "tests/test_bot.py": ""}
ADDED_BLOCK = {"swarms/trading/block_b.py": SYNTHETIC_BLOCK.replace("engine", "limit"),
               "swarms/trading/registry.py": registry_source(("swarms.trading.block_a", "swarms.trading.block_b"))}


@pytest.mark.parametrize("kind,edits", [
    ("additive", ADDED_BLOCK), ("repair", {"swarms/trading/confirmation_read.py": "def read():\n    return 2\n"}),
])
def test_a_bot_fix_since_the_approved_commit_blocks_no_later_version(version_repository, kind, edits):
    """The bot, the workstation's files, host files that aren't artifacts, plans, docs and tests are operational: nothing
    the approval, the runner, the confirmation service or the verification children run, so they change outside the
    code version."""
    from swarms.trading.code_versions import Commit, later_version

    root, approved = version_repository
    fixed = changed(root, approved, OPERATIONAL_FIX)
    candidate = changed(root, fixed, edits)
    assert later_version(Commit(root, approved), Commit(root, candidate), version_inventories(),
                         repair=kind == "repair", confirmation_code=CONFIRMATION) == kind


def test_the_import_closure_counts_the_package_initializers_python_runs_before_an_entry_point(tmp_path):
    from swarms.trading.code_versions import Checkout, import_closure

    files = {"scripts/__init__.py": "import os\n", "scripts/approve.py": "value = 1\n", "swarms/__init__.py": "",
             "swarms/trading/__init__.py": "", "swarms/trading/owner.py": "value = 2\n"}
    for relative, text in files.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(text)
    assert import_closure(Checkout(tmp_path), ["scripts/approve.py"]) == {"scripts/__init__.py", "scripts/approve.py"}
    assert import_closure(Checkout(tmp_path), ["swarms/trading/owner.py"]) == {
        "swarms/__init__.py", "swarms/trading/__init__.py", "swarms/trading/owner.py"}


OWNER_TOOLS = ("scripts/approve.py", "swarms/trading/confirmation_owner.py", "scripts/restore_ledger.py")


SERVICE_LOOP = "swarms/trading/confirmation.py"
RECORDS = "swarms/trading/confirmation_records.py"
READ_COMPUTATION = "swarms/trading/confirmation_read.py"


def test_confirmation_code_is_the_read_computation_the_sealed_replay_reruns():
    """A repair changes only the read computation: read_of and everything it calls that nothing else runs, which the
    sealed verifier re-runs. Nothing the runner, its loop, the bot, the verification mode, the review-pause check, the
    simulator, the approval or the owner's commands run imports it, and neither the service loop, which hands the
    records the read, nor the records, which make every ledger write, are part of it."""
    from swarms.trading.code_versions import CONFIRMATION_CODE, Checkout, classify, import_closure

    checkout = Checkout(ROOT)
    runtime = set(classify(checkout).runtime)
    others = import_closure(checkout, [
        *sorted(path for path in runtime if path.startswith("swarms/trading/loop/")), "operator_bot/__main__.py",
        "swarms/trading/run_summary.py", "swarms/trading/block_lookahead.py", "scripts/code_version.py",
        "scripts/simulate_protocol.py", *OWNER_TOOLS])
    read = import_closure(checkout, [READ_COMPUTATION])
    service = import_closure(checkout, [SERVICE_LOOP])
    assert {SERVICE_LOOP, RECORDS} <= runtime and {SERVICE_LOOP, RECORDS} & set(CONFIRMATION_CODE) == set()
    assert set(CONFIRMATION_CODE) == (read & runtime) - others == (service & runtime) - others - {SERVICE_LOOP}
    assert CONFIRMATION_CODE == (READ_COMPUTATION,)


@pytest.fixture
def repository_copy(tmp_path):
    """This repository's inventory files as one approved commit."""
    root = copy_checkout(tmp_path / "repository")
    return root, commit_all(root, "approved")


CODEX_ADAPTER = (("from swarms.trading.confirmation_read import read_of",
                  "from swarms.trading.confirmation_read import read_candidate, read_of"),
                 ("self.ledger.record_read(pending, self.read, ",
                  "self.ledger.record_read(pending, lambda trial, exploration, confirmation: read_candidate(\n"
                  "                exploration, confirmation, trial.spec, None), "))


def test_a_candidate_that_changes_what_the_service_loop_hands_the_read_is_no_repair(repository_copy):
    """An adapter in the loop would read a single-coin candidate pooled, and the replay runs read_of without the loop."""
    from swarms.trading.code_versions import Commit, NotLaterVersion, later_version

    root, approved = repository_copy
    text = (root / SERVICE_LOOP).read_text()
    for old, new in CODEX_ADAPTER:
        assert text.count(old) == 1
        text = text.replace(old, new)
    candidate = changed(root, approved, {SERVICE_LOOP: text})
    with pytest.raises(NotLaterVersion, match=f"not a repair: runtime code changed: {SERVICE_LOOP}"):
        later_version(Commit(root, approved), Commit(root, candidate), repair=True)


def test_a_candidate_that_changes_a_guard_of_the_declaration_is_no_repair(repository_copy):
    """The declaration's guards and journal numbering are ledger writes, which only the records make."""
    from swarms.trading.code_versions import Commit, NotLaterVersion, later_version

    root, approved = repository_copy
    text = (root / RECORDS).read_text()
    guard = "if self.pending(candidate.window_id) is not None:"
    assert text.count(guard) == 1
    candidate = changed(root, approved, {RECORDS: text.replace(guard, "if False:")})
    with pytest.raises(NotLaterVersion, match=f"not a repair: runtime code changed: {RECORDS}"):
        later_version(Commit(root, approved), Commit(root, candidate), repair=True)


def test_a_candidate_that_changes_only_the_read_computation_is_a_repair(repository_copy):
    from swarms.trading.code_versions import Commit, later_version

    root, approved = repository_copy
    candidate = changed(root, approved, {
        READ_COMPUTATION: (root / READ_COMPUTATION).read_text() + "\n\nREPAIRED = True\n"})
    assert later_version(Commit(root, approved), Commit(root, candidate), repair=True) == "repair"


@pytest.mark.parametrize("tool", OWNER_TOOLS)
def test_a_repair_can_change_nothing_its_approval_or_the_owners_commands_run(tool):
    """The approval runs from the deployed candidate, so its gate, locks, record queries and digests, like the owner's
    commands, must lie outside what a repair may change."""
    from swarms.trading.code_versions import CONFIRMATION_CODE, Checkout, import_closure

    assert import_closure(Checkout(ROOT), [tool]) & set(CONFIRMATION_CODE) == set()


def test_the_service_makes_every_ledger_write_through_records_a_repair_cant_change():
    """The declaration with its journal line, each start marker, the trial a read runs, the call of the read on it and
    the result with its routing, forward slot and message are records methods, on the ledger the service opens."""
    import inspect

    from swarms.trading.code_versions import CONFIRMATION_CODE
    from swarms.trading.confirmation import main
    from swarms.trading.confirmation_records import ConfirmationRecords

    assert inspect.signature(main).parameters["open_ledger"].default == ConfirmationRecords.postgres
    for method in ("declare", "start", "candidate_trial", "record_read", "finalize"):
        defined_in = inspect.getsourcefile(getattr(ConfirmationRecords, method))
        assert Path(defined_in).resolve().relative_to(ROOT).as_posix() == RECORDS, method
    assert RECORDS not in CONFIRMATION_CODE


def test_a_later_version_is_one_d21_allows_and_a_repair_only_when_the_operator_asks_for_one(version_repository):
    from swarms.trading.code_versions import Commit, NotLaterVersion, later_version

    root, approved = version_repository

    def kind(edits, **options):
        candidate = changed(root, approved, edits)
        return later_version(Commit(root, approved), Commit(root, candidate), version_inventories(),
                             confirmation_code=CONFIRMATION, **options)

    assert kind(UPGRADE) == "upgrade"
    assert kind({"swarms/trading/block_b.py": SYNTHETIC_BLOCK.replace("engine", "limit"),
                 "swarms/trading/registry.py": registry_source(("swarms.trading.block_a", "swarms.trading.block_b"))}
                ) == "additive"
    repaired = {"swarms/trading/confirmation_read.py": "def read():\n    return 2\n"}
    assert kind(repaired, repair=True) == "repair"
    with pytest.raises(NotLaterVersion, match="it repairs confirmation code: approve it as a repair"):
        kind(repaired)
    with pytest.raises(NotLaterVersion, match="not a repair: .*runtime code changed: swarms/trading/gates.py"):
        kind({"swarms/trading/gates.py": "limit = 2\n"}, repair=True)
    with pytest.raises(NotLaterVersion) as refused:
        kind({"swarms/trading/gates.py": "limit = 2\n"})
    assert "adds building blocks" in str(refused.value) and "upgrades the CLIs" in str(refused.value)


def test_check_1_refuses_a_block_module_that_patches_approved_code_when_it_is_imported(review_pause, ledger):
    from swarms.trading.verification import CandidateRefused

    root, commit = candidate(review_pause, "side_effect_refused", SIDE_EFFECT_BLOCK)
    with pytest.raises(CandidateRefused, match="check 1, additive only: .*imports from swarms.trading.results.* "
                                               "assigns to imported RunResult"):
        verify(review_pause, root, commit, ledger)
    assert maintenance_campaigns(ledger) == []


def momentum(timeframe):
    return {"timeframe_hours": timeframe, "input_sets": ["P"],
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": 24}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}},
                      {"id": "up", "block": "gt", "inputs": {"x": "rank"}, "params": {"threshold": .8}},
                      {"id": "down", "block": "lt", "inputs": {"x": "rank"}, "params": {"threshold": .2}}],
            "long": "up", "short": "down", "exits": [{"kind": "horizon", "hours": 48}]}


@dataclass(frozen=True)
class ReviewPause:
    directory: Path
    repository: Path
    approved: str
    exploration: object
    ledger: Path
    exploration_campaign: str
    trials: tuple[str, ...]
    definition: object
    tables: dict


@pytest.fixture(scope="module")
def review_pause(tmp_path_factory):
    """Window fixture-2026 after one exploration campaign on its frozen code version, at a review pause."""
    from swarms.trading.campaign_data import CampaignData
    from swarms.trading.code_versions import code_version
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.run_summary import run_trial
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.store import RunDeclaration, Store
    from swarms.trading.strategy_examples import legacy_spec
    from swarms.trading.universe import build_eligibility
    from swarms.trading.window_manifest import WindowDefinition
    from tests.fixture_window import load_fixture_window
    from tests.test_window_manifest import definition_data

    directory = tmp_path_factory.mktemp("review-pause")
    window = load_fixture_window()
    template = definition_data()["symbol_map"][0]
    records = [template | {"symbol": symbol, "instrument_id": symbol.lower(), "base_asset": symbol[:-4],
                           "listed_at": info["listed_at"], "delisted_at": info["delisted_at"],
                           "settlement_price": info.get("settlement_price"), "settlement_source": info.get("settlement_source")}
               for symbol, info in window.metadata["symbols"].items()]
    definition = WindowDefinition.model_validate(definition_data() | {
        "window_id": WINDOW, "search_start": "2024-02-01T00:00:00Z", "holdout_start": "2024-03-01T00:00:00Z",
        "cutoff": "2025-03-01T00:00:00Z", "symbol_map": records, "input_starts": [], "code_version": code_version(ROOT)})
    tables = {name: window.tables[name] for name in ("klines", "mark_prices", "funding", "premium_index", "metrics")}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start="2024-02-01T00:00:00Z",
                                              end="2024-03-01T00:00:00Z", settings=definition.settings)
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]
    manifest = write_snapshot(directory / "exploration", definition, tables, stage="exploration")
    exploration = ExplorationData(directory / "exploration", expected_sha256=manifest.sha256, source_root=ROOT)
    repository = copy_checkout(directory / "repository")
    approved = commit_all(repository, "approved")
    store = Store.local(directory / "ledger.sqlite3")
    try:
        campaign_id = store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=definition.search_start,
                                             search_end=definition.holdout_start,
                                             declaration={"code_version": definition.code_version, "input_sets": ["P"]})
        runs = [RunDeclaration(spec=momentum(4)), RunDeclaration(spec=legacy_spec("momentum", 6, 2, .01, timeframe_hours=4)
                                                                .model_dump(mode="json")),
                RunDeclaration(spec=legacy_spec("mean_reversion", 6, 2, .01, timeframe_hours=4).model_dump(mode="json"),
                               symbol="SYN010USDT")]
        batch = store.declare_batch(campaign_id, sequence=1, hypothesis={"id": "h1", "mechanism": "momentum"}, runs=runs)
        campaign = CampaignData(exploration, start=definition.search_start, end=definition.holdout_start, input_sets=("P",))
        for trial in batch.pending:
            summary = run_trial(campaign, trial.spec, symbol=trial.symbol, start=definition.search_start,
                                end=definition.holdout_start)
            assert summary["trades"] > 0
            store.record_summary(trial.id, summary | {"wall_seconds": 0.5, "peak_rss_bytes": 1, "commit": approved})
    finally:
        store.close()
    return ReviewPause(directory, repository, approved, exploration, directory / "ledger.sqlite3", campaign_id,
                       tuple(trial.id for trial in batch.pending), definition, tables)


def code_versions(pause, versions=None):
    from swarms.trading.approvals import ApprovedCodeVersion, CodeVersions
    from swarms.trading.code_versions import Commit, classify

    entries = versions or [classify(Commit(pause.repository, pause.approved)).code_version]
    return CodeVersions(windows={WINDOW: tuple(
        ApprovedCodeVersion(version=number, code_version=digest, commit=pause.approved,
                            **({"definition_sha256": "7" * 64, "exploration_definition_sha256": "8" * 64}
                               if number == 1 else {}),
                            approved_at=datetime(2026, 10, 21, tzinfo=timezone.utc))
        for number, digest in enumerate(entries, 1))})


def review(module, source, *, decision="approved", blocks=(BLOCK,)):
    lines = [f'module = "{module}"', f'module_sha256 = "{sha256(source.encode()).hexdigest()}"', f'decision = "{decision}"', ""]
    for block in blocks:
        lines += [f"[blocks.{block}]", 'hard_coded_dates = "none"', 'hard_coded_coins = "none"',
                  'fitted_thresholds = "none: its window comes from DURATION_HOURS"', ""]
    return "\n".join(lines)


def candidate(pause, name, source, *, reviewed=None, change=None):
    from swarms.trading.block_registry import BLOCK_MODULES
    from swarms.trading.code_versions import module_file

    root = pause.directory / f"candidate-{name}"
    git(pause.repository, "worktree", "add", "-q", "-b", name, str(root), pause.approved)
    module = f"swarms.trading.block_{name}"
    (root / module_file(module)).write_text(source)
    (root / "swarms/trading/block_registry.py").write_text(registry_source((*BLOCK_MODULES, module)))
    reviewed = review(module, source) if reviewed is None else reviewed(module, source)
    if reviewed:
        (root / "plans/block-reviews").mkdir(parents=True, exist_ok=True)
        (root / f"plans/block-reviews/{module}.toml").write_text(reviewed)
    if change is not None:
        change(root)
    return root, commit_all(root, name)


@pytest.fixture(autouse=True)
def launcher_as_the_tests_own_user(request, monkeypatch):
    """Candidate code still goes through the real launcher, run as the test's own user since tests have no
    schwarma-verify, with the review pause's directory holding the candidate checkouts."""
    if "review_pause" not in request.fixturenames:
        return
    from swarms.trading import verification

    candidates = request.getfixturevalue("review_pause").directory
    host = (f"launcher.Host(user={pwd.getpwuid(os.geteuid()).pw_name!r}, candidates=launcher.Path({str(candidates)!r}), "
            f"python={sys.executable!r})")
    monkeypatch.setattr(verification, "LAUNCHER", (sys.executable, "-I", "-c", (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('schwarma_verify', {str(ROOT / 'host' / 'schwarma_verify.py')!r})\n"
        "launcher = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(launcher)\n"
        f"sys.exit(launcher.main(host={host}))\n")))


@pytest.fixture
def ledger(review_pause, tmp_path):
    shutil.copyfile(review_pause.ledger, tmp_path / "ledger.sqlite3")
    return tmp_path / "ledger.sqlite3"


def verify(pause, root, commit, ledger, *, versions=None, source_root=ROOT, open_store=None):
    from swarms.trading.verification import verify_candidate

    return verify_candidate(repository=pause.repository, approved_commit=pause.approved, candidate_commit=commit,
                            candidate_root=root, exploration=pause.exploration,
                            open_store=open_store or (lambda: local_with_bot(ledger)),
                            code_versions=code_versions(pause, versions), source_root=source_root)


def maintenance_campaigns(ledger):
    from swarms.trading.store import Store

    store = Store.local(ledger)
    try:
        return [(campaign, store.campaign_trials(campaign.id)) for campaign in store.campaigns(WINDOW)
                if campaign.kind == "maintenance"]
    finally:
        store.close()


def test_a_reviewed_causal_additive_candidate_that_rescores_identically_prints_its_code_version(
        review_pause, ledger, tmp_path, capsys):
    from scripts.code_version import main
    from swarms.trading.code_versions import Commit, classify
    from swarms.trading.store import Store

    root, commit = candidate(review_pause, "passing", CAUSAL_BLOCK)
    (tmp_path / "code-versions.toml").write_text(code_versions(review_pause).render())
    main(["check", review_pause.approved, commit, "--candidate-root", str(root), "--repository", str(review_pause.repository),
          "--snapshot", str(review_pause.exploration.root), "--manifest-sha256", review_pause.exploration.manifest.sha256,
          "--ledger", str(ledger), "--code-versions", str(tmp_path / "code-versions.toml")], open_store=local_with_bot)
    printed = capsys.readouterr().out.splitlines()
    digest = classify(Commit(review_pause.repository, commit)).code_version
    assert printed[-1] == digest and f"--approve-code-version {digest}" in printed[-2]
    (campaign, rescores), = maintenance_campaigns(ledger)
    declaration = dict(campaign.declaration)
    assert declaration.pop("seed") == int(digest[:16], 16)
    assert declaration == {
        "purpose": "code version verification", "approved_commit": review_pause.approved,
        "approved_code_version": code_versions(review_pause).versions(WINDOW)[0].code_version,
        "candidate_code_version": digest, "candidate_commit": commit, "sample": sorted(review_pause.trials),
        "manifest_sha256": review_pause.exploration.manifest.sha256,
        "candidates": "none: a maintenance campaign never produces one"}
    assert sorted(trial.rescore_of for trial in rescores) == sorted(review_pause.trials)
    assert {(trial.status, trial.summary["commit"]) for trial in rescores} == {("completed", commit)}
    store = Store.local(ledger)
    try:
        assert store.trial_count(review_pause.exploration_campaign) == 6
        assert store.cap_trial_count(WINDOW) == 3
    finally:
        store.close()


def test_a_refreeze_rescores_every_completed_trial_on_the_snapshot_its_new_definition_built(review_pause, ledger,
                                                                                             tmp_path):
    from scripts.code_version import check_refreeze
    from swarms.trading.code_versions import Commit, classify
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.verification import CandidateRefused

    root = review_pause.directory / "candidate-refreeze"
    git(review_pause.repository, "worktree", "add", "-q", "-b", "refreeze", str(root), review_pause.approved)
    settings = root / "swarms/trading/loop/settings.py"
    settings.write_text(settings.read_text() + "\n")
    files = Commit(review_pause.repository, commit_all(root, "refreeze"))
    digest = classify(files).code_version

    def refreeze(exploration, source_root=root):
        return check_refreeze(Commit(review_pause.repository, review_pause.approved), files, candidate_root=root,
                              source_root=source_root, exploration=exploration,
                              open_store=lambda: local_with_bot(ledger), code_versions=code_versions(review_pause),
                              window_id=WINDOW)

    with pytest.raises(CandidateRefused, match="run a refreeze's check from the candidate's deployed checkout"):
        refreeze(review_pause.exploration, source_root=review_pause.repository)
    with pytest.raises(CandidateRefused, match="freeze and build the window from the candidate first"):
        refreeze(review_pause.exploration)
    assert maintenance_campaigns(ledger) == []
    refrozen = review_pause.definition.model_copy(update={"code_version": digest})
    manifest = write_snapshot(tmp_path / "exploration", refrozen, review_pause.tables, stage="exploration")
    printed = refreeze(ExplorationData(tmp_path / "exploration", expected_sha256=manifest.sha256, source_root=root))
    assert printed[-1] == digest and f"--approve-code-version {digest} --window {WINDOW} --refreeze" in printed[-2]
    (campaign, rescores), = maintenance_campaigns(ledger)
    assert campaign.declaration["sample"] == sorted(review_pause.trials)
    assert {(trial.status, trial.summary["commit"]) for trial in rescores} == {("completed", files.commit)}



def test_a_refreezes_snapshot_must_judge_every_ended_campaign_to_its_recorded_verdict(review_pause, ledger,
                                                                                     monkeypatch):
    from swarms.trading.confirmation_versions import verdict_problems
    from swarms.trading.loop.backtests import CampaignSpan, SnapshotBacktests, judge
    from swarms.trading.store import Store

    approved = {code_versions(review_pause).versions(WINDOW)[0].code_version}
    store = Store.local(ledger)
    try:
        campaign, = [campaign for campaign in store.campaigns(WINDOW) if campaign.id == review_pause.exploration_campaign]
        references = SnapshotBacktests(review_pause.exploration).references(CampaignSpan.of(campaign))
        store.end_campaign(campaign.id, reason="batch_limit", judge=lambda trial_count: judge(
            store.campaign_trials(campaign.id), store.batches(campaign.id), references, trial_count,
            settings=review_pause.definition.settings,
            provenance={"code_version": "1" * 64, "manifest_sha256": "2" * 64, "roles_sha256": "3" * 64}))
        assert verdict_problems(store, WINDOW, review_pause.exploration, review_pause.definition, approved) == []
        other = review_pause.definition.model_copy(update={"code_version": "9" * 64})
        assert verdict_problems(store, WINDOW, review_pause.exploration, other, approved) == [
            f"the re-scores ran on a snapshot of another definition than {other.sha256}"]
        from swarms.trading import confirmation_versions
        from swarms.trading.store import Handoff

        def handing_off(*arguments, **keywords):
            verdict = judge(*arguments, **keywords)
            return verdict.model_copy(update={"candidates": (Handoff(
                trial_id=review_pause.trials[0], hypothesis_id="h1", code_version="1" * 64, manifest_sha256="2" * 64,
                roles_sha256="3" * 64, exposures={"B": 0.}, alpha={"2024-02-01": 0.}, dsr=.9, pbo=.1),)})

        monkeypatch.setattr(confirmation_versions, "judge", handing_off)
        assert verdict_problems(store, WINDOW, review_pause.exploration, review_pause.definition, approved) == [
            f"campaign {campaign.id} judges to another verdict than it recorded"]
        monkeypatch.setattr(confirmation_versions, "judge", judge)
        monkeypatch.setattr(SnapshotBacktests, "references", lambda self, span: references * 2)
        assert verdict_problems(store, WINDOW, review_pause.exploration, review_pause.definition, approved) == [
            f"campaign {campaign.id} judges to another verdict than it recorded"]
    finally:
        store.close()


def test_a_refreezes_verdicts_are_judged_on_the_snapshot_its_rescores_declared(review_pause, ledger, tmp_path):
    from scripts.approve import refreeze_verdicts
    from swarms.trading.loop.backtests import CampaignSpan, SnapshotBacktests, judge
    from swarms.trading.store import Store

    (tmp_path / "exploration").mkdir()
    (tmp_path / "exploration" / WINDOW).symlink_to(review_pause.exploration.root)
    approved = {code_versions(review_pause).versions(WINDOW)[0].code_version}
    store = Store.local(ledger)
    try:
        campaign, = [campaign for campaign in store.campaigns(WINDOW) if campaign.id == review_pause.exploration_campaign]
        references = SnapshotBacktests(review_pause.exploration).references(CampaignSpan.of(campaign))
        store.end_campaign(campaign.id, reason="batch_limit", judge=lambda trial_count: judge(
            store.campaign_trials(campaign.id), store.batches(campaign.id), references, trial_count,
            settings=review_pause.definition.settings, provenance={}))
        for candidate, manifest in (("c" * 64, review_pause.exploration.manifest.sha256), ("d" * 64, "0" * 64)):
            store.declare_campaign(window_id=WINDOW, kind="maintenance", search_start=campaign.search_start,
                                   search_end=campaign.search_end,
                                   declaration={"candidate_code_version": candidate, "manifest_sha256": manifest})
        judged = lambda candidate: refreeze_verdicts(store, WINDOW, candidate, review_pause.definition, approved,
                                                     storage_root=tmp_path, source_root=ROOT)
        assert judged("c" * 64) == []
        with pytest.raises(ValueError):
            judged("d" * 64)
    finally:
        store.close()

def test_check_1_refuses_a_candidate_that_changes_an_existing_block_before_any_candidate_code_runs(
        review_pause, ledger, tmp_path, capsys):
    from scripts.code_version import main

    def edit_existing_block(root):
        path = root / "swarms/trading/block_features.py"
        path.write_text(path.read_text().replace('"hmom", ("high", "close")', '"hmom", ("high", "low")'))

    root, commit = candidate(review_pause, "changes_features", CAUSAL_BLOCK, change=edit_existing_block)
    (tmp_path / "code-versions.toml").write_text(code_versions(review_pause).render())
    with pytest.raises(SystemExit) as refused:
        main(["check", review_pause.approved, commit, "--candidate-root", str(root), "--repository", str(review_pause.repository),
              "--snapshot", str(review_pause.exploration.root), "--manifest-sha256", review_pause.exploration.manifest.sha256,
              "--ledger", str(ledger), "--code-versions", str(tmp_path / "code-versions.toml")], open_store=local_with_bot)
    printed = capsys.readouterr()
    assert refused.value.code == 1 and printed.out == ""
    assert printed.err.startswith("Refused: check 1, additive only: runtime code changed: swarms/trading/block_features.py")
    assert maintenance_campaigns(ledger) == []


@pytest.mark.parametrize("name,reviewed,reason", [
    ("missing_review", lambda module, source: "", "has no valid review"),
    ("stale_review", lambda module, source: review(module, CAUSAL_BLOCK + "\n"), "not of the module source"),
    ("declined_review", lambda module, source: review(module, source, decision="declined"), "the operator declined"),
    ("empty_finding", lambda module, source: review(module, source).replace('hard_coded_coins = "none"',
                                                                             'hard_coded_coins = ""'),
     "has no valid review"),
], ids=["missing", "stale", "declined", "empty_finding"])
def test_check_3_refuses_a_new_block_without_the_operators_review_of_its_exact_source(review_pause, ledger, name, reviewed,
                                                                                       reason):
    from swarms.trading.verification import CandidateRefused

    root, commit = candidate(review_pause, name, CAUSAL_BLOCK, reviewed=reviewed)
    with pytest.raises(CandidateRefused, match=f"check 3, operator review: .*{reason}"):
        verify(review_pause, root, commit, ledger)
    assert maintenance_campaigns(ledger) == []


@pytest.mark.parametrize("name,source,reason", [
    ("looking_ahead", LOOKING_AHEAD_BLOCK, f"{BLOCK} fails the lookahead checks"),
    ("unreviewed_block", UNREVIEWED_BLOCK, "its review covers"),
], ids=["looking_ahead", "unreviewed_block"])
def test_check_2_refuses_a_block_that_reads_later_bars_or_was_not_reviewed_before_it_reaches_real_data(
        review_pause, ledger, name, source, reason):
    from swarms.trading.verification import CandidateRefused

    root, commit = candidate(review_pause, name, source)
    with pytest.raises(CandidateRefused, match=f"check 2, lookahead tests: .*{reason}"):
        verify(review_pause, root, commit, ledger)
    assert maintenance_campaigns(ledger) == []


def test_check_4_refuses_a_candidate_whose_rescores_differ_from_the_recorded_research_payloads(review_pause, ledger,
                                                                                               monkeypatch):
    from swarms.trading import code_versions
    from swarms.trading.verification import CandidateRefused

    monkeypatch.setattr(code_versions, "block_module_problems", lambda source, module: [])
    root, commit = candidate(review_pause, "side_effect", SIDE_EFFECT_BLOCK)
    with pytest.raises(CandidateRefused, match="check 4, verification re-scores: .*research payload differs in "
                                                 "daily_returns, stressed_returns"):
        verify(review_pause, root, commit, ledger)
    (campaign, rescores), = maintenance_campaigns(ledger)
    assert {trial.status for trial in rescores} == {"completed"}


def test_the_verification_mode_declares_its_sample_before_replaying_and_a_rerun_resumes_only_the_pending_rescores(
        review_pause, ledger, monkeypatch):
    from swarms.trading import code_versions, verification
    from swarms.trading.verification import CandidateRefused

    monkeypatch.setattr(code_versions, "block_module_problems", lambda source, module: [])

    root, commit = candidate(review_pause, "crashing_once", CRASHING_ONCE_BLOCK)
    with pytest.raises(CandidateRefused, match="check 4.*failed on the candidate"):
        verify(review_pause, root, commit, ledger)
    (declared, rescores), = maintenance_campaigns(ledger)
    assert sorted(trial.rescore_of for trial in rescores) == sorted(declared.declaration["sample"])
    assert {trial.status for trial in rescores} == {None}
    requests = []
    replay = verification.candidate_process

    def recorded(candidate_root, module, *arguments, request=None):
        requests.append((module, request))
        return replay(candidate_root, module, *arguments, request=request)

    monkeypatch.setattr(verification, "candidate_process", recorded)
    verified = verify(review_pause, root, commit, ledger)
    (resumed, finished), = maintenance_campaigns(ledger)
    assert verified.verification.campaign_id == resumed.id == declared.id and not verified.verification.mismatches
    (module, request), = [(module, request) for module, request in requests if module == "swarms.trading.run_summary"]
    assert set(request) == {"snapshot", "manifest_sha256", "trials"}
    assert sorted(trial["id"] for trial in request["trials"]) == sorted(trial.id for trial in rescores)
    assert {trial.status for trial in finished} == {"completed"}


def test_the_verification_mode_records_nothing_when_the_child_reports_other_than_the_predeclared_rescores(
        review_pause, ledger, monkeypatch):
    from swarms.trading import verification
    from swarms.trading.verification import CandidateRefused

    root, commit = candidate(review_pause, "extra_outcome", CAUSAL_BLOCK)
    replay = verification.candidate_process

    def with_an_extra_outcome(candidate_root, module, *arguments, request=None):
        returned = replay(candidate_root, module, *arguments, request=request)
        if module != "swarms.trading.run_summary":
            return returned
        return returned + [{"trial_id": review_pause.trials[0], "status": "completed", "summary": {}}]

    monkeypatch.setattr(verification, "candidate_process", with_an_extra_outcome)
    with pytest.raises(CandidateRefused, match="one outcome per predeclared re-score"):
        verify(review_pause, root, commit, ledger)
    (_, rescores), = maintenance_campaigns(ledger)
    assert {trial.status for trial in rescores} == {None}


def test_the_check_runs_only_from_the_approved_code_against_the_newest_approved_version_and_a_clean_candidate(
        review_pause, ledger, tmp_path):
    from swarms.trading.verification import CandidateRefused

    root, commit = candidate(review_pause, "integrity", CAUSAL_BLOCK)
    elsewhere = copy_checkout(tmp_path / "elsewhere")
    (elsewhere / "swarms/trading/strategy.py").write_text("changed checker")
    with pytest.raises(CandidateRefused, match="clean checkout of the approved commit"):
        verify(review_pause, root, commit, ledger, source_root=elsewhere)
    with pytest.raises(CandidateRefused, match="newest approved code version"):
        verify(review_pause, root, commit, ledger, versions=["1" * 64])
    (root / "swarms/trading/block_integrity.py").write_text(CAUSAL_BLOCK + "\n")
    with pytest.raises(CandidateRefused, match="differs from"):
        verify(review_pause, root, commit, ledger)
    assert maintenance_campaigns(ledger) == []


def test_the_replay_and_the_lookahead_checks_never_reach_the_ledger_or_a_verdict():
    from swarms.trading.code_versions import Checkout, import_closure

    replayed = import_closure(Checkout(ROOT), ["swarms/trading/run_summary.py", "swarms/trading/block_lookahead.py"])
    assert not {"swarms/trading/store.py", "swarms/trading/approvals.py", "swarms/trading/verification.py",
                "swarms/trading/campaign_verdict.py", "swarms/trading/loop/calls.py"} & replayed
    assert "swarms/trading/campaign_verdict.py" not in import_closure(Checkout(ROOT), ["swarms/trading/verification.py"])


def test_the_runner_role_verifies_a_candidate_on_our_postgres_ledger_through_jsonb(review_pause):
    from swarms.trading.store import RunDeclaration, Store
    from tests.postgres_ledgers import postgres_ledger, server_url

    local = Store.local(review_pause.ledger)
    try:
        explored = local.campaigns(WINDOW)[0]
        recorded = local.campaign_trials(explored.id)
    finally:
        local.close()
    with postgres_ledger(server_url()) as ledger:
        store = Store.postgres(ledger.runner)
        try:
            campaign_id = store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=explored.search_start,
                                                 search_end=explored.search_end, declaration=explored.declaration)
            batch = store.declare_batch(campaign_id, sequence=1, hypothesis={"id": "h1", "mechanism": "momentum"},
                                        runs=[RunDeclaration(spec=trial.spec, symbol=trial.symbol) for trial in recorded])
            for declared, trial in zip(batch.pending, recorded):
                store.record_summary(declared.id, trial.summary)
        finally:
            store.close()
        root, commit = candidate(review_pause, "postgres_ledger", CAUSAL_BLOCK)
        verified = verify(review_pause, root, commit, None, open_store=lambda: runner_with_bot(ledger))
        assert sorted(verified.verification.sample) == sorted(trial.id for trial in batch.pending)
        assert verified.verification.mismatches == {}
        store = Store.postgres(ledger.runner)
        try:
            assert (store.trial_count(campaign_id), store.cap_trial_count(WINDOW)) == (6, 3)
        finally:
            store.close()


def edited(pause, name, edits):
    """A candidate commit on the approved one in its own worktree, each edit taking a file's text to its new text."""
    root = pause.directory / f"candidate-{name}"
    git(pause.repository, "worktree", "add", "-q", "-b", name, str(root), pause.approved)
    for relative, edit in edits.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(edit(path.read_text() if path.exists() else ""))
    return root, commit_all(root, name)


def checked(pause, root, commit, ledger, tmp_path):
    from scripts.code_version import main

    (tmp_path / "code-versions.toml").write_text(code_versions(pause).render())
    main(["check", pause.approved, commit, "--candidate-root", str(root), "--repository", str(pause.repository),
          "--snapshot", str(pause.exploration.root), "--manifest-sha256", pause.exploration.manifest.sha256,
          "--ledger", str(ledger), "--code-versions", str(tmp_path / "code-versions.toml")], open_store=local_with_bot)


UPGRADED_PINS = {"host/cli-pins.toml": lambda text: text.replace("# Never install", "# Never, ever, install"),
                 "tests/fixtures/cli/codex-0.163.0/rate-limited.jsonl": lambda text: "{}\n"}
REPAIRED_READ = {"swarms/trading/confirmation_read.py": lambda text: text + "\n\nREPAIRED = True\n"}


def test_an_upgrade_only_candidate_runs_nothing_and_is_printed_for_approval_once_installed_and_isolated(
        review_pause, ledger, tmp_path, capsys, monkeypatch):
    from swarms.trading import verification
    from swarms.trading.code_versions import Commit, classify

    monkeypatch.setattr(verification, "candidate_process", lambda *arguments, **request: pytest.fail("it ran"))
    root, commit = edited(review_pause, "upgrade", UPGRADED_PINS)
    checked(review_pause, root, commit, ledger, tmp_path)
    digest = classify(Commit(review_pause.repository, commit)).code_version
    assert capsys.readouterr().out.splitlines() == [
        f"{commit} only upgrades host/cli-pins.toml.",
        "Deploy it, install it with install-host.sh and record a passing run of scripts/check_isolation.py on it, "
        f"then approve it with: sudo install-host.sh --approve-code-version {digest} --window {WINDOW}", digest]
    assert maintenance_campaigns(ledger) == []


def test_an_upgrade_that_changes_the_wrapper_too_is_refused_before_anything_runs(review_pause, ledger, tmp_path,
                                                                                 capsys):
    root, commit = edited(review_pause, "upgrade_wrapper",
                          UPGRADED_PINS | {"host/schwarma_ask.py": lambda text: text + "\n"})
    with pytest.raises(SystemExit) as refused:
        checked(review_pause, root, commit, ledger, tmp_path)
    printed = capsys.readouterr()
    assert refused.value.code == 1 and printed.out == ""
    assert "host artifact changed: host/schwarma_ask.py" in printed.err
    assert maintenance_campaigns(ledger) == []


def test_a_repair_candidate_rescores_its_seeded_sample_and_is_printed_for_approval_as_a_repair(
        review_pause, ledger, tmp_path, capsys):
    from swarms.trading.code_versions import Commit, classify

    root, commit = edited(review_pause, "repair", REPAIRED_READ)
    checked(review_pause, root, commit, ledger, tmp_path)
    digest = classify(Commit(review_pause.repository, commit)).code_version
    (campaign, rescores), = maintenance_campaigns(ledger)
    assert campaign.declaration["candidate_code_version"] == digest
    assert sorted(trial.rescore_of for trial in rescores) == sorted(review_pause.trials)
    assert capsys.readouterr().out.splitlines() == [
        f"{commit} repairs swarms/trading/confirmation_read.py, and its {len(review_pause.trials)} re-scores in "
        f"maintenance campaign {campaign.id} reproduced their research payloads.",
        "Deploy it, then approve it as a repair while its read is blocked: sudo install-host.sh "
        f"--approve-code-version {digest} --window {WINDOW} --repair", digest]


def test_a_repair_whose_rescores_differ_from_the_recorded_research_payloads_is_refused(
        review_pause, ledger, tmp_path, capsys, monkeypatch):
    from swarms.trading import verification

    replay = verification.candidate_process

    def doubled(candidate_root, module, *arguments, request=None):
        return [result | {"summary": result["summary"] | {"daily_returns": [value * 2 for value in
                                                                             result["summary"]["daily_returns"]]}}
                for result in replay(candidate_root, module, *arguments, request=request)]

    monkeypatch.setattr(verification, "candidate_process", doubled)
    root, commit = edited(review_pause, "repair_differs", REPAIRED_READ)
    with pytest.raises(SystemExit) as refused:
        checked(review_pause, root, commit, ledger, tmp_path)
    printed = capsys.readouterr()
    assert refused.value.code == 1 and printed.out == ""
    assert printed.err.startswith("Refused: check 2, verification re-scores: ")
    assert "research payload differs in daily_returns" in printed.err
