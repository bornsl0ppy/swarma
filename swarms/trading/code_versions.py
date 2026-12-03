import ast
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import subprocess

from swarms.trading.window_manifest import DATA_CODE, canonical_bytes, checked_path

BLOCK_REGISTRY = "swarms/trading/block_registry.py"
RUNTIME_CODE = (
    "scripts/approve.py",
    "scripts/code_version.py",
    "scripts/simulate_protocol.py",
    "supabase/migrations/20261011000000_trial_ledger.sql",
    "supabase/migrations/20261011000100_ledger_row_level_security.sql",
    "supabase/migrations/20261020000000_maintenance_campaigns.sql",
    "supabase/migrations/20261020000100_forward_slot_count.sql",
    "supabase/migrations/20261020000200_campaign_loop.sql",
    "supabase/migrations/20261020000300_campaign_loop_row_level_security.sql",
    "supabase/migrations/20261020000400_operator_seam.sql",
    "supabase/migrations/20261020000500_operator_seam_row_level_security.sql",
    "supabase/migrations/20261022000000_start_markers.sql",
    "supabase/migrations/20261022000100_database_windows.sql",
    "supabase/migrations/20261022000200_starts_and_windows_row_level_security.sql",
    "supabase/migrations/20261022000300_window_status_counts.sql",
    "supabase/migrations/20261023000000_candidate_campaign_number_and_alpha.sql",
    "supabase/migrations/20261023000100_holdout_read_declarations.sql",
    "supabase/migrations/20261023000200_confirmation.sql",
    "supabase/migrations/20261023000300_confirmation_row_level_security.sql",
    "supabase/migrations/20261027000000_planner_stop.sql",
    "supabase/migrations/20261201000000_outside_trials.sql",
    "swarms/trading/approvals.py",
    "swarms/trading/block_lookahead.py",
    "swarms/trading/block_registry.py",
    "swarms/trading/blocks.py",
    "swarms/trading/campaign_data.py",
    "swarms/trading/campaign_verdict.py",
    "swarms/trading/code_versions.py",
    "swarms/trading/confirmation.py",
    "swarms/trading/confirmation_owner.py",
    "swarms/trading/confirmation_read.py",
    "swarms/trading/confirmation_records.py",
    "swarms/trading/confirmation_replay.py",
    "swarms/trading/confirmation_versions.py",
    "swarms/trading/gates.py",
    "swarms/trading/loop/__init__.py",
    "swarms/trading/loop/__main__.py",
    "swarms/trading/loop/answers.py",
    "swarms/trading/loop/backtests.py",
    "swarms/trading/loop/calls.py",
    "swarms/trading/loop/installation.py",
    "swarms/trading/loop/owner.py",
    "swarms/trading/loop/prompts.py",
    "swarms/trading/loop/proposals.py",
    "swarms/trading/loop/reports.py",
    "swarms/trading/loop/runner.py",
    "swarms/trading/loop/settings.py",
    "swarms/trading/loop/significance.py",
    "swarms/trading/loop/wrapper.py",
    "swarms/trading/neighbourhood.py",
    "swarms/trading/protocol_simulator.py",
    "swarms/trading/references.py",
    "swarms/trading/run_summary.py",
    "swarms/trading/statistics.py",
    "swarms/trading/store.py",
    "swarms/trading/strategy.py",
    "swarms/trading/strategy_examples.py",
    "swarms/trading/verification.py",
)
HOST_ARTIFACTS = (
    "host/cli-pins.toml",
    "host/codex-models.json",
    "host/ledger-grants.sql",
    "host/ledger-roles.sql",
    "host/paper_server.py",
    "host/pg_hba.conf",
    "host/pg_ident.conf",
    "host/postgresql.conf",
    "host/schemas/drafter.json",
    "host/schemas/planner.json",
    "host/schemas/reporter.json",
    "host/schwarma_ask.py",
    "host/schwarma_verify.py",
    "host/sudoers",
)
# What a repair version may change and nothing else (D21): the read computation, read_of and everything it calls that
# nothing else runs, which the sealed verifier re-runs. The service loop and the records, which make every ledger write,
# are trusted code.
CONFIRMATION_CODE = ("swarms/trading/confirmation_read.py",)
UPGRADE_FILES = ("host/cli-pins.toml", "host/codex-models.json")
CLI_CAPTURES = "tests/fixtures/cli/"
WRAPPER_SUITE = "tests/test_schwarma_ask.py"
WRAPPER_SUITE_SUPPORT = ("tests/__init__.py", "tests/checkouts.py", "tests/conftest.py")
OPERATIONAL_TREES = ("tests/", "plans/", "operator_bot/", "workstation/", "host/")
CODE_TREES = ("swarms/", "supabase/migrations/")
BLOCK_LIBRARY = "swarms.trading.blocks"
NUMERIC_LIBRARIES = ("math", "numpy", "pandas", "scipy")
OPAQUE_BUILTINS = frozenset({"__builtins__", "__import__", "breakpoint", "compile", "delattr", "eval", "exec",
                             "getattr", "globals", "input", "locals", "open", "setattr", "vars"})
DYNAMIC_CODE = frozenset({"__import__", "eval", "exec"})
_REGULAR_FILE_MODES = ("100644", "100755")
_BLOCK_MODULE = re.compile(r"swarms\.trading\.[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class Inventories:
    """Data code, runtime code and host artifacts; the registry lists the block modules that extend the runtime code."""
    data: tuple[str, ...]
    runtime: tuple[str, ...]
    host: tuple[str, ...]
    registry: str


INVENTORIES = Inventories(DATA_CODE, RUNTIME_CODE, HOST_ARTIFACTS, BLOCK_REGISTRY)


def in_code_trees(relative):
    return relative.startswith(CODE_TREES) and "__pycache__" not in PurePosixPath(relative).parts


class Checkout:
    """The files of a checkout on disk."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def read(self, relative) -> bytes:
        path = checked_path(self.root, relative)
        if not path.is_file():
            raise ValueError(f"Inventory file is missing: {relative}")
        return path.read_bytes()

    def exists(self, relative) -> bool:
        return (self.root / relative).is_file()

    def code_tree_files(self) -> set[str]:
        found = set()
        for tree in CODE_TREES:
            for path in (self.root / tree).rglob("*"):
                relative = path.relative_to(self.root).as_posix()
                if not in_code_trees(relative):
                    continue
                if path.is_symlink():
                    raise ValueError(f"The code trees cannot contain symlinks: {relative}")
                if path.is_file():
                    found.add(relative)
        return found


class Commit:
    """The files of one commit, read from the repository without checking it out."""

    def __init__(self, repository, commit):
        self.repository = Path(repository).resolve()
        self.commit = self._git("rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}").decode().strip()
        self._entries = {}
        for entry in self._git("ls-tree", "-r", "-z", "--full-tree", self.commit).split(b"\0"):
            if entry:
                metadata, path = entry.split(b"\t", 1)
                mode, _, object_id = metadata.decode().split()
                self._entries[path.decode()] = (mode, object_id)

    def _git(self, *arguments) -> bytes:
        completed = subprocess.run(["git", "-c", f"safe.directory={self.repository}", "-C", str(self.repository),
                                    *arguments], capture_output=True)
        if completed.returncode:
            raise ValueError(f"git {arguments[0]} failed: {completed.stderr.decode().strip()}")
        return completed.stdout

    def read(self, relative) -> bytes:
        if relative not in self._entries:
            raise ValueError(f"Inventory file is missing at {self.commit}: {relative}")
        mode, object_id = self._entries[relative]
        if mode not in _REGULAR_FILE_MODES:
            raise ValueError(f"Inventory files must be regular files: {relative}")
        return self._git("cat-file", "blob", object_id)

    def exists(self, relative) -> bool:
        return relative in self._entries

    def changed(self, other) -> set[str]:
        """The paths whose content or mode differs from another commit's, or that only one of the two holds."""
        return {relative for relative in self._entries.keys() | other._entries.keys()
                if self._entries.get(relative) != other._entries.get(relative)}

    def code_tree_files(self) -> set[str]:
        found = {relative for relative in self._entries if in_code_trees(relative)}
        irregular = sorted(relative for relative in found if self._entries[relative][0] not in _REGULAR_FILE_MODES)
        if irregular:
            raise ValueError(f"The code trees cannot contain symlinks or submodules: {irregular}")
        return found


def block_modules(files, inventories=INVENTORIES) -> tuple[str, ...]:
    """The block modules the registry lists, parsed without importing it."""
    tree = ast.parse(files.read(inventories.registry), filename=inventories.registry)
    statement = tree.body[0] if len(tree.body) == 1 else None
    if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == "BLOCK_MODULES"
            and isinstance(statement.value, ast.Tuple)
            and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in statement.value.elts)):
        raise ValueError("The block registry may only assign BLOCK_MODULES a tuple of module names")
    modules = tuple(item.value for item in statement.value.elts)
    if len(set(modules)) != len(modules) or not all(_BLOCK_MODULE.fullmatch(module) for module in modules):
        raise ValueError("Block modules must be distinct swarms.trading modules")
    return modules


def module_file(module) -> str:
    return module.replace(".", "/") + ".py"


def runtime_code(modules, inventories=INVENTORIES) -> tuple[str, ...]:
    return inventories.runtime + tuple(module_file(module) for module in modules)


@dataclass(frozen=True)
class Inventory:
    """One checkout's or commit's classified files with their SHA-256 digests."""
    block_modules: tuple[str, ...]
    data: dict[str, str]
    runtime: dict[str, str]
    host: dict[str, str]

    @property
    def code_version(self) -> str:
        return sha256(canonical_bytes({"runtime": self.runtime, "host": self.host})).hexdigest()

    def files(self) -> set[str]:
        return set(self.data) | set(self.runtime) | set(self.host)


def classify(files, inventories=INVENTORIES) -> Inventory:
    """Every file of the code trees and every companion in exactly one inventory, hashed."""
    modules = block_modules(files, inventories)
    groups = {"data": inventories.data, "runtime": runtime_code(modules, inventories), "host": inventories.host}
    listed = Counter(path for paths in groups.values() for path in paths)
    repeated = sorted(path for path, count in listed.items() if count > 1)
    if repeated:
        raise ValueError(f"Files listed in more than one inventory: {repeated}")
    unclassified = sorted(files.code_tree_files() - set(listed))
    if unclassified:
        raise ValueError(f"Files in the code trees belong to no inventory: {unclassified}")
    digests = {name: {path: sha256(files.read(path)).hexdigest() for path in sorted(paths)}
               for name, paths in groups.items()}
    return Inventory(modules, digests["data"], digests["runtime"], digests["host"])


def code_version(source_root) -> str:
    """One hash over a checkout's runtime code and host artifacts."""
    return classify(Checkout(source_root)).code_version


def local_imports(files, relative) -> set[str]:
    """The repository files a Python file imports, at module level or inside functions."""
    package = PurePosixPath(relative).parent.parts
    names = set()
    for node in ast.walk(ast.parse(files.read(relative), filename=relative)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = [*package[:len(package) - node.level + 1]] if node.level else []
            module = ".".join(parts + (node.module.split(".") if node.module else []))
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    found = set()
    for name in names:
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            prefix = "/".join(parts[:depth])
            found.update(path for path in (f"{prefix}.py", f"{prefix}/__init__.py") if files.exists(path))
    return found


def package_initializers(files, relative) -> list[str]:
    """The __init__.py of each package around a module, which Python runs before the module, under `python -m` too."""
    parts = PurePosixPath(relative).parts[:-1]
    return [initializer for depth in range(1, len(parts) + 1)
            if files.exists(initializer := "/".join(parts[:depth]) + "/__init__.py")]


def import_closure(files, roots) -> set[str]:
    closure, pending = set(), list(roots)
    while pending:
        relative = pending.pop()
        if relative not in closure:
            closure.add(relative)
            if relative.endswith(".py"):
                pending.extend(local_imports(files, relative))
                pending.extend(package_initializers(files, relative))
    return closure


def outside_problems(approved_files, candidate_files, approved, candidate) -> list[str]:
    """What an additive or repair commit changes outside the inventories that it may not: any file but the operational
    ones, which nothing the approval, the runner, the confirmation service or the verification children run (tests,
    Markdown, plans, the bot, the workstation's files and host files that aren't artifacts), and among those the
    wrapper suite with the test files it loads, which a later upgrade must pass as approved."""
    outside = approved_files.changed(candidate_files) - approved.files() - candidate.files()
    beyond = sorted(path for path in outside if not (path.endswith(".md") or path.startswith(OPERATIONAL_TREES)))
    suite = sorted(path for path in outside
                   if path in (WRAPPER_SUITE, *WRAPPER_SUITE_SUPPORT) or path.startswith(CLI_CAPTURES))
    problems = []
    if beyond:
        problems.append(f"it changes files outside the inventories that aren't operational: {', '.join(beyond)}")
    if suite:
        problems.append(f"it changes the wrapper suite a later upgrade must pass as approved: {', '.join(suite)}")
    return problems


def dynamic_code_problems(source, relative) -> list[str]:
    """Where a file imports or runs code it names only at run time, which its import closure can't see."""
    problems = []
    for node in ast.walk(ast.parse(source, filename=relative)):
        if isinstance(node, ast.Import):
            problems += [f"imports {alias.name} on line {node.lineno}" for alias in node.names
                         if alias.name.split(".")[0] == "importlib"]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module.split(".")[0] == "importlib":
            problems.append(f"imports from {node.module} on line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id in DYNAMIC_CODE:
            problems.append(f"uses {node.id} on line {node.lineno}")
    return problems


class NotAdditive(ValueError):
    pass


def block_module_problems(source, module) -> list[str]:
    """What a new block module does beyond defining blocks, which could change approved behaviour when it is imported.

    It may import only the strategy language's blocks module and numeric libraries, hold at top level only function
    definitions, constants and its building_blocks(), never assign to a name it imported, and never reach for the
    builtins or dunder attributes that would get around those rules. The operator's review still reads every line.
    """
    tree = ast.parse(source, filename=module)
    problems, imported = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"imports {alias.name} on line {node.lineno}" for alias in node.names
                         if alias.name.split(".")[0] not in NUMERIC_LIBRARIES]
            imported.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            source_module = "." * node.level + (node.module or "")
            if node.level or not (source_module == BLOCK_LIBRARY or source_module.split(".")[0] in NUMERIC_LIBRARIES):
                problems.append(f"imports from {source_module} on line {node.lineno}")
            if any(alias.name == "*" for alias in node.names):
                problems.append(f"imports * on line {node.lineno}")
            imported.update(alias.asname or alias.name for alias in node.names)
    for statement in tree.body:
        if not _top_level(statement, statement is tree.body[0]):
            problems.append(f"runs a {type(statement).__name__} statement at import, on line {statement.lineno}")
    if not any(isinstance(statement, ast.FunctionDef) and statement.name == "building_blocks"
               for statement in tree.body):
        problems.append("defines no building_blocks()")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and imported & set(node.names):
            problems.append(f"rebinds imported {', '.join(sorted(imported & set(node.names)))} on line {node.lineno}")
        for root in sorted({root for target in _assigned(node) for root in _roots(target)} & imported):
            problems.append(f"assigns to imported {root} on line {node.lineno}")
        if isinstance(node, ast.Name) and node.id in OPAQUE_BUILTINS:
            problems.append(f"uses {node.id} on line {node.lineno}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            problems.append(f"reaches {node.attr} on line {node.lineno}")
    return problems


def _top_level(statement, first):
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(statement, ast.FunctionDef):
        arguments = statement.args
        return not statement.decorator_list and all(_inert(expression) for expression in (
            *arguments.defaults, *(default for default in arguments.kw_defaults if default is not None),
            statement.returns, *(argument.annotation for argument in (
                *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg)
                if argument is not None)))
    if first and isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
        return isinstance(statement.value.value, str)
    if isinstance(statement, ast.Assign):
        return all(isinstance(target, ast.Name) for target in statement.targets) and _constant(statement.value)
    if isinstance(statement, ast.AnnAssign):
        return (isinstance(statement.target, ast.Name) and statement.value is not None and _constant(statement.value)
                and _inert(statement.annotation))
    return False


def _constant(expression):
    try:
        ast.literal_eval(expression)
    except ValueError:
        return False
    return True


def _inert(expression):
    """An expression evaluating which at import runs no code: a constant, a name, or attributes, subscripts, tuples
    and unions of those, as annotations and defaults hold."""
    if expression is None or isinstance(expression, (ast.Constant, ast.Name)):
        return True
    if isinstance(expression, ast.Attribute):
        return _inert(expression.value)
    if isinstance(expression, ast.Subscript):
        return _inert(expression.value) and _inert(expression.slice)
    if isinstance(expression, (ast.Tuple, ast.List)):
        return all(_inert(element) for element in expression.elts)
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.BitOr):
        return _inert(expression.left) and _inert(expression.right)
    return False


def _assigned(node):
    if isinstance(node, (ast.Assign, ast.Delete)):
        return node.targets
    if isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor, ast.NamedExpr, ast.comprehension)):
        return [node.target]
    if isinstance(node, ast.withitem) and node.optional_vars is not None:
        return [node.optional_vars]
    return []


def _roots(target):
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Attribute, ast.Subscript, ast.Starred)):
        return _roots(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return [root for element in target.elts for root in _roots(element)]
    return []


@dataclass(frozen=True)
class AdditiveChange:
    approved: Inventory
    candidate: Inventory
    added_modules: tuple[str, ...]


def additive_change(approved_files, candidate_files, inventories=INVENTORIES) -> AdditiveChange:
    """The block modules a candidate appends to an approved code version.

    Every other file of the inventories stays byte-identical, and the new modules import nothing outside them. Outside
    the inventories it may change only operational files, the block reviews among them.
    """
    approved = classify(approved_files, inventories)
    try:
        candidate = classify(candidate_files, inventories)
    except ValueError as error:
        raise NotAdditive(str(error)) from error
    problems = []
    for name, before, after in (("data code", approved.data, candidate.data),
                                ("runtime code", approved.runtime, candidate.runtime),
                                ("host artifact", approved.host, candidate.host)):
        for path, digest in sorted(before.items()):
            if path != inventories.registry and after.get(path) != digest:
                problems.append(f"{name} changed: {path}" + (", which needs a refreeze" if name == "data code" else ""))
    added = candidate.block_modules[len(approved.block_modules):]
    if candidate.block_modules[:len(approved.block_modules)] != approved.block_modules:
        problems.append("the block registry may only append modules to the approved ones")
    elif not added:
        problems.append("the candidate adds no block module")
    outside = sorted(import_closure(candidate_files, [module_file(module) for module in added]) - candidate.files())
    if outside:
        problems.append(f"new block modules import files outside the inventories: {outside}")
    problems += outside_problems(approved_files, candidate_files, approved, candidate)
    for module in added:
        problems += [f"new block module {module} {problem}"
                     for problem in block_module_problems(candidate_files.read(module_file(module)), module)]
    if problems:
        raise NotAdditive("; ".join(problems))
    return AdditiveChange(approved, candidate, added)


class NotUpgradeOnly(ValueError):
    pass


class NotRepair(ValueError):
    pass


class NotLaterVersion(ValueError):
    pass


def upgrade_change(approved: Commit, candidate: Commit) -> tuple[str, ...]:
    """The pinned CLI files an upgrade-only candidate changes: its commit changes nothing else but the captured CLI
    outputs the wrapper's tests read, each in a directory of its own under tests/fixtures/cli/, never the stand-in CLI
    beside them that the tests run."""
    changed = approved.changed(candidate)
    beyond = sorted(path for path in changed if path not in UPGRADE_FILES
                    and not (path.startswith(CLI_CAPTURES) and "/" in path.removeprefix(CLI_CAPTURES)))
    upgraded = tuple(path for path in UPGRADE_FILES if path in changed)
    problems = []
    if beyond:
        problems.append(f"it changes {', '.join(beyond)} beyond the CLI pins, the model list and the captured CLI "
                        "outputs")
    if not upgraded:
        problems.append("it changes neither the CLI pins nor the model list")
    if problems:
        raise NotUpgradeOnly("; ".join(problems))
    return upgraded


def repair_change(approved_files, candidate_files, inventories=INVENTORIES, *,
                  confirmation_code=CONFIRMATION_CODE) -> tuple[str, ...]:
    """The confirmation code a repair candidate changes. Every other file of the inventories stays byte-identical, so no
    gate, setting, prompt, schema, building block or engine changes, and the changed code imports nothing outside the
    inventories, which could change later without changing the approved digest, nor imports or runs code by a name it
    makes at run time. Outside the inventories it may change only operational files, such as the repair's regression
    test."""
    approved = classify(approved_files, inventories)
    try:
        candidate = classify(candidate_files, inventories)
    except ValueError as error:
        raise NotRepair(str(error)) from error
    repaired, problems = [], []
    for name, before, after in (("data code", approved.data, candidate.data),
                                ("runtime code", approved.runtime, candidate.runtime),
                                ("host artifact", approved.host, candidate.host)):
        for path in sorted(before.keys() | after.keys()):
            if before.get(path) == after.get(path):
                continue
            if path in confirmation_code:
                repaired.append(path)
            else:
                problems.append(f"{name} changed: {path}" + (", which needs a refreeze" if name == "data code" else ""))
    if not (repaired or problems):
        problems.append("it changes no confirmation code")
    outside = sorted(import_closure(candidate_files, repaired) - candidate.files())
    if outside:
        problems.append(f"confirmation code imports files outside the inventories: {outside}")
    for path in confirmation_code:
        problems += [f"confirmation code {path} {problem}"
                     for problem in dynamic_code_problems(candidate_files.read(path), path)]
    problems += outside_problems(approved_files, candidate_files, approved, candidate)
    if problems:
        raise NotRepair("; ".join(problems))
    return tuple(repaired)


def later_version(approved: Commit, candidate: Commit, inventories=INVENTORIES, *, repair=False,
                  confirmation_code=CONFIRMATION_CODE) -> str:
    """Which later code version D21 allows a candidate commit to be: 'upgrade' (only the pinned CLIs and the model
    list), 'additive' (only appended block modules) or, when the operator approves it as one, 'repair' (only
    confirmation code)."""
    def repaired():
        repair_change(approved, candidate, inventories, confirmation_code=confirmation_code)

    if repair:
        try:
            repaired()
        except NotRepair as error:
            raise NotLaterVersion(f"not a repair: {error}") from error
        return "repair"
    refusals = []
    for kind, change, refused in (("upgrade", lambda: upgrade_change(approved, candidate), NotUpgradeOnly),
                                  ("additive", lambda: additive_change(approved, candidate, inventories), NotAdditive),
                                  ("repair", repaired, NotRepair)):
        try:
            change()
        except refused as error:
            refusals.append(f"not {kind}: {error}")
            continue
        if kind == "repair":
            raise NotLaterVersion("it repairs confirmation code: approve it as a repair")
        return kind
    raise NotLaterVersion("a later code version adds building blocks, upgrades the CLIs and the model list, or repairs "
                          "confirmation code (D21), and this one does none of them: " + "; ".join(refusals))
