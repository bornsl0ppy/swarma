from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tomllib
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from swarms.trading.code_versions import Checkout, Commit, classify, code_version, later_version
from swarms.trading.snapshots import _public_definition

CODE_VERSIONS = Path("/etc/schwarma/code-versions.toml")
MODEL_CONFIGURATIONS = Path("/etc/schwarma/model-configurations.toml")
ISOLATION_CHECKS = Path("/etc/schwarma/isolation-checks.toml")
ROLES = Path("/etc/schwarma/roles.toml")
WINDOWS = Path("/etc/schwarma/windows")
INSTALLED = {
    "host/schwarma_ask.py": Path("/usr/local/bin/schwarma-ask"),
    "host/schwarma_verify.py": Path("/usr/local/bin/schwarma-verify"),
    "host/paper_server.py": Path("/usr/local/lib/schwarma/paper_server.py"),
    "host/cli-pins.toml": Path("/etc/schwarma/cli-pins.toml"),
    "host/codex-models.json": Path("/etc/schwarma/codex-models.json"),
    "host/schemas/drafter.json": Path("/etc/schwarma/schemas/drafter.json"),
    "host/schemas/planner.json": Path("/etc/schwarma/schemas/planner.json"),
    "host/schemas/reporter.json": Path("/etc/schwarma/schemas/reporter.json"),
}
ISOLATED = ("host/cli-pins.toml", "host/codex-models.json", "host/paper_server.py", "host/schwarma_ask.py")
_DIGEST = "^[0-9a-f]{64}$"
WindowId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
Role = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")]
Provider = Literal["anthropic", "openai"]


class ApprovedCodeVersion(BaseModel):
    """An approved code version; version 1, the freeze, also binds the window to its frozen definition: its hash, and
    the hash of the search-only form of it that the exploration snapshot carries. A refreeze version binds it so to a new
    definition of the window, and a repair version records the code version it repairs, its predecessor."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: int = Field(ge=1, strict=True)
    code_version: str = Field(pattern=_DIGEST)
    commit: str = Field(pattern="^[0-9a-f]{40}$")
    approved_at: AwareDatetime
    definition_sha256: str | None = Field(default=None, pattern=_DIGEST)
    exploration_definition_sha256: str | None = Field(default=None, pattern=_DIGEST)
    repair_of: str | None = Field(default=None, pattern=_DIGEST)


class CodeVersions(BaseModel):
    """The approved code versions of each window, oldest first; version 1 is the window's freeze."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    windows: dict[WindowId, tuple[ApprovedCodeVersion, ...]] = {}

    @model_validator(mode="after")
    def numbered(self):
        for window_id, versions in self.windows.items():
            if ([entry.version for entry in versions] != list(range(1, len(versions) + 1))
                    or len({entry.code_version for entry in versions}) != len(versions)):
                raise ValueError(f"{window_id}'s code versions must be distinct and numbered from 1")
            if any(entry.repair_of is not None and (previous is None or entry.repair_of != previous.code_version)
                   for previous, entry in zip((None, *versions), versions)):
                raise ValueError(f"A repair version of {window_id} repairs its predecessor, never version 1 or another")
            if any((entry.definition_sha256 is None) != (entry.exploration_definition_sha256 is None)
                   or (entry.version == 1 and entry.definition_sha256 is None)
                   or (entry.repair_of is not None and entry.definition_sha256 is not None) for entry in versions):
                raise ValueError(f"{window_id}: version 1 binds the window to its frozen definition and a refreeze "
                                 "version binds the window to a new one, while a repair never does")
        return self

    @classmethod
    def load(cls, path=CODE_VERSIONS):
        return cls.model_validate(_read_toml(path))

    def versions(self, window_id) -> tuple[ApprovedCodeVersion, ...]:
        return self.windows.get(window_id, ())

    def repair_successors(self, window_id, code_version) -> tuple[str, ...]:
        """The window's versions approved right after `code_version` that repair it, each the repair of the one
        before: a read of a candidate of `code_version` may run under any of them (5.1 step 3, 5.7)."""
        versions = self.versions(window_id)
        digests = [entry.code_version for entry in versions]
        if code_version not in digests:
            return ()
        successors = []
        for entry in versions[digests.index(code_version) + 1:]:
            if entry.repair_of is None:
                break
            successors.append(entry.code_version)
        return tuple(successors)

    def render(self) -> str:
        lines = ["# Approved code versions per window, oldest first; version 1 is the window's freeze.",
                 "# Written by scripts/approve.py as root, read by the runner.", ""]
        for window_id, versions in sorted(self.windows.items()):
            for entry in versions:
                lines += [f"[[windows.{window_id}]]", f"version = {entry.version}",
                          f"code_version = {json.dumps(entry.code_version)}", f"commit = {json.dumps(entry.commit)}",
                          f"approved_at = {entry.approved_at.isoformat()}"]
                if entry.definition_sha256 is not None:
                    lines += [f"definition_sha256 = {json.dumps(entry.definition_sha256)}",
                              f"exploration_definition_sha256 = {json.dumps(entry.exploration_definition_sha256)}"]
                if entry.repair_of is not None:
                    lines.append(f"repair_of = {json.dumps(entry.repair_of)}")
                lines.append("")
        return "\n".join(lines)


class RoleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = Field(min_length=1)
    knowledge_cutoff: date


class ApprovedModelConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    roles_sha256: str = Field(pattern=_DIGEST)
    approved_at: AwareDatetime
    roles: dict[Role, RoleModel] = Field(min_length=1)


class ModelConfigurations(BaseModel):
    """The approved roles.toml digests with each role's model and knowledge cutoff, oldest first."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    configurations: tuple[ApprovedModelConfiguration, ...] = ()

    @classmethod
    def load(cls, path=MODEL_CONFIGURATIONS):
        return cls.model_validate(_read_toml(path))

    def render(self) -> str:
        lines = ["# Approved model configurations, oldest first: each roles.toml digest with its models' knowledge "
                 "cutoffs.", "# Written by scripts/approve.py as root, read by the runner.", ""]
        for entry in self.configurations:
            lines += ["[[configurations]]", f"roles_sha256 = {json.dumps(entry.roles_sha256)}",
                      f"approved_at = {entry.approved_at.isoformat()}", ""]
            for role, assigned in sorted(entry.roles.items()):
                lines += [f"[configurations.roles.{json.dumps(role)}]", f"model = {json.dumps(assigned.model)}",
                          f"knowledge_cutoff = {assigned.knowledge_cutoff.isoformat()}", ""]
        return "\n".join(lines)


class IsolationCheck(BaseModel):
    """A passing run of scripts/check_isolation.py: the installed artifacts it exercised and the roles.toml it ran, by
    digest, and the providers whose calls passed all four D23 checks."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    checked_at: AwareDatetime
    window: WindowId
    providers: tuple[Provider, ...] = Field(min_length=1)
    roles_sha256: str = Field(pattern=_DIGEST)
    artifacts: dict[str, str]

    @model_validator(mode="after")
    def complete(self):
        if set(self.artifacts) != set(ISOLATED):
            raise ValueError(f"An isolation check records exactly the digests of {', '.join(ISOLATED)}")
        return self


class IsolationChecks(BaseModel):
    """The recorded passing runs of the isolation checks, oldest first."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    checks: tuple[IsolationCheck, ...] = ()

    @classmethod
    def load(cls, path=ISOLATION_CHECKS):
        return cls.model_validate(_read_toml(path))

    def covering(self, *, artifacts, roles_sha256, providers) -> IsolationCheck | None:
        """The newest run on exactly these artifacts and roles.toml that checked every one of the providers."""
        return next((check for check in reversed(self.checks) if check.artifacts == artifacts
                     and check.roles_sha256 == roles_sha256 and set(providers) <= set(check.providers)), None)

    def render(self) -> str:
        lines = ["# Passing runs of scripts/check_isolation.py, oldest first: the installed artifacts and roles.toml "
                 "each checked.", "# Written by scripts/check_isolation.py as root, read by scripts/approve.py.", ""]
        for check in self.checks:
            lines += ["[[checks]]", f"checked_at = {check.checked_at.isoformat()}",
                      f"window = {json.dumps(check.window)}", f"providers = {json.dumps(list(check.providers))}",
                      f"roles_sha256 = {json.dumps(check.roles_sha256)}", "", "[checks.artifacts]"]
            lines += [f"{json.dumps(path)} = {json.dumps(digest)}" for path, digest in sorted(check.artifacts.items())]
            lines.append("")
        return "\n".join(lines)


def record_isolation_check(check: IsolationCheck, path=ISOLATION_CHECKS):
    """Append a passing run to the record the approvals of upgrades and model configurations require (root 0644)."""
    _write(path, IsolationChecks(checks=(*IsolationChecks.load(path).checks, check)).render())


def installed_digests(installed=INSTALLED) -> dict[str, str]:
    """The digests of the installed copies of the host artifacts the isolation checks exercise."""
    return {relative: sha256(Path(installed[relative]).read_bytes()).hexdigest() for relative in ISOLATED}


def providers(roles) -> list[str]:
    """The model providers a model configuration's roles name, sorted."""
    return sorted({role.split(".")[0] for role in roles})


def unlisted_models(roles, model_list: bytes) -> list[tuple[str, str]]:
    """Each OpenAI role, with its model, whose model the Codex model list lacks."""
    listed = {model["slug"] for model in json.loads(model_list)["models"]}
    return [(role, assigned.model) for role, assigned in sorted(roles.items())
            if role.startswith("openai.") and assigned.model not in listed]


class _RoleEntry(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    model: str = Field(min_length=1)
    knowledge_cutoff: date


class _RolesFile(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    roles: dict[Role, _RoleEntry] = Field(min_length=1)


def read_roles(path=ROLES) -> tuple[str, dict[str, RoleModel]]:
    """roles.toml's digest and each role's model and knowledge cutoff; its other keys belong to the wrapper."""
    payload = Path(path).read_bytes()
    try:
        roles = _RolesFile.model_validate(tomllib.loads(payload.decode())).roles
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise ValueError(f"{path} needs a model and a knowledge cutoff for every role: {error}") from error
    return sha256(payload).hexdigest(), {role: RoleModel(model=entry.model, knowledge_cutoff=entry.knowledge_cutoff)
                                         for role, entry in roles.items()}


def approve_code_version(*, window_id, digest, source_root, code_versions=CODE_VERSIONS, definition=None,
                         repair=False, refreeze=False, previous_definition=None,
                         at_boundary=None) -> ApprovedCodeVersion | None:
    """Append the checkout's code version to the window's approved list; None when it already is the newest.

    Version 1 is the freeze: the frozen window definition must carry the same code version, and the approval binds the
    window to it. A definition given later must be the one the newest freeze bound. The checkout must hold exactly its
    commit's inventory files, so the recorded commit reproduces the approved code.

    A later version must be one D21 allows against the newest approved commit: added building blocks, upgraded CLIs and
    model list, or, approved as one, a repair of confirmation code, which the entry marks as the repair of its
    predecessor, or a refreeze, which binds the window to a new definition that carries the version and differs from the
    one it froze last, given as that file's bytes, only in its code. It is written only inside at_boundary(kind, freeze,
    entry), the campaign boundary the caller holds the window at while the version, entry, takes effect.
    """
    approvals = CodeVersions.load(code_versions)
    head = Commit(source_root, "HEAD")
    deployed = classify(Checkout(source_root))
    if deployed != classify(head):
        raise ValueError(f"The checkout's files differ from its commit {head.commit}; approve a clean checkout")
    deployed = deployed.code_version
    if digest != deployed:
        raise ValueError(f"The checkout's code version is {deployed}, not {digest}")
    versions = approvals.versions(window_id)
    frozen = _newest_freeze(versions)
    if definition is not None and frozen is not None and not refreeze and frozen.definition_sha256 != definition.sha256:
        raise ValueError(f"{window_id} froze definition {frozen.definition_sha256}, not {definition.sha256}")
    if versions and versions[-1].code_version == digest:
        if refreeze and (definition is None or versions[-1].definition_sha256 != definition.sha256):
            raise ValueError(f"{digest} is {window_id}'s newest code version already, and a refreeze needs a new one, "
                             "which a change of data code alone doesn't make")
        return None
    earlier = next((entry for entry in versions if entry.code_version == digest), None)
    if earlier is not None:
        raise ValueError(f"{digest} is {window_id}'s code version {earlier.version}; a later version cannot return "
                         "to it")
    if not versions:
        if definition is None or (definition.window_id, definition.code_version) != (window_id, digest):
            raise ValueError(f"Code version 1 of {window_id} is its freeze: approve it with the frozen window "
                             "definition that carries it")
        if repair or refreeze:
            raise ValueError(f"Code version 1 of {window_id} is its freeze, never a repair or a refreeze")
        entry = ApprovedCodeVersion(version=1, code_version=digest, commit=head.commit, approved_at=_now(),
                                    definition_sha256=definition.sha256,
                                    exploration_definition_sha256=_public_definition(definition).sha256)
        _write(code_versions, CodeVersions(windows=approvals.windows | {window_id: (entry,)}).render())
        return entry
    if refreeze:
        problem = _refreeze_problem(window_id, digest, frozen, definition, previous_definition)
        if problem:
            raise ValueError(problem)
        kind, bound = "refreeze", {"definition_sha256": definition.sha256,
                                   "exploration_definition_sha256": _public_definition(definition).sha256}
    else:
        kind, bound = later_version(Commit(source_root, versions[-1].commit), head, repair=repair), {}
    if at_boundary is None:
        raise ValueError(f"A later code version of {window_id} takes effect only at a campaign boundary")
    entry = ApprovedCodeVersion(version=len(versions) + 1, code_version=digest, commit=head.commit, approved_at=_now(),
                                repair_of=versions[-1].code_version if kind == "repair" else None, **bound)
    with at_boundary(kind, frozen, entry):
        _write(code_versions, CodeVersions(windows=approvals.windows | {window_id: (*versions, entry)}).render())
    return entry


def _newest_freeze(versions) -> ApprovedCodeVersion | None:
    return next((entry for entry in reversed(versions) if entry.definition_sha256 is not None), None)


def _refreeze_problem(window_id, digest, frozen, definition, previous_definition) -> str | None:
    """Why a refreeze can't bind the window to `definition`: it must carry the refreeze's code version and match the
    definition the window froze last, whose file bytes `previous_definition` holds, in everything but its code."""
    if definition is None or previous_definition is None:
        return f"A refreeze of {window_id} needs its new frozen definition and the previous frozen definition's file"
    if sha256(previous_definition).hexdigest() != frozen.definition_sha256:
        return f"The previous definition given is not the definition {window_id} froze last, {frozen.definition_sha256}"
    if (definition.window_id, definition.code_version) != (window_id, digest):
        return f"A refreeze of {window_id} needs a definition of {window_id} that carries code version {digest}"
    code = {"code_version", "data_code_hashes"}
    before = {key: value for key, value in json.loads(previous_definition).items() if key not in code}
    after = {key: value for key, value in definition.model_dump(mode="json").items() if key not in code}
    changed = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
    if changed:
        return f"The new definition differs from the last freeze beyond its code: {', '.join(changed)}"
    return None


def upgrade_problems(source_root, *, wrapper_tests, roles=ROLES, isolation_checks=ISOLATION_CHECKS) -> list[str]:
    """What an upgrade-only version lacks before its approval (D21): the checkout's model list must name every OpenAI
    model the installed roles.toml does, a recorded passing run of the isolation checks must cover the checkout's
    artifacts with the installed roles.toml for every provider it names, and the wrapper's tests must pass on the
    checkout's captured CLI outputs. wrapper_tests(source_root) returns why they failed, or None."""
    checkout = Checkout(source_root)
    roles_sha256, assigned = read_roles(roles)
    problems = [f"the checkout's model list lacks {model}, which {role} of the installed roles.toml names"
                for role, model in unlisted_models(assigned, checkout.read("host/codex-models.json"))]
    artifacts = {relative: sha256(checkout.read(relative)).hexdigest() for relative in ISOLATED}
    if IsolationChecks.load(isolation_checks).covering(artifacts=artifacts, roles_sha256=roles_sha256,
                                                       providers=providers(assigned)) is None:
        problems.append("no recorded passing run of scripts/check_isolation.py covers the checkout's CLI pins, model "
                        f"list, wrapper and paper server with the installed {roles} for "
                        f"{' and '.join(providers(assigned))}; install them, then run it")
    failure = wrapper_tests(source_root)
    if failure is not None:
        problems.append(f"the wrapper's tests fail on the checkout's captured CLI outputs: {failure}")
    return problems


def paper_cutoff_path(window_id, windows=WINDOWS) -> Path:
    return Path(windows) / window_id / "paper.toml"


def paper_cutoff(definition) -> str:
    """The window's paper cutoff file, from its definition: the paper server serves only paper versions submitted
    before the sealed holdout starts."""
    return (f"# The paper cutoff of {definition.window_id}, written from its frozen definition: the paper server "
            "serves only paper\n# versions submitted before the sealed holdout starts.\n"
            f"holdout_start = {definition.holdout_start.date().isoformat()}\n")


def install_paper_cutoff(definition, windows=WINDOWS) -> Path:
    """Install the window's paper cutoff (root 0644), which schwarma-ask hands the paper server for that window."""
    path = paper_cutoff_path(definition.window_id, windows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o755)
    _write(path, paper_cutoff(definition))
    return path


def approve_model_configuration(*, roles=ROLES, model_configurations=MODEL_CONFIGURATIONS,
                                isolation_checks=ISOLATION_CHECKS,
                                installed=INSTALLED) -> ApprovedModelConfiguration | None:
    """Append roles.toml as the newest approved model configuration; None when it already is the newest.

    Every OpenAI model it names must be in the installed model list, and the isolation checks must have passed again on
    it: a recorded run with this roles.toml on the installed artifacts, for every provider it names (D21)."""
    approvals = ModelConfigurations.load(model_configurations)
    digest, assigned = read_roles(roles)
    if approvals.configurations and approvals.configurations[-1].roles_sha256 == digest:
        return None
    problems = [f"the installed model list lacks {model}, which {role} names"
                for role, model in unlisted_models(assigned, Path(installed["host/codex-models.json"]).read_bytes())]
    if IsolationChecks.load(isolation_checks).covering(artifacts=installed_digests(installed), roles_sha256=digest,
                                                       providers=providers(assigned)) is None:
        problems.append(f"no recorded passing run of scripts/check_isolation.py covers {roles} on the installed "
                        f"artifacts for {' and '.join(providers(assigned))}; run it again")
    if problems:
        raise ValueError(f"{roles} can't be approved: " + "; ".join(problems))
    entry = ApprovedModelConfiguration(roles_sha256=digest, approved_at=_now(), roles=assigned)
    _write(model_configurations, ModelConfigurations(configurations=(*approvals.configurations, entry)).render())
    return entry


@dataclass(frozen=True)
class Deployment:
    """What a campaign runs on: the code version of the checkout and the digest of the installed roles.toml."""
    code_version: str
    model_configuration: str

    @classmethod
    def current(cls, source_root, roles=ROLES):
        return cls(code_version(source_root), read_roles(roles)[0])


@dataclass(frozen=True)
class Approval:
    window_id: str
    code_version: ApprovedCodeVersion
    model_configuration: ApprovedModelConfiguration


class Unapproved(ValueError):
    pass


@dataclass(frozen=True)
class Approvals:
    code_versions: CodeVersions
    model_configurations: ModelConfigurations

    @classmethod
    def load(cls, code_versions=CODE_VERSIONS, model_configurations=MODEL_CONFIGURATIONS):
        return cls(CodeVersions.load(code_versions), ModelConfigurations.load(model_configurations))

    def for_new_campaign(self, definition, deployment) -> Approval:
        """A new campaign runs its window's newest approved code version and the newest approved model configuration."""
        versions = self._versions(definition)
        if deployment.code_version != versions[-1].code_version:
            raise Unapproved(f"A new campaign needs {definition.window_id}'s newest approved code version, "
                             f"{versions[-1].version}; the checkout is {self._described(definition, deployment)}")
        configurations = self.model_configurations.configurations
        if not configurations or deployment.model_configuration != configurations[-1].roles_sha256:
            raise Unapproved(f"A new campaign needs the newest approved model configuration; roles.toml "
                             f"{deployment.model_configuration} is not it")
        return Approval(definition.window_id, versions[-1], configurations[-1])

    def for_resumed_campaign(self, definition, recorded, deployment) -> Approval:
        """A resumed campaign runs exactly the approved code version and model configuration it recorded."""
        for name in ("code_version", "model_configuration"):
            if getattr(deployment, name) != getattr(recorded, name):
                raise Unapproved(f"A resumed campaign needs its recorded {name.replace('_', ' ')} "
                                 f"{getattr(recorded, name)}, not {getattr(deployment, name)}")
        version = next((entry for entry in self._versions(definition) if entry.code_version == recorded.code_version),
                       None)
        configuration = next((entry for entry in reversed(self.model_configurations.configurations)
                              if entry.roles_sha256 == recorded.model_configuration), None)
        if version is None or configuration is None:
            raise Unapproved("The campaign's recorded code version or model configuration is not approved")
        return Approval(definition.window_id, version, configuration)

    def freeze(self, window_id) -> ApprovedCodeVersion:
        """The window's newest freeze: version 1 or the latest refreeze, which binds it to its frozen definition."""
        versions = self.code_versions.versions(window_id)
        if not versions:
            raise Unapproved(f"No code version of {window_id} is approved")
        return _newest_freeze(versions)

    def _versions(self, definition):
        versions = self.code_versions.versions(definition.window_id)
        if not versions:
            raise Unapproved(f"No code version of {definition.window_id} is approved")
        if _newest_freeze(versions).code_version != definition.code_version:
            raise Unapproved(f"{definition.window_id}'s newest freeze is not the code version its definition froze")
        return versions

    def _described(self, definition, deployment):
        earlier = next((entry for entry in self.code_versions.versions(definition.window_id)
                        if entry.code_version == deployment.code_version), None)
        return f"version {earlier.version}" if earlier else f"unapproved code version {deployment.code_version}"


def _read_toml(path):
    path = Path(path)
    return tomllib.loads(path.read_text()) if path.exists() else {}


def _write(path, text):
    path = Path(path)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text)
    partial.chmod(0o644)
    partial.replace(path)


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0)
