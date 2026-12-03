from contextlib import contextmanager
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import shutil
import stat
import tomllib

import pytest

from tests.checkouts import ROOT, commit_all, copy_checkout, git

ROLES = """
[roles."openai.planner"]
cli = "codex"
model = "gpt-6-astra"
reasoning_effort = "xhigh"
knowledge_cutoff = 2026-04-30

[roles."anthropic.reporter"]
cli = "claude"
model = "claude-sonnet-5-5"
knowledge_cutoff = 2026-06-30
"""


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    from swarms.trading.code_versions import code_version

    root = copy_checkout(tmp_path_factory.mktemp("frozen") / "checkout")
    commit_all(root, "frozen")
    return root, code_version(root)


def window_definition(code_version, window_id="fixture-2026"):
    from swarms.trading.window_manifest import WindowDefinition
    from tests.test_window_manifest import definition_data

    return WindowDefinition.model_validate(definition_data() | {"window_id": window_id, "code_version": code_version})


def extended(root, module="swarms.trading.block_extra"):
    from tests.checkouts import registry_source
    from swarms.trading.code_versions import Checkout, block_modules, code_version

    (root / "swarms/trading/block_registry.py").write_text(registry_source((*block_modules(Checkout(root)), module)))
    (root / module.replace(".", "/")).with_suffix(".py").write_text("def building_blocks():\n    return []\n")
    commit_all(root, f"add {module}")
    return code_version(root)


def entry(version, digest, repair_of=None):
    from swarms.trading.approvals import ApprovedCodeVersion

    freeze = {"definition_sha256": "7" * 64, "exploration_definition_sha256": "8" * 64} if version == 1 else {}
    return ApprovedCodeVersion(version=version, code_version=digest, commit="f" * 40,
                               approved_at=datetime(2026, 10, 21, tzinfo=timezone.utc), repair_of=repair_of, **freeze)


def configuration(digest, cutoff=date(2026, 4, 30)):
    from swarms.trading.approvals import ApprovedModelConfiguration, RoleModel

    return ApprovedModelConfiguration(roles_sha256=digest, approved_at=datetime(2026, 10, 21, tzinfo=timezone.utc),
                                      roles={"openai.planner": RoleModel(model="gpt-6-astra", knowledge_cutoff=cutoff)})


class Boundary:
    """A campaign boundary that records each later version's kind, the freeze and the version it was asked for, and
    whether the code versions file changed while it was held."""

    def __init__(self, path):
        self.path, self.held = path, []

    @contextmanager
    def __call__(self, kind, freeze, entry):
        before = self.path.read_text()
        yield
        self.held.append((kind, freeze.version, entry.version, before != self.path.read_text()))


def clone(source, destination):
    git(source.parent, "clone", "-q", str(source), str(destination))
    return destination


def test_version_1_is_the_freeze_and_later_versions_append_what_the_checkout_hashes_to(tmp_path, frozen):
    from swarms.trading.approvals import CodeVersions, approve_code_version
    from swarms.trading.snapshots import _public_definition

    source, freeze = frozen
    path = tmp_path / "code-versions.toml"
    boundary = Boundary(path)
    with pytest.raises(ValueError, match="freeze"):
        approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path)
    for definition in (window_definition(freeze, window_id="other-window"), window_definition("e" * 64)):
        with pytest.raises(ValueError, match="freeze"):
            approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                                 definition=definition)
    with pytest.raises(ValueError, match="never a repair"):
        approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                             definition=window_definition(freeze), repair=True)
    assert not path.exists()
    first = approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                                 definition=window_definition(freeze))
    assert (first.version, first.code_version, first.repair_of) == (1, freeze, None)
    assert (first.definition_sha256, first.exploration_definition_sha256) == (
        window_definition(freeze).sha256, _public_definition(window_definition(freeze)).sha256)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path) is None
    candidate = clone(source, tmp_path / "candidate")
    digest = extended(candidate)
    with pytest.raises(ValueError, match="checkout's code version"):
        approve_code_version(window_id="fixture-2026", digest="e" * 64, source_root=candidate, code_versions=path,
                             at_boundary=boundary)
    with pytest.raises(ValueError, match="froze definition"):
        approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                             definition=window_definition(freeze, window_id="fixture-2026").model_copy(
                                 update={"currency_per_capital_unit": 1.0}), at_boundary=boundary)
    with pytest.raises(ValueError, match="takes effect only at a campaign boundary"):
        approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path)
    assert boundary.held == []
    second = approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                                  definition=window_definition(freeze), at_boundary=boundary)
    assert second.version == 2 and second.commit == git(candidate, "rev-parse", "HEAD")
    assert (second.definition_sha256, second.exploration_definition_sha256, second.repair_of) == (None, None, None)
    assert boundary.held == [("additive", 1, 2, True)]
    assert approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                                at_boundary=boundary) is None
    assert len(boundary.held) == 1
    with pytest.raises(ValueError, match="cannot return"):
        approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                             at_boundary=boundary)
    stored = CodeVersions.load(path)
    assert stored.versions("fixture-2026") == (first, second)
    assert tomllib.loads(path.read_text())["windows"]["fixture-2026"][1]["code_version"] == digest
    assert CodeVersions.model_validate(tomllib.loads(stored.render())) == stored
    unbound = first.model_copy(update={"definition_sha256": None, "exploration_definition_sha256": None})
    half_bound = second.model_copy(update={"definition_sha256": "7" * 64})
    bound_repair = second.model_copy(update={"definition_sha256": "7" * 64, "exploration_definition_sha256": "8" * 64,
                                             "repair_of": freeze})
    for versions in ((unbound,), (first, half_bound), (first, bound_repair)):
        with pytest.raises(ValueError, match="binds the window"):
            CodeVersions(windows={"fixture-2026": versions})


def test_a_refreeze_binds_the_window_to_a_new_definition_that_differs_from_the_last_only_in_its_code(tmp_path, frozen):
    from swarms.trading.approvals import Approvals, CodeVersions, ModelConfigurations, Unapproved, approve_code_version
    from swarms.trading.code_versions import code_version
    from swarms.trading.window_manifest import canonical_bytes

    source, freeze = frozen
    path = tmp_path / "code-versions.toml"
    boundary = Boundary(path)
    first = approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                                 definition=window_definition(freeze))
    candidate = clone(source, tmp_path / "candidate")
    for changed in ("swarms/trading/execution.py", "swarms/trading/loop/settings.py"):
        (candidate / changed).write_text((candidate / changed).read_text() + "\n")
    commit_all(candidate, "change the engine and the loop settings")
    digest = code_version(candidate)
    previous, refrozen = canonical_bytes(window_definition(freeze)), window_definition(digest)

    def refreeze(definition=refrozen, previous_definition=previous, **seams):
        return approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                                    definition=definition, refreeze=True, previous_definition=previous_definition,
                                    **({"at_boundary": boundary} | seams))

    with pytest.raises(ValueError, match="not .* additive|does none of them"):
        approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                             at_boundary=boundary)
    with pytest.raises(ValueError, match="previous frozen definition"):
        refreeze(previous_definition=None)
    with pytest.raises(ValueError, match="not the definition fixture-2026 froze last"):
        refreeze(previous_definition=previous + b" ")
    for changed in ({"holdout_start": "2025-11-01T00:00:00Z", "cutoff": "2026-11-01T00:00:00Z"},
                    {"currency_per_capital_unit": 1.0}):
        with pytest.raises(ValueError, match="differs from the last freeze beyond its code"):
            refreeze(definition=refrozen.model_validate(refrozen.model_dump(mode="json") | changed))
    with pytest.raises(ValueError, match="carries code version"):
        refreeze(definition=window_definition(freeze))
    with pytest.raises(ValueError, match="takes effect only at a campaign boundary"):
        refreeze(at_boundary=None)
    engine_only = window_definition(freeze).model_copy(update={"data_code_hashes": {
        relative: "0" * 64 for relative in window_definition(freeze).data_code_hashes}})
    with pytest.raises(ValueError, match="a refreeze needs a new one"):
        approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                             definition=engine_only, refreeze=True, previous_definition=previous, at_boundary=boundary)
    assert boundary.held == []
    second = refreeze()
    assert (second.version, second.code_version, second.repair_of) == (2, digest, None)
    assert refreeze() is None
    assert second.definition_sha256 == refrozen.sha256
    assert boundary.held == [("refreeze", 1, 2, True)]
    stored = CodeVersions.load(path)
    assert stored.versions("fixture-2026") == (first, second)
    approvals = Approvals(stored, ModelConfigurations())
    assert approvals.freeze("fixture-2026") == second
    with pytest.raises(Unapproved, match="froze"):
        approvals._versions(window_definition(freeze))
    assert approvals._versions(refrozen) == (first, second)
    with pytest.raises(ValueError, match="froze definition"):
        approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                             definition=window_definition(freeze))


def test_a_later_version_is_classified_against_the_newest_approved_commit_and_a_repair_carries_its_marker(
        tmp_path, frozen):
    from swarms.trading.approvals import CodeVersions, approve_code_version

    source, freeze = frozen
    path = tmp_path / "code-versions.toml"
    boundary = Boundary(path)
    approve_code_version(window_id="fixture-2026", digest=freeze, source_root=source, code_versions=path,
                         definition=window_definition(freeze))
    candidate = clone(source, tmp_path / "candidate")
    read = candidate / "swarms/trading/confirmation_read.py"
    read.write_text(read.read_text() + "\n\nREPAIRED = True\n")
    repaired = commit_all(candidate, "repair the read")
    from swarms.trading.code_versions import code_version

    digest = code_version(candidate)
    with pytest.raises(ValueError, match="it repairs confirmation code: approve it as a repair"):
        approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                             at_boundary=boundary)
    repair = approve_code_version(window_id="fixture-2026", digest=digest, source_root=candidate, code_versions=path,
                                  repair=True, at_boundary=boundary)
    assert (repair.version, repair.commit, repair.repair_of) == (2, repaired, freeze)
    assert boundary.held == [("repair", 1, 2, True)]
    pins = candidate / "host/cli-pins.toml"
    pins.write_text(pins.read_text().replace("# Never install", "# Never, ever, install"))
    commit_all(candidate, "upgrade the pins")
    gate = candidate / "swarms/trading/gates.py"
    with pytest.raises(ValueError, match="not a repair: .*host artifact changed: host/cli-pins.toml"):
        approve_code_version(window_id="fixture-2026", digest=code_version(candidate), source_root=candidate,
                             code_versions=path, repair=True, at_boundary=boundary)
    upgrade = approve_code_version(window_id="fixture-2026", digest=code_version(candidate), source_root=candidate,
                                   code_versions=path, at_boundary=boundary)
    assert (upgrade.version, upgrade.repair_of) == (3, None) and boundary.held[-1] == ("upgrade", 1, 3, True)
    gate.write_text(gate.read_text() + "\n")
    commit_all(candidate, "touch a gate")
    with pytest.raises(ValueError, match="does none of them"):
        approve_code_version(window_id="fixture-2026", digest=code_version(candidate), source_root=candidate,
                             code_versions=path, at_boundary=boundary)
    assert [entry.repair_of for entry in CodeVersions.load(path).versions("fixture-2026")] == [None, freeze, None]


def test_a_repair_is_recorded_as_the_repair_of_its_predecessor_and_a_read_may_run_under_its_chain():
    from swarms.trading.approvals import CodeVersions

    v1, r1, r2, added, r3 = ("1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64)
    entries = (entry(1, v1), entry(2, r1, repair_of=v1), entry(3, r2, repair_of=r1), entry(4, added),
               entry(5, r3, repair_of=added))
    approved = CodeVersions(windows={"fixture-2026": entries})
    assert approved.repair_successors("fixture-2026", v1) == (r1, r2)
    assert approved.repair_successors("fixture-2026", r1) == (r2,)
    assert approved.repair_successors("fixture-2026", added) == (r3,)
    assert approved.repair_successors("fixture-2026", r3) == ()
    assert approved.repair_successors("fixture-2026", "9" * 64) == ()
    assert approved.repair_successors("other-window", v1) == ()
    assert CodeVersions.model_validate(tomllib.loads(approved.render())) == approved
    with pytest.raises(ValueError, match="repairs its predecessor"):
        CodeVersions(windows={"fixture-2026": (entry(1, v1), entry(2, r1, repair_of=r2))})
    with pytest.raises(ValueError, match="repairs its predecessor"):
        CodeVersions(windows={"fixture-2026": (entry(1, v1).model_copy(update={"repair_of": r2}),)})


def test_a_checkout_whose_inventory_files_differ_from_its_commit_is_never_approved(tmp_path):
    from swarms.trading.approvals import approve_code_version
    from swarms.trading.code_versions import code_version

    edited = copy_checkout(tmp_path / "edited")
    commit_all(edited, "frozen")
    strategy = edited / "swarms/trading/strategy.py"
    strategy.write_text(strategy.read_text() + "\n# a hand edit no commit holds\n")
    path = tmp_path / "code-versions.toml"
    digest = code_version(edited)
    with pytest.raises(ValueError, match="files differ from its commit [0-9a-f]{40}; approve a clean checkout"):
        approve_code_version(window_id="fixture-2026", digest=digest, source_root=edited, code_versions=path,
                             definition=window_definition(digest))
    assert not path.exists()


def catalog(*models):
    return json.dumps({"models": [{"slug": model} for model in models]}) + "\n"


def installed_host(directory, models=("gpt-6-astra",)):
    """Installed copies of the host artifacts the isolation checks exercise, the model list holding `models`."""
    from swarms.trading.approvals import ISOLATED

    installed = {}
    for relative in ISOLATED:
        path = directory / "installed" / relative.replace("/", "-")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(catalog(*models) if relative == "host/codex-models.json" else f"installed {relative}\n")
        installed[relative] = path
    return installed


def isolated(path, artifacts, roles, providers=("openai", "anthropic")):
    """A recorded passing run of the isolation checks on `artifacts` with the roles file `roles`."""
    from swarms.trading.approvals import IsolationCheck, record_isolation_check

    record_isolation_check(IsolationCheck(checked_at=datetime(2026, 10, 23, 9, tzinfo=timezone.utc),
                                          window="fixture-2026", providers=providers,
                                          roles_sha256=sha256(roles.encode()).hexdigest(), artifacts=artifacts), path)


def test_the_model_configuration_approval_records_the_roles_digest_and_each_models_knowledge_cutoff(tmp_path):
    from swarms.trading.approvals import (IsolationChecks, ModelConfigurations, RoleModel, approve_model_configuration,
                                          installed_digests)

    roles, path, checks = tmp_path / "roles.toml", tmp_path / "model-configurations.toml", tmp_path / "isolation.toml"
    installed = installed_host(tmp_path)
    later = ROLES.replace("2026-06-30", "2026-07-31")
    for text in (ROLES, later):
        isolated(checks, installed_digests(installed), text)
    approve = lambda: approve_model_configuration(roles=roles, model_configurations=path, isolation_checks=checks,
                                                  installed=installed)
    roles.write_text(ROLES)
    first = approve()
    assert first.roles_sha256 == sha256(ROLES.encode()).hexdigest()
    assert first.roles == {"openai.planner": RoleModel(model="gpt-6-astra", knowledge_cutoff=date(2026, 4, 30)),
                           "anthropic.reporter": RoleModel(model="claude-sonnet-5-5", knowledge_cutoff=date(2026, 6, 30))}
    assert approve() is None
    roles.write_text(later)
    second = approve()
    roles.write_text(ROLES)
    third = approve()
    stored = ModelConfigurations.load(path)
    assert stored.configurations == (first, second, third) and third.roles_sha256 == first.roles_sha256
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert ModelConfigurations.model_validate(tomllib.loads(stored.render())) == stored
    assert stat.S_IMODE(checks.stat().st_mode) == 0o644
    assert IsolationChecks.model_validate(tomllib.loads(IsolationChecks.load(checks).render())) == IsolationChecks.load(
        checks)


def test_a_mixed_provider_configuration_lists_its_openai_models_in_the_installed_model_list_and_reruns_isolation(
        tmp_path):
    """The Anthropic model needs no place in Codex's model list, the OpenAI one does, and the isolation checks must have
    passed for both providers on this roles.toml and the installed artifacts."""
    from swarms.trading.approvals import ModelConfigurations, approve_model_configuration, installed_digests

    roles, path, checks = tmp_path / "roles.toml", tmp_path / "model-configurations.toml", tmp_path / "isolation.toml"
    roles.write_text(ROLES)

    def refused(installed, reason):
        with pytest.raises(ValueError, match=reason):
            approve_model_configuration(roles=roles, model_configurations=path, isolation_checks=checks,
                                        installed=installed)
        assert not path.exists()

    unlisted = installed_host(tmp_path / "unlisted", models=("gpt-6.1-sol",))
    isolated(checks, installed_digests(unlisted), ROLES)
    refused(unlisted, "the installed model list lacks gpt-6-astra, which openai.planner names")
    installed = installed_host(tmp_path / "listed")
    refused(installed, "no recorded passing run of scripts/check_isolation.py")
    isolated(checks, installed_digests(installed), ROLES, providers=("openai",))
    refused(installed, "no recorded passing run .* for anthropic and openai")
    isolated(checks, installed_digests(installed), ROLES.replace("2026-06-30", "2026-07-31"))
    isolated(checks, installed_digests(installed) | {"host/schwarma_ask.py": "0" * 64}, ROLES)
    refused(installed, "no recorded passing run")
    isolated(checks, installed_digests(installed), ROLES)
    approved = approve_model_configuration(roles=roles, model_configurations=path, isolation_checks=checks,
                                           installed=installed)
    assert set(approved.roles) == {"openai.planner", "anthropic.reporter"}
    assert ModelConfigurations.load(path).configurations == (approved,)


def test_an_upgrade_needs_its_artifacts_isolated_with_the_installed_roles_for_each_provider_and_the_wrapper_tests(
        tmp_path, frozen):
    from swarms.trading.approvals import ISOLATED, upgrade_problems
    from swarms.trading.code_versions import Checkout

    source, _ = frozen
    roles, checks = tmp_path / "roles.toml", tmp_path / "isolation.toml"
    roles.write_text(ROLES)
    checkout = {relative: sha256(Checkout(source).read(relative)).hexdigest() for relative in ISOLATED}
    tested = []

    def problems(wrapper_tests=lambda root: tested.append(root)):
        return upgrade_problems(source, roles=roles, isolation_checks=checks, wrapper_tests=wrapper_tests)

    assert problems() == ["no recorded passing run of scripts/check_isolation.py covers the checkout's CLI pins, model "
                          f"list, wrapper and paper server with the installed {roles} for anthropic and openai; "
                          "install them, then run it"]
    isolated(checks, checkout | {"host/cli-pins.toml": "0" * 64}, ROLES)
    isolated(checks, checkout, ROLES, providers=("openai",))
    assert len(problems()) == 1
    isolated(checks, checkout, ROLES)
    assert problems() == [] and tested[-1] == source
    assert problems(wrapper_tests=lambda root: "1 failed, 54 passed") == [
        "the wrapper's tests fail on the checkout's captured CLI outputs: 1 failed, 54 passed"]
    unlisted = ROLES.replace("gpt-6-astra", "gpt-7")
    roles.write_text(unlisted)
    isolated(checks, checkout, unlisted)
    assert problems() == ["the checkout's model list lacks gpt-7, which openai.planner of the installed roles.toml "
                          "names"]


def test_the_wrapper_tests_run_on_the_checkout_and_report_a_failure_by_its_tail(tmp_path):
    from scripts.approve import wrapper_tests_failure

    assert wrapper_tests_failure(ROOT) is None
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_schwarma_ask.py").write_text("def test_the_captured_outputs():\n    assert False\n")
    failure = wrapper_tests_failure(tmp_path)
    assert "1 failed" in failure and len(failure) <= 2000


@pytest.mark.parametrize("roles", [
    ROLES.replace('model = "gpt-6-astra"\n', ""),
    ROLES.replace("knowledge_cutoff = 2026-04-30\n", ""),
    ROLES.replace("2026-04-30", '"recent"'),
    "[roles]\n",
    ROLES.replace('[roles."openai.planner"]', '[roles."Planner"]'),
], ids=["no_model", "no_cutoff", "cutoff_not_a_date", "no_roles", "role_name"])
def test_a_roles_file_without_a_model_and_a_knowledge_cutoff_for_every_role_is_refused(tmp_path, roles):
    from swarms.trading.approvals import approve_model_configuration

    (tmp_path / "roles.toml").write_text(roles)
    with pytest.raises(ValueError, match="model and a knowledge cutoff"):
        approve_model_configuration(roles=tmp_path / "roles.toml", model_configurations=tmp_path / "approvals.toml")
    assert not (tmp_path / "approvals.toml").exists()


def approvals(versions, configurations):
    from swarms.trading.approvals import Approvals, CodeVersions, ModelConfigurations

    return Approvals(CodeVersions(windows={"fixture-2026": tuple(entry(number, digest) for number, digest in versions)}),
                     ModelConfigurations(configurations=tuple(configuration(digest) for digest in configurations)))


def test_a_new_campaign_needs_its_windows_newest_approved_code_version_and_the_newest_model_configuration():
    from swarms.trading.approvals import Deployment, Unapproved

    approved = approvals([(1, "1" * 64), (2, "2" * 64)], ["a" * 64, "b" * 64])
    definition = window_definition("1" * 64)
    approval = approved.for_new_campaign(definition, Deployment("2" * 64, "b" * 64))
    assert (approval.window_id, approval.code_version.version, approval.model_configuration.roles_sha256) == (
        "fixture-2026", 2, "b" * 64)
    for deployment, reason in ((Deployment("1" * 64, "b" * 64), "version 1"),
                               (Deployment("3" * 64, "b" * 64), "unapproved code version"),
                               (Deployment("2" * 64, "a" * 64), "model configuration")):
        with pytest.raises(Unapproved, match=reason):
            approved.for_new_campaign(definition, deployment)
    with pytest.raises(Unapproved, match="froze"):
        approved.for_new_campaign(window_definition("9" * 64), Deployment("2" * 64, "b" * 64))
    with pytest.raises(Unapproved, match="No code version"):
        approvals([], ["b" * 64]).for_new_campaign(definition, Deployment("1" * 64, "b" * 64))
    with pytest.raises(Unapproved, match="model configuration"):
        approvals([(1, "1" * 64)], []).for_new_campaign(definition, Deployment("1" * 64, "b" * 64))


def test_a_resumed_campaign_needs_exactly_the_approved_code_version_and_model_configuration_it_recorded():
    from swarms.trading.approvals import Deployment, Unapproved

    approved = approvals([(1, "1" * 64), (2, "2" * 64)], ["a" * 64, "b" * 64])
    definition = window_definition("1" * 64)
    recorded = Deployment("1" * 64, "a" * 64)
    approval = approved.for_resumed_campaign(definition, recorded, Deployment("1" * 64, "a" * 64))
    assert (approval.code_version.version, approval.model_configuration.roles_sha256) == (1, "a" * 64)
    for deployment, reason in ((Deployment("2" * 64, "a" * 64), "code version"),
                               (Deployment("1" * 64, "b" * 64), "model configuration"),
                               (Deployment("3" * 64, "a" * 64), "code version")):
        with pytest.raises(Unapproved, match=f"recorded {reason}"):
            approved.for_resumed_campaign(definition, recorded, deployment)
    unapproved = Deployment("3" * 64, "a" * 64)
    with pytest.raises(Unapproved, match="not approved"):
        approved.for_resumed_campaign(definition, unapproved, unapproved)


def test_the_deployment_is_the_checkouts_code_version_and_the_installed_roles_digest(tmp_path, frozen):
    from hashlib import sha256
    from swarms.trading.approvals import Deployment

    source, freeze = frozen
    (tmp_path / "roles.toml").write_text(ROLES)
    assert Deployment.current(source, tmp_path / "roles.toml") == Deployment(freeze, sha256(ROLES.encode()).hexdigest())


def test_the_approval_tool_records_code_versions_and_model_configurations_for_install_host(tmp_path, frozen, capsys):
    from swarms.trading.approvals import CodeVersions, ModelConfigurations, paper_cutoff
    from swarms.trading.window_manifest import canonical_bytes
    from scripts.approve import main

    source, freeze = frozen
    definition = window_definition(freeze)
    (tmp_path / "window.json").write_bytes(canonical_bytes(definition))
    paths = ["--code-versions", str(tmp_path / "code-versions.toml"), "--source-root", str(source)]
    with pytest.raises(SystemExit):
        main(["--approve-code-version", freeze, *paths])
    paths += ["--windows", str(tmp_path / "windows")]
    main(["--approve-code-version", freeze, "--window", "fixture-2026", "--definition", str(tmp_path / "window.json"),
          "--definition-sha256", definition.sha256, *paths])
    printed = capsys.readouterr().out
    cutoff = tmp_path / "windows" / "fixture-2026" / "paper.toml"
    assert "fixture-2026 code version 1 approved" in printed and f"paper cutoff installed as {cutoff}" in printed
    assert cutoff.read_text() == paper_cutoff(definition) and stat.S_IMODE(cutoff.stat().st_mode) == 0o644
    assert tomllib.loads(cutoff.read_text()) == {"holdout_start": definition.holdout_start.date()}
    main(["--approve-code-version", freeze, "--window", "fixture-2026", *paths])
    assert "already the newest" in capsys.readouterr().out
    assert [entry.code_version for entry in CodeVersions.load(tmp_path / "code-versions.toml").versions("fixture-2026")] == [freeze]
    (tmp_path / "roles.toml").write_text(ROLES)
    configuration = ["--approve-model-configuration", "--roles", str(tmp_path / "roles.toml"),
                     "--model-configurations", str(tmp_path / "model-configurations.toml"),
                     "--isolation-checks", str(tmp_path / "isolation.toml")]
    installed = installed_host(tmp_path)
    with pytest.raises(SystemExit, match="Refused: .*no recorded passing run of scripts/check_isolation.py"):
        main(configuration, installed=installed)
    from swarms.trading.approvals import installed_digests

    isolated(tmp_path / "isolation.toml", installed_digests(installed), ROLES)
    main(configuration, installed=installed)
    assert "openai.planner gpt-6-astra (knowledge to 2026-04-30)" in capsys.readouterr().out
    assert len(ModelConfigurations.load(tmp_path / "model-configurations.toml").configurations) == 1
    with pytest.raises(SystemExit):
        main([*configuration, "--repair"], installed=installed)


@contextmanager
def approving(tmp_path, frozen, definition=None):
    """Window fixture-2026, or `definition`'s window, frozen at the frozen checkout with version 1 approved, a local
    ledger bound to it, and a clone of the checkout to commit candidates in. It yields the approval tool's arguments
    for a candidate commit and a store on the ledger."""
    from scripts.approve import main
    from swarms.trading.store import Store
    from swarms.trading.window_manifest import canonical_bytes

    source, freeze = frozen
    definition = definition or window_definition(freeze)
    (tmp_path / "window.json").write_bytes(canonical_bytes(definition))
    code_versions, ledger = tmp_path / "code-versions.toml", tmp_path / "ledger.sqlite3"
    main(["--approve-code-version", freeze, "--window", definition.window_id, "--definition",
          str(tmp_path / "window.json"), "--definition-sha256", definition.sha256, "--source-root", str(source),
          "--code-versions", str(code_versions), "--windows", str(tmp_path / "windows")])
    candidate = clone(source, tmp_path / "candidate")
    store = Store.local(ledger)
    store.bind_window(definition.window_id, definition.sha256)
    try:
        yield (candidate, lambda digest, *extra: [
            "--approve-code-version", digest, "--window", definition.window_id, "--source-root", str(candidate),
            "--code-versions", str(code_versions), "--ledger", str(ledger), *extra], store)
    finally:
        store.close()


def approve(argv, **seams):
    from scripts.approve import main
    from swarms.trading.confirmation_records import ConfirmationRecords
    from swarms.trading.store import Store

    return main(argv, open_store=Store.local, open_reads=ConfirmationRecords.local, **seams)


def test_the_approval_tool_activates_a_later_version_only_at_a_campaign_boundary_holding_both_locks(
        tmp_path, frozen, capsys):
    from swarms.trading.approvals import CodeVersions
    from swarms.trading.store import Store
    from tests.confirmation_harness import alpha, hand_off

    with approving(tmp_path, frozen) as (candidate, arguments, store):
        digest = extended(candidate)
        stored = lambda: [entry.code_version for entry in CodeVersions.load(tmp_path / "code-versions.toml").versions(
            "fixture-2026")]
        with pytest.raises(SystemExit, match="Refused: fixture-2026 is not at a campaign boundary: no operator pause"):
            approve(arguments(digest))
        store.pause_window("fixture-2026", "operator")
        runner = Store.local(tmp_path / "ledger.sqlite3")
        runner.claim_runner(window_id="fixture-2026", definition_sha256=window_definition(frozen[1]).sha256)
        with pytest.raises(SystemExit, match="Refused: Another runner holds the ledger"):
            approve(arguments(digest))
        runner.close()
        assert stored() == [frozen[1]]
        approve(arguments(digest))
        assert f"fixture-2026 code version 2 approved: {digest}" in capsys.readouterr().out
        hand_off(store, "fixture-2026", 1, [{"spec": {"variation": 1}, "alpha": alpha(1)}])
        later = extended(candidate, "swarms.trading.block_later")
        with pytest.raises(SystemExit, match="Refused: .*candidates wait for their holdout read"):
            approve(arguments(later))
        assert stored() == [frozen[1], digest]


def wrapper_checkout(destination):
    """A checkout with what the wrapper's tests read beside the inventory files: the tests, the captured CLI outputs and
    the roles template, with the host scripts executable as installed."""
    copy_checkout(destination)
    for script in (destination / "host").glob("*.py"):
        shutil.copymode(ROOT / "host" / script.name, script)
    for relative in ("tests/__init__.py", "tests/checkouts.py", "tests/test_schwarma_ask.py", "host/roles.toml"):
        (destination / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination / relative)
    shutil.copytree(ROOT / "tests/fixtures/cli", destination / "tests/fixtures/cli")
    return destination


def upgraded_codex(root, version="0.164.0"):
    """Another Codex release pinned as an upgrade pins it, with its captured outputs in a directory of its own."""
    pins = root / "host/cli-pins.toml"
    pinned = tomllib.loads(pins.read_text())["codex"]["version"]
    pins.write_text(pins.read_text().replace(pinned, version))
    (root / f"tests/fixtures/cli/codex-{pinned}").rename(root / f"tests/fixtures/cli/codex-{version}")
    return root / f"tests/fixtures/cli/codex-{version}"


def test_the_approval_tool_approves_a_cli_upgrade_after_its_isolation_run_and_the_wrapper_tests_on_its_captures(
        tmp_path, capsys):
    """A real upgrade: a new Codex release in the pins and its captures in a new directory, which the wrapper's own
    tests must pass on, run for real; a capture they refuse refuses the upgrade."""
    from swarms.trading.approvals import ISOLATED, CodeVersions
    from swarms.trading.code_versions import Checkout, code_version

    source = wrapper_checkout(tmp_path / "checkout")
    commit_all(source, "frozen")
    with approving(tmp_path, (source, code_version(source))) as (candidate, arguments, store):
        captures = upgraded_codex(candidate)
        commit_all(candidate, "upgrade Codex to 0.164.0")
        digest = code_version(candidate)
        roles, checks = candidate / "host/roles.toml", tmp_path / "isolation.toml"
        upgrade = arguments(digest, "--roles", str(roles), "--isolation-checks", str(checks))
        store.pause_window("fixture-2026", "operator")
        with pytest.raises(SystemExit, match="Refused: .*no recorded passing run of scripts/check_isolation.py covers"):
            approve(upgrade)
        isolated(checks, {relative: sha256(Checkout(candidate).read(relative)).hexdigest() for relative in ISOLATED},
                 roles.read_text())
        success = (captures / "success.jsonl").read_text()
        (captures / "success.jsonl").write_text(success.replace('"turn.completed"', '"turn.ended"'))
        with pytest.raises(SystemExit, match="Refused: .*the wrapper's tests fail on the checkout's captured CLI"):
            approve(upgrade)
        (captures / "success.jsonl").write_text(success)
        approve(upgrade)
        assert f"fixture-2026 code version 2 approved: {digest}" in capsys.readouterr().out
        assert CodeVersions.load(tmp_path / "code-versions.toml").versions("fixture-2026")[-1].repair_of is None


def test_the_approval_tool_approves_a_repair_with_its_read_blocked_its_rescores_identical_and_its_reads_replayed(
        tmp_path, frozen, capsys):
    from swarms.trading.approvals import CodeVersions
    from swarms.trading.code_versions import code_version
    from swarms.trading.confirmation import ATTEMPT_FAILED, DECLARED, READ, WAITING
    from swarms.trading.confirmation_records import record_sha256
    from swarms.trading.store import RunDeclaration
    from tests.confirmation_harness import Ledgers, fixture_definition
    from tests.test_confirmation import Confirmation, pick

    definition = fixture_definition(code_version=frozen[1])
    with approving(tmp_path, frozen, definition) as (candidate, arguments, store):
        read = candidate / "swarms/trading/confirmation_read.py"
        read.write_text(read.read_text() + "\n\nREPAIRED = True\n")
        repaired = commit_all(candidate, "repair the read")
        digest = code_version(candidate)
        path = str(tmp_path / "ledger.sqlite3")
        window = Confirmation(Ledgers(path, path, path, path, True), definition, bind=False)
        try:
            read_first, blocked = window.hand_off(pick(1), pick(2))
            store.pause_window(definition.window_id, "operator")
            service = window.service()
            assert window.steps(service, 4) == [DECLARED, WAITING, READ, DECLARED]
            window.deliver()
            window.read.failures += [RuntimeError("the confirmation code crashed")] * 3
            assert [service.step() for _ in range(3)] == [ATTEMPT_FAILED] * 3
            result = window.owner_reads.result(read_first)
            recorded = record_sha256(result.outcome, result.checks, result.payload_sha256)
        finally:
            window.close()
        launched = []

        def launch(digests):
            def replayed(request):
                launched.append(request)
                return digests
            return replayed

        with pytest.raises(SystemExit, match="it repairs confirmation code: approve it as a repair"):
            approve(arguments(digest), launch=launch({read_first: recorded}))
        with pytest.raises(SystemExit, match=f"Refused: .*no maintenance campaign of {definition.window_id} re-scored"):
            approve(arguments(digest, "--repair"), launch=launch({read_first: recorded}))
        sample = sorted([read_first, blocked])
        campaign = store.declare_campaign(
            window_id=definition.window_id, kind="maintenance", search_start=definition.search_start,
            search_end=definition.holdout_start, declaration={
                "candidate_code_version": digest, "candidate_commit": repaired, "seed": int(digest[:16], 16),
                "sample": sample})
        originals = {trial.id: trial for trial in store.trial_records(sample)}
        batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": f"verification:{digest}"}, runs=[
            RunDeclaration(spec=originals[trial_id].spec, symbol=originals[trial_id].symbol, rescore_of=trial_id)
            for trial_id in sample])
        for rescore in batch.pending:
            store.record_summary(rescore.id, {"daily_returns": [0.001], "commit": repaired})
        with pytest.raises(SystemExit, match=f"Refused: .*the replay of {read_first} did not reproduce"):
            approve(arguments(digest, "--repair"), launch=launch({read_first: "0" * 64}))
        assert [read["trial"] for read in launched[-1]["reads"]] == [read_first]
        approve(arguments(digest, "--repair"), launch=launch({read_first: recorded}))
        assert f"code version 2 approved: {digest}" in capsys.readouterr().out
        assert CodeVersions.load(tmp_path / "code-versions.toml").versions(definition.window_id)[-1].repair_of == \
            frozen[1]


def test_the_approval_tool_approves_a_refreeze_at_a_boundary_once_every_completed_trial_rescored_identically(
        tmp_path, frozen, capsys):
    from swarms.trading.approvals import CodeVersions, paper_cutoff
    from swarms.trading.code_versions import code_version
    from swarms.trading.store import RunDeclaration
    from swarms.trading.window_manifest import canonical_bytes, hash_data_code

    definition = window_definition(frozen[1])
    with approving(tmp_path, frozen) as (candidate, arguments, store):
        for changed in ("swarms/trading/execution.py", "swarms/trading/loop/settings.py"):
            (candidate / changed).write_text((candidate / changed).read_text() + "\n")
        refrozen_commit = commit_all(candidate, "refreeze")
        digest = code_version(candidate)
        refrozen = window_definition(digest).model_copy(update={"data_code_hashes": hash_data_code(candidate)})
        (tmp_path / "refrozen.json").write_bytes(canonical_bytes(refrozen))
        refreeze = arguments(digest, "--refreeze", "--definition", str(tmp_path / "refrozen.json"),
                             "--definition-sha256", refrozen.sha256, "--previous-definition", str(tmp_path / "window.json"),
                             "--windows", str(tmp_path / "windows"))
        span = {"search_start": definition.search_start, "search_end": definition.holdout_start}
        explored = store.declare_campaign(window_id=definition.window_id, kind="exploration", **span,
                                          declaration={"code_version": frozen[1], "input_sets": ["P"]})
        trial, = store.declare_batch(explored, sequence=1, hypothesis={"id": "h1"},
                                     runs=[RunDeclaration(spec={"variation": 1})]).pending
        summary = {"daily_returns": [0.001], "flags": []}
        store.record_summary(trial.id, summary | {"commit": "a" * 40})
        with pytest.raises(SystemExit):
            approve(arguments(digest, "--refreeze"))
        assert "--refreeze needs --definition" in capsys.readouterr().err
        with pytest.raises(SystemExit, match="Refused: .*no operator pause is in effect"):
            approve(refreeze)
        store.pause_window(definition.window_id, "operator")
        with pytest.raises(SystemExit, match="Refused: a refreeze must reproduce every completed result: no "
                                             "maintenance campaign"):
            approve(refreeze)
        maintenance = store.declare_campaign(window_id=definition.window_id, kind="maintenance", **span, declaration={
            "candidate_code_version": digest, "candidate_commit": refrozen_commit, "seed": int(digest[:16], 16),
            "sample": [trial.id]})
        rescore, = store.declare_batch(maintenance, sequence=1, hypothesis={"id": f"verification:{digest}"}, runs=[
            RunDeclaration(spec={"variation": 1}, rescore_of=trial.id)]).pending
        store.record_summary(rescore.id, summary | {"commit": refrozen_commit})
        judged = []

        def verdicts(problems):
            def judge(store, window_id, code_version, definition, approved_versions):
                judged.append((window_id, code_version, definition.sha256, approved_versions))
                return problems
            return judge

        with pytest.raises(SystemExit, match="Refused: a refreeze must reproduce every completed result: campaign 1 "
                                             "judges to another verdict than it recorded"):
            approve(refreeze, verdicts=verdicts(["campaign 1 judges to another verdict than it recorded"]))
        approve(refreeze, verdicts=verdicts([]))
        assert judged[-1] == (definition.window_id, digest, refrozen.sha256, {frozen[1]})
        printed = capsys.readouterr().out
        assert f"code version 2 approved: {digest}" in printed and f"binding definition {refrozen.sha256}" in printed
        second = CodeVersions.load(tmp_path / "code-versions.toml").versions(definition.window_id)[-1]
        assert (second.version, second.definition_sha256) == (2, refrozen.sha256)
        assert (tmp_path / "windows" / definition.window_id / "paper.toml").read_text() == paper_cutoff(refrozen)
