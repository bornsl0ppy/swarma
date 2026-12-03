import pytest

from tests.checkouts import ROOT, commit_all, copy_checkout, registry_source

PREVIOUSLY_HASHED_COMPANIONS = ("swarms/__init__.py", "scripts/build_window.py", "scripts/simulate_protocol.py",
                                "pyproject.toml", "uv.lock")
SNAPSHOT_CODE = ("swarms/trading/binance_archives.py", "swarms/trading/window_builder.py", "swarms/trading/snapshots.py",
                 "swarms/trading/universe.py", "swarms/trading/window_manifest.py", "swarms/trading/exploration_data.py",
                 "swarms/trading/confirmation_data.py", "scripts/build_window.py")


def synthetic_inventories():
    from swarms.trading.code_versions import Inventories

    return Inventories(data=("swarms/trading/data_code.py",), runtime=("swarms/trading/engine.py", "swarms/trading/registry.py"),
                       host=("host/wrapper",), registry="swarms/trading/registry.py")


def synthetic_checkout(root, modules=()):
    files = {"swarms/trading/data_code.py": "data", "swarms/trading/engine.py": "engine", "host/wrapper": "wrapper",
             "swarms/trading/registry.py": registry_source(modules),
             **{module.replace(".", "/") + ".py": f"block {module}" for module in modules}}
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    return root


def test_every_hashed_file_belongs_to_exactly_one_inventory():
    from swarms.trading.code_versions import HOST_ARTIFACTS, Checkout, block_modules, runtime_code
    from swarms.trading.window_manifest import DATA_CODE

    checkout = Checkout(ROOT)
    inventories = {"data": DATA_CODE, "runtime": runtime_code(block_modules(checkout)), "host": HOST_ARTIFACTS}
    hashed = (checkout.code_tree_files() | set(PREVIOUSLY_HASHED_COMPANIONS)
              | {path for paths in inventories.values() for path in paths})
    homes = {path: [name for name, paths in inventories.items() if path in paths] for path in sorted(hashed)}
    assert {path: names for path, names in homes.items() if len(names) != 1} == {}
    for paths in inventories.values():
        assert len(set(paths)) == len(paths)
        assert [path for path in paths if not (ROOT / path).is_file()] == []


def test_data_code_holds_what_builds_and_reads_snapshots_with_the_engine_and_the_dependencies_both_sides_use():
    from swarms.trading.code_versions import Checkout, classify

    inventory = classify(Checkout(ROOT))
    assert set(SNAPSHOT_CODE) | {"swarms/trading/execution.py", "pyproject.toml", "uv.lock"} <= set(inventory.data)
    assert {f"swarms/trading/{name}.py" for name in ("strategy", "blocks", "block_features", "block_transforms", "gates",
                                                       "statistics", "references", "campaign_data", "campaign_verdict",
                                                       "store")} <= set(inventory.runtime)
    assert set(inventory.block_modules) == {"swarms.trading.block_transforms", "swarms.trading.block_features"}


def test_data_code_imports_only_data_code_including_the_engine_snapshots_import_inside_a_function():
    from swarms.trading.code_versions import Checkout, import_closure, local_imports
    from swarms.trading.window_manifest import DATA_CODE

    checkout = Checkout(ROOT)
    assert "swarms/trading/execution.py" in local_imports(checkout, "swarms/trading/snapshots.py")
    assert import_closure(checkout, SNAPSHOT_CODE) == import_closure(checkout, [path for path in DATA_CODE if path.endswith(".py")])
    assert import_closure(checkout, SNAPSHOT_CODE) | {"pyproject.toml", "uv.lock"} == set(DATA_CODE)


def test_the_protected_wrapper_suite_holds_every_test_file_the_suite_loads():
    from swarms.trading.code_versions import WRAPPER_SUITE, WRAPPER_SUITE_SUPPORT, Checkout, import_closure

    loaded = {path for path in import_closure(Checkout(ROOT), [WRAPPER_SUITE]) if path.startswith("tests/")}
    assert loaded <= {WRAPPER_SUITE, *WRAPPER_SUITE_SUPPORT}


def test_runtime_code_imports_nothing_outside_the_inventories():
    from swarms.trading.code_versions import Checkout, classify, import_closure

    checkout = Checkout(ROOT)
    inventory = classify(checkout)
    assert import_closure(checkout, [path for path in inventory.runtime if path.endswith(".py")]) <= inventory.files()


def test_the_import_closure_follows_function_level_package_and_relative_imports_and_skips_outside_packages(tmp_path):
    from swarms.trading.code_versions import Checkout, import_closure

    files = {"pkg/__init__.py": "", "pkg/a.py": "import numpy\n\ndef late():\n    from pkg import b\n",
             "pkg/b.py": "from . import c\n", "pkg/c.py": "from .sub.d import value\n", "pkg/sub/__init__.py": "",
             "pkg/sub/d.py": "value = 1\n", "pkg/unused.py": ""}
    for relative, text in files.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(text)
    assert import_closure(Checkout(tmp_path), ["pkg/a.py"]) == set(files) - {"pkg/unused.py"}


def test_the_code_version_covers_runtime_code_block_modules_and_host_artifacts_but_not_data_code(tmp_path):
    from swarms.trading.code_versions import Checkout, classify

    inventories = synthetic_inventories()
    root = synthetic_checkout(tmp_path)
    frozen = classify(Checkout(root), inventories).code_version
    for relative in ("swarms/trading/engine.py", "host/wrapper", "swarms/trading/data_code.py"):
        original = (root / relative).read_text()
        (root / relative).write_text("changed")
        changed = classify(Checkout(root), inventories).code_version
        assert (changed == frozen) == (relative == "swarms/trading/data_code.py")
        (root / relative).write_text(original)
    extended = synthetic_checkout(root, modules=("swarms.trading.block_new",))
    assert classify(Checkout(extended), inventories).code_version != frozen


@pytest.mark.parametrize("change", ["unclassified", "symlink", "missing", "registry_code"])
def test_a_checkout_whose_files_escape_the_inventories_has_no_code_version(tmp_path, change):
    from swarms.trading.code_versions import code_version

    root = copy_checkout(tmp_path / "checkout")
    if change == "unclassified":
        (root / "swarms/trading/helper.py").write_text("value = 1\n")
    elif change == "symlink":
        (root / "swarms/trading/linked.py").symlink_to(root / "swarms/trading/store.py")
    elif change == "missing":
        (root / "swarms/trading/gates.py").unlink()
    else:
        registry = root / "swarms/trading/block_registry.py"
        registry.write_text(registry.read_text() + "import os\n")
    with pytest.raises(ValueError, match="no inventory|symlinks|missing|BLOCK_MODULES"):
        code_version(root)


def test_a_commit_and_its_clean_checkout_share_the_checked_out_inventory_and_code_version(tmp_path):
    from swarms.trading.code_versions import Checkout, Commit, classify, code_version

    root = copy_checkout(tmp_path / "repository")
    commit = commit_all(root, "approved")
    assert classify(Commit(root, commit)) == classify(Checkout(root)) == classify(Checkout(ROOT))
    assert code_version(root) == code_version(ROOT)
    with pytest.raises(ValueError, match="rev-parse"):
        Commit(root, "0" * 40)
