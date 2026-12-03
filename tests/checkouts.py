"""Copies of this repository's inventory files as checkouts and git repositories for tests."""
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def inventory_files():
    from swarms.trading.code_versions import Checkout, classify

    return sorted(classify(Checkout(ROOT)).files())


def copy_checkout(destination, paths=None):
    for relative in inventory_files() if paths is None else paths:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return destination


def registry_source(modules):
    return "BLOCK_MODULES = (\n" + "".join(f'    "{module}",\n' for module in modules) + ")\n"


def git(root, *arguments):
    environment = os.environ | {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           *arguments], check=True, capture_output=True, text=True, env=environment).stdout.strip()


def commit_all(root, message):
    if not (root / ".git").exists():
        git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD")
