"""What the host has installed, as the runner reads it afresh at each campaign boundary and before each model call
(5.2, 5.6 step 1).

The runner trusts the approval files only when root alone can write them, takes its deployment from the checkout it
runs and the installed roles.toml, and compares every installed host artifact it can read, and the window's paper
cutoff, with the checkout's approved copy. sudoers and the ledger's templates stay with install-host.sh, since the
runner can't read them.
"""
from dataclasses import dataclass, field
from pathlib import Path

from swarms.trading.approvals import (CODE_VERSIONS, INSTALLED, MODEL_CONFIGURATIONS, ROLES, WINDOWS, Deployment,
                                      paper_cutoff, paper_cutoff_path)
from swarms.trading.code_versions import Checkout
from swarms.trading.loop.runner import trusted_approvals


@dataclass(frozen=True)
class Installation:
    source_root: Path
    roles: Path = ROLES
    code_versions: Path = CODE_VERSIONS
    model_configurations: Path = MODEL_CONFIGURATIONS
    installed: dict = field(default_factory=lambda: dict(INSTALLED))
    windows: Path = WINDOWS
    owner: int = 0

    def approvals(self):
        return trusted_approvals(self.code_versions, self.model_configurations, owner=self.owner)

    def deployment(self) -> Deployment:
        return Deployment.current(self.source_root, self.roles)

    def mismatches(self, definition) -> list[str]:
        """Every installed host artifact that differs from the checkout's copy, and a paper cutoff other than the one
        the window's definition sets."""
        checkout = Checkout(self.source_root)
        problems = [_differs(path, checkout.read(relative), f"the checkout's {relative}")
                    for relative, path in sorted(self.installed.items())]
        problems.append(_differs(paper_cutoff_path(definition.window_id, self.windows),
                                 paper_cutoff(definition).encode(), f"the paper cutoff of {definition.window_id}"))
        return [problem for problem in problems if problem is not None]


def _differs(path, expected, source):
    try:
        installed = Path(path).read_bytes()
    except OSError as error:
        return f"{path} is unreadable: {error.strerror}"
    return None if installed == expected else f"{path} differs from {source}"
