from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.universe import SymbolRecord, normalize_maintenance_tiers, validate_symbol_map


def canonical_bytes(value):
    payload = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checked_path(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative or not name.parts:
        raise ValueError("Manifest paths must stay inside their declared root")
    root = Path(root).resolve()
    path = root.joinpath(*name.parts)
    if not path.resolve().is_relative_to(root) or any(part.is_symlink() for part in (path, *path.parents) if part != root):
        raise ValueError("Manifest paths cannot traverse symlinks")
    return path


DATA_CODE = (
    "pyproject.toml",
    "scripts/build_window.py",
    "swarms/__init__.py",
    "swarms/trading/__init__.py",
    "swarms/trading/binance_archives.py",
    "swarms/trading/causality.py",
    "swarms/trading/confirmation_data.py",
    "swarms/trading/execution.py",
    "swarms/trading/exploration_data.py",
    "swarms/trading/protocol_settings.py",
    "swarms/trading/results.py",
    "swarms/trading/snapshots.py",
    "swarms/trading/strategy_inputs.py",
    "swarms/trading/universe.py",
    "swarms/trading/window_builder.py",
    "swarms/trading/window_manifest.py",
    "uv.lock",
)


def hash_files(source_root, paths):
    hashes = {}
    for relative in sorted(paths):
        path = checked_path(source_root, relative)
        if not path.is_file():
            raise ValueError(f"Inventory file is missing: {relative}")
        hashes[relative] = sha256(path.read_bytes()).hexdigest()
    return hashes


def hash_data_code(source_root):
    return hash_files(source_root, DATA_CODE)


class MaintenanceTier(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    units: Literal["USDT"]
    notional_cap: float | None = Field(gt=0, allow_inf_nan=False, strict=True)
    rate: float = Field(ge=0, lt=1, allow_inf_nan=False, strict=True)
    cumulative_amount: float = Field(ge=0, allow_inf_nan=False, strict=True)
    effective_at: datetime | None = None

    @field_validator("effective_at")
    @classmethod
    def utc_time(cls, value):
        if value is not None and (value.tzinfo is None or value.utcoffset() != timedelta(0)):
            raise ValueError("Maintenance effective times must use UTC")
        return value


class InputStart(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    symbol: str
    input: Literal["klines", "mark_prices", "premium_index", "funding", "metrics"]
    start: datetime

    @field_validator("start")
    @classmethod
    def utc_time(cls, value):
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("Input starts must use UTC")
        return value


class WindowDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[2] = 2
    window_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    venue: Literal["binance", "hyperliquid"]
    search_start: datetime
    holdout_start: datetime
    cutoff: datetime
    settings: ProtocolSettings
    symbol_map: tuple[SymbolRecord, ...] = Field(min_length=1)
    input_starts: tuple[InputStart, ...]
    currency_per_capital_unit: float = Field(gt=0, allow_inf_nan=False, strict=True)
    maintenance_tiers: tuple[MaintenanceTier, ...] = Field(min_length=1)
    data_code_hashes: dict[str, str] = Field(min_length=1)
    code_version: str = Field(pattern="^[0-9a-f]{64}$")
    delisting_fallback: Literal["last_mark_with_flag"]
    calibration_admission: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")

    @field_validator("search_start", "holdout_start", "cutoff")
    @classmethod
    def utc_days(cls, value):
        if value.tzinfo is None or value.utcoffset() != timedelta(0) or value.time() != datetime.min.time():
            raise ValueError("Window bounds must use UTC midnight")
        return value

    @field_validator("data_code_hashes")
    @classmethod
    def valid_hashes(cls, values):
        for path, digest in values.items():
            checked_path(".", path)
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                raise ValueError("Manifest hashes must be lowercase SHA-256")
        return values

    @model_validator(mode="after")
    def coherent(self, info: ValidationInfo):
        if not self.search_start < self.holdout_start < self.cutoff:
            raise ValueError("Window periods must be ordered")
        if pd.Timestamp(self.holdout_start) + pd.DateOffset(months=self.settings.holdout_months) != self.cutoff:
            raise ValueError("Holdout must cover the declared number of calendar months")
        if self.search_start.date().isoformat() < self.settings.search_start:
            raise ValueError("Search cannot precede the protocol's archive start")
        validate_symbol_map(self.symbol_map)
        keys = [(item.symbol, item.input) for item in self.input_starts]
        if len(set(keys)) != len(keys) or set(item.symbol for item in self.input_starts) - {record.symbol for record in self.symbol_map}:
            raise ValueError("Input starts must uniquely reference frozen symbols")
        if info.context and info.context.get("simulation"):
            if self.calibration_admission is not None:
                raise ValueError("A simulation window is never admitted")
        elif self.settings.allocation_enabled and self.calibration_admission is None:
            raise ValueError("Allocation at a forward bound needs a calibration admission: freeze the window with "
                             "--admit and the accepted final simulation report (D21)")
        elif self.calibration_admission is not None and not self.settings.allocation_enabled:
            raise ValueError("A calibration admission without allocation admits nothing")
        return self

    @property
    def sha256(self):
        return sha256(canonical_bytes(self)).hexdigest()

    def verify_data_code(self, source_root):
        if set(self.data_code_hashes) != set(DATA_CODE):
            unrecorded = sorted(set(DATA_CODE) - set(self.data_code_hashes))
            removed = sorted(set(self.data_code_hashes) - set(DATA_CODE))
            raise ValueError(f"Frozen data code inventory differs: unrecorded={unrecorded}, removed={removed}")
        current = hash_data_code(source_root)
        for relative, expected in sorted(self.data_code_hashes.items()):
            if current[relative] != expected:
                raise ValueError(f"Frozen data code hash mismatch: {relative}")

    @classmethod
    def load(cls, path, *, expected_sha256, source_root, simulation=False):
        """A frozen definition at its expected hash on its data code. `simulation` is the simulator's path alone: its
        window may allocate at a bound without an admission, since the simulation is what admission rests on."""
        definition = cls.model_validate_json(Path(path).read_bytes(), context={"simulation": simulation})
        if definition.sha256 != expected_sha256:
            raise ValueError("Window definition hash mismatch")
        definition.verify_data_code(source_root)
        return definition

    def execution_metadata(self):
        tiers = [tier.model_dump(mode="json", exclude_none=True) | {"notional_cap": tier.notional_cap}
                 for tier in self.maintenance_tiers]
        return {"symbols": {record.symbol: record.model_dump(mode="json", exclude_none=True) for record in self.symbol_map},
                "maintenance_margin_tiers": normalize_maintenance_tiers(tiers, currency_per_capital_unit=self.currency_per_capital_unit),
                "currency_per_capital_unit": self.currency_per_capital_unit,
                "window_sha256": self.sha256, "delisting_fallback": self.delisting_fallback}
