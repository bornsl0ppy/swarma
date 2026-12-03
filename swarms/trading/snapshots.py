from hashlib import sha256
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
import shutil
import tempfile
from typing import Annotated, Literal

import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarms.trading.window_manifest import WindowDefinition, canonical_bytes, checked_path, hash_data_code


BAR_COLUMNS = ("symbol", "open_time", "close_time", "available_at", "open", "high", "low", "close")
FLOW_COLUMNS = ("volume", "quote_volume", "trade_count", "taker_buy_volume", "taker_buy_quote_volume")
TABLE_COLUMNS = {
    "klines": (*BAR_COLUMNS, *FLOW_COLUMNS, "ignore"), "lifecycle_bars": (*BAR_COLUMNS, *FLOW_COLUMNS, "ignore"),
    "mark_prices": BAR_COLUMNS, "premium_index": BAR_COLUMNS,
    "funding": ("symbol", "settlement_time", "available_at", "rate", "interval_hours", "mark_price"),
    "metrics": ("symbol", "observed_at", "available_at", "open_interest", "open_interest_value",
                "top_trader_account_ratio", "top_trader_position_ratio", "global_account_ratio", "taker_long_short_ratio"),
    "eligibility": ("symbol", "day", "eligible"),
}
TABLE_CLOCK = {name: ("open_time" if name in ("klines", "lifecycle_bars", "mark_prices", "premium_index") else
                     "settlement_time" if name == "funding" else "observed_at" if name == "metrics" else "day")
               for name in TABLE_COLUMNS}


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    table: str
    path: str
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    rows: int = Field(ge=0)


class MetricsFileQuality(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    convention: Literal["start", "end"] | None
    convention_from: Literal["labels", "neighbour", "default"] | None
    file_missing: bool
    rows: int = Field(ge=0)
    missing_slots: int = Field(ge=0)
    duplicates: int = Field(ge=0)
    conflicts: int = Field(ge=0)
    off_grid: int = Field(ge=0)


_ARCHIVE_URL = r"^https://data\.binance\.vision/data/futures/um/[^?]+\.zip$"


class SourceArchive(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    url: str = Field(pattern=_ARCHIVE_URL)
    sha256: Annotated[str, Field(pattern="^[a-f0-9]{64}$")] | None
    start: datetime
    end: datetime
    quality: MetricsFileQuality | None = None
    patches: Annotated[str, Field(pattern=_ARCHIVE_URL)] | None = None

    @model_validator(mode="after")
    def ordered(self):
        if any(value.tzinfo is None or value.utcoffset() != timedelta(0) for value in (self.start, self.end)) or self.start >= self.end:
            raise ValueError("Archive receipt bounds must be ordered UTC instants")
        if (self.sha256 is None) != (self.quality is not None and self.quality.file_missing):
            raise ValueError("Only a metrics file the archive lacks has a receipt without a hash")
        return self


class ToleratedFindings(BaseModel):
    """What one archive read lacked or held inconsistently that the build accepted instead of failing; nothing was filled."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    symbol: str
    input: Literal["klines", "mark_prices", "premium_index", "funding", "metrics"]
    kind: Literal["klines", "markPriceKlines", "premiumIndexKlines", "fundingRate", "metrics"]
    interval: str | None
    start: datetime
    end: datetime
    findings: tuple[str, ...] = Field(min_length=1)


class SnapshotManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    definition: WindowDefinition
    stage: Literal["exploration", "confirmation"]
    period_start: datetime
    period_end: datetime
    artifacts: tuple[Artifact, ...]
    source_archives: tuple[SourceArchive, ...]
    tolerated: tuple[ToleratedFindings, ...]

    @model_validator(mode="after")
    def coherent_period(self):
        expected_start = self.definition.search_start if self.stage == "exploration" else self.definition.holdout_start
        if (any(value.tzinfo is None or value.utcoffset() != timedelta(0) for value in (self.period_start, self.period_end))
                or self.period_start != expected_start or self.period_end <= self.period_start
                or self.stage == "exploration" and self.period_end > self.definition.holdout_start):
            raise ValueError("Snapshot coverage must be an ordered UTC interval within its access stage")
        return self

    @property
    def sha256(self):
        return sha256(canonical_bytes(self)).hexdigest()


def _public_definition(definition):
    """The definition as the search may see it, as if nothing it records from the holdout start on had happened: listings,
    delistings with their settlements, final archive days, input starts and tiers from then are left out, so a relaunch
    inside the holdout leaves no trace on the contract it follows."""
    data = definition.model_dump(mode="json")
    records = []
    for record in definition.symbol_map:
        if record.listed_at >= definition.holdout_start:
            continue
        value = record.model_dump(mode="json")
        stopped_in_holdout = record.delisted_at is not None and record.delisted_at >= definition.holdout_start
        if stopped_in_holdout:
            value.update(delisted_at=None, settlement_price=None, settlement_source=None)
        if record.final_archive_day is not None and (stopped_in_holdout or record.final_archive_day >= definition.holdout_start):
            value.update(final_archive_day=None)
        records.append(value)
    data["symbol_map"] = records
    symbols = {record["symbol"] for record in records}
    data["input_starts"] = [item.model_dump(mode="json") for item in definition.input_starts
                            if item.symbol in symbols and item.start < definition.holdout_start]
    data["maintenance_tiers"] = [tier.model_dump(mode="json") for tier in definition.maintenance_tiers
                                  if tier.effective_at is None or tier.effective_at < definition.holdout_start]
    return WindowDefinition.model_validate(data)


def _frame(name, frame, definition, stage, endbound, visible_symbols):
    if name not in TABLE_COLUMNS:
        raise ValueError(f"Unknown snapshot table: {name}")
    clock = TABLE_CLOCK[name]
    required = set(TABLE_COLUMNS[name]) - {"ignore"}
    if not required <= set(frame):
        raise ValueError(f"Missing snapshot columns: {name}: {sorted(required - set(frame))}")
    frame = frame.loc[:, [column for column in TABLE_COLUMNS[name] if column in frame]].copy()
    for column in (clock, "close_time", "available_at"):
        if column not in frame:
            continue
        values = pd.DatetimeIndex(frame[column])
        if values.tz is None or str(values.tz) != "UTC" or values.hasnans:
            raise ValueError("Snapshot clocks must be explicit UTC")
    if frame.duplicated(["symbol", clock]).any():
        raise ValueError("Duplicate snapshot observations")
    if "available_at" in frame:
        observation = frame["close_time"] if "close_time" in frame else frame[clock]
        if (frame.available_at < observation).any():
            raise ValueError("Snapshot publication cannot precede observation")
    if set(frame.symbol) - {record.symbol for record in definition.symbol_map}:
        raise ValueError("Snapshot symbol is missing from the frozen map")
    if stage == "exploration":
        keep = (frame.symbol.isin(visible_symbols) & frame[clock].ge(definition.search_start)
                & frame[clock].lt(definition.holdout_start))
        if "close_time" in frame:
            keep &= frame.close_time.le(definition.holdout_start)
        if "available_at" in frame:
            keep &= frame.available_at.le(definition.holdout_start)
    else:
        keep = frame[clock].ge(definition.holdout_start)
        if "available_at" in frame:
            keep |= frame[clock].ge(definition.search_start) & frame.available_at.gt(definition.holdout_start)
    keep &= frame[clock].lt(endbound)
    if "close_time" in frame:
        keep &= frame.close_time.le(endbound)
    return frame.loc[keep].sort_values([clock, "symbol"]).reset_index(drop=True)


def write_snapshot(destination, definition, tables, *, stage, source_archives=(), endbound=None, tolerated=()):
    if stage not in ("exploration", "confirmation"):
        raise ValueError("Unknown snapshot stage")
    period_start = definition.search_start if stage == "exploration" else definition.holdout_start
    period_end = pd.Timestamp(endbound if endbound is not None else (
        definition.holdout_start if stage == "exploration" else definition.cutoff))
    receipts = tuple(SourceArchive.model_validate(item) for item in source_archives)
    if stage == "exploration":
        receipts = tuple(item for item in receipts if item.start < definition.holdout_start and item.end <= definition.holdout_start)
    manifest = SnapshotManifest(definition=_public_definition(definition) if stage == "exploration" else definition,
                                stage=stage, period_start=period_start, period_end=period_end,
                                artifacts=(), source_archives=receipts, tolerated=tolerated)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=destination.parent))
    try:
        artifacts = []
        for name, source in sorted(tables.items()):
            frame = _frame(name, source, definition, stage, period_end,
                           {record.symbol for record in manifest.definition.symbol_map})
            frame.attrs = {}
            path = temporary / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            path.chmod(0o640 if stage == "exploration" else 0o600)
            artifacts.append(Artifact(table=name, path=path.name, sha256=sha256(path.read_bytes()).hexdigest(), rows=len(frame)))
        manifest = manifest.model_copy(update={"artifacts": tuple(artifacts)})
        (temporary / "manifest.json").write_bytes(canonical_bytes(manifest))
        (temporary / "manifest.json").chmod(0o640 if stage == "exploration" else 0o600)
        temporary.chmod(0o750 if stage == "exploration" else 0o700)
        temporary.rename(destination)
        return manifest
    except BaseException:
        shutil.rmtree(temporary)
        raise


class _Snapshot:
    def __init__(self, root, *, expected_sha256, source_root, stage, data_code_override=None):
        """A frozen snapshot at its manifest hash. Its definition's data code must match the running code, unless a
        named outside analysis overrides that one check (protocol section 7, 2026-12-01): then the frozen and running
        data-code hashes are kept for the analysis's record, and every manifest, artifact and row check still holds."""
        self.root = Path(root)
        path = checked_path(self.root, "manifest.json")
        self.manifest = SnapshotManifest.model_validate_json(path.read_bytes())
        if self.manifest.sha256 != expected_sha256:
            raise ValueError("Snapshot manifest hash mismatch")
        if self.manifest.stage != stage:
            raise ValueError("Snapshot belongs to another access stage")
        self.data_code_override, self.data_code_hashes = data_code_override, None
        if data_code_override is None:
            self.manifest.definition.verify_data_code(source_root)
        elif not isinstance(data_code_override, str) or not data_code_override.strip():
            raise ValueError("A data-code override names its outside analysis")
        else:
            self.data_code_hashes = {"frozen": dict(self.manifest.definition.data_code_hashes),
                                     "running": hash_data_code(source_root)}
        artifacts = self.manifest.artifacts
        if len({item.table for item in artifacts}) != len(artifacts) or any(item.table not in TABLE_COLUMNS for item in artifacts):
            raise ValueError("Invalid snapshot artifact inventory")
        self.settings = self.manifest.definition.settings

    def _prepare(self, read, timeframe_hours):
        from swarms.trading.execution import MarketData
        from swarms.trading.strategy_inputs import prepare_inputs

        market = MarketData(klines=read("klines"), mark_prices=read("mark_prices"), funding=read("funding"),
                            eligibility=read("eligibility"), metadata=self.manifest.definition.execution_metadata(),
                            lifecycle_bars=read("lifecycle_bars"))
        return prepare_inputs(market, timeframe_hours=timeframe_hours, settings=self.settings,
                              premium=read("premium_index"), metrics=read("metrics"))

    def _table(self, name, *, start, end, symbols=None):
        if pd.Timestamp(end) > self.manifest.period_end:
            raise ValueError("Requested data falls outside snapshot coverage")
        artifact = next((item for item in self.manifest.artifacts if item.table == name), None)
        if artifact is None:
            raise ValueError(f"Snapshot does not contain {name}")
        path = checked_path(self.root, artifact.path)
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != artifact.sha256:
            raise ValueError(f"Snapshot artifact hash mismatch: {name}")
        if pq.ParquetFile(BytesIO(payload)).metadata.num_rows != artifact.rows:
            raise ValueError("Snapshot row count mismatch")
        clock = TABLE_CLOCK[name]
        selected = [(clock, ">=", pd.Timestamp(start)), (clock, "<", pd.Timestamp(end))]
        if symbols:
            selected.append(("symbol", "in", sorted(symbols)))
        frame = pd.read_parquet(BytesIO(payload), filters=selected).reset_index(drop=True)
        return frame.iloc[:0] if symbols is not None and not symbols else frame
