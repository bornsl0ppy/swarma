"""The holdout read (5.3 of the phase 9 brief): a candidate's single run on the sealed holdout.

The read opens the confirmation snapshot with the matching exploration snapshot for warm-up, checks the venue preflight
against the confirmation snapshot's own coverage, whose refusal stops the attempt for the operator to decide, runs the
candidate's spec through run_summary.run_trial, the engine path of every search-period trial, and lets
gates.evaluate_holdout decide. Its research payload is sealed: only the payload's digest leaves the read, beside the
numbers of the checks.

This module is the confirmation code, the only code a repair version may change (D21): read_of and everything it
calls, which the sealed verifier re-runs. The service loop and the records that make every ledger write are trusted.
"""
from dataclasses import dataclass, replace
from urllib.parse import unquote, urlparse

import pandas as pd

from swarms.trading.confirmation_records import payload_sha256
from swarms.trading.gates import evaluate_holdout
from swarms.trading.loop.backtests import gate_input
from swarms.trading.run_summary import research_payload, run_trial
from swarms.trading.strategy import SOURCE_SETS, compile_spec
from swarms.trading.universe import venue_preflight

EXECUTION_INPUTS = ("klines", "mark_prices", "funding")
PREMIUM_SOURCES = frozenset({"premium_close", "weighted_premium"})
HOURLY_INPUTS = ("klines", "mark_prices", "premium_index", "metrics")
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
BUILD_CHECKED = ("funding",)


class PreflightRefused(Exception):
    """The venue preflight refused a read before it ran: a failed attempt, which the breaker counts, so the operator
    decides whether the data lacks coverage, and records the read as failed on its own data, or the preflight is
    wrong, and a repair resumes the read (D17)."""


@dataclass(frozen=True)
class HoldoutRead:
    """What a read found, before it is routed: whether it passed, each check's verdict and number as
    evaluate_holdout returned them, the preflight evidence, the coins a delisting fallback closed, and the digest of
    its sealed payload."""
    passed: bool
    gates: dict
    numbers: dict
    preflight: dict
    delisting_fallbacks: tuple[str, ...]
    payload_sha256: str


class HoldoutData:
    """The confirmation counterpart of CampaignData, as run_summary.run_trial reads it.

    Every input is read from the search period's start up to the cutoff, never at or after it, so indicators warm up
    on the search period. No position opens before the holdout start: the engine sees every earlier day as one no coin
    may enter on, while the strategy's own inputs and eligibility stay as they were. Fills and P&L then count from the
    holdout start (inclusive) to the cutoff (exclusive). A single-coin candidate keeps its own coin's market, with the
    whole unit budget on it, as CampaignData gives a single-coin run.
    """

    def __init__(self, exploration, confirmation):
        self.settings = confirmation.settings
        self._exploration, self._confirmation = exploration, confirmation
        self._definition = confirmation.manifest.definition
        self._prepared = {}

    def strategy_inputs(self, timeframe_hours):
        if timeframe_hours not in self._prepared:
            market, inputs, eligible = self._confirmation.prepare(timeframe_hours=timeframe_hours,
                                                                  exploration=self._exploration,
                                                                  end=self._definition.cutoff)
            self._prepared[timeframe_hours] = self._entries_from_holdout_start(market), inputs, eligible
        return self._prepared[timeframe_hours]

    def _entries_from_holdout_start(self, market):
        eligibility = market.eligibility
        holdout = eligibility.day.ge(pd.Timestamp(self._definition.holdout_start))
        return replace(market, eligibility=eligibility.assign(eligible=eligibility.eligible & holdout))


def read_of(candidate, exploration, confirmation) -> HoldoutRead:
    """The read of a candidate's trial as the records load it (confirmation_records.CandidateTrial): its spec, on its
    coin when it names one. The service hands this to the records, which call it, and the sealed verifier replays it on
    the same record, so a change here shows in a repair's replay."""
    return read_candidate(exploration, confirmation, candidate.spec, candidate.symbol)


def read_candidate(exploration, confirmation, spec, symbol) -> HoldoutRead:
    """The read itself: the preflight, then, only if it admits the read, the run and the checks."""
    evidence = preflight(confirmation, spec, symbol)
    if not evidence["admitted"]:
        reasons = evidence["reasons"]
        raise PreflightRefused(f"The preflight refused the read for {len(reasons)} "
                               f"{'reason' if len(reasons) == 1 else 'reasons'}: " + "; ".join(reasons))
    summary = holdout_summary(exploration, confirmation, spec, symbol)
    result = evaluate_holdout(gate_input(summary), settings=confirmation.manifest.definition.settings)
    fallbacks = tuple(flag.split(":", 1)[1] for flag in summary["flags"] if flag.startswith("delisting_fallback:"))
    return HoldoutRead(result.passed, result.checks, result.numbers, evidence, fallbacks,
                       payload_sha256(research_payload(summary)))


def holdout_summary(exploration, confirmation, spec, symbol) -> dict:
    """The run of a read over the exact holdout, summarized as a search-period trial is."""
    definition = confirmation.manifest.definition
    return run_trial(HoldoutData(exploration, confirmation), spec, symbol=symbol, start=definition.holdout_start,
                     end=definition.cutoff)


def required_inputs(spec) -> tuple[str, ...]:
    """The window inputs a candidate's read uses: the prices, mark prices and funding every run trades on, and the
    premium index and positioning metrics its strategy reads."""
    sources = compile_spec(spec).required_sources
    inputs = set(EXECUTION_INPUTS)
    if sources & PREMIUM_SOURCES:
        inputs.add("premium_index")
    if any(SOURCE_SETS[source] == "X" for source in sources):
        inputs.add("metrics")
    return tuple(sorted(inputs))


def preflight(confirmation, spec, symbol) -> dict:
    """D8's venue preflight on the confirmation snapshot's own coverage (5.3).

    Every contract active during the holdout must carry every input the candidate uses from the later of its listing and
    the holdout start to the earlier of its delisting and the cutoff: each expected row is a value or a recorded
    unknown. A single-coin candidate's graph reads every coin too, while only its own contract trades, without the
    contract it took over from. Rows are expected from an input's frozen start, and none in the part of an hour a contract
    lists or stops in. Recorded unknowns are the gaps the build tolerated, whether the snapshot manifest lists them or
    only the metrics archives' quality records do. Funding settlements carry no span of their own, and the window build
    that read them from the venue's archives writes a snapshot only once they cover every contract, so their coverage is
    the build's check, which the snapshot's hashes keep: a second rule could only disagree with it. The evidence counts
    what each kind covered."""
    definition = confirmation.manifest.definition
    inputs = tuple(name for name in required_inputs(spec) if name not in BUILD_CHECKED)
    records = [record if record.symbol != symbol else record.model_copy(update={
                   "predecessor_instrument_id": None, "transition_kind": None, "transition_source": None})
               for record in definition.symbol_map]
    unknowns = recorded_unknowns(confirmation.manifest, records, inputs)
    present = pd.concat([_present(confirmation, name) for name in inputs], ignore_index=True)
    coverage = _merged(pd.concat([present, unknowns.drop(columns="kind")], ignore_index=True))
    evidence = venue_preflight(inputs, coverage, venue=definition.venue, holdout_start=definition.holdout_start,
                               holdout_end=definition.cutoff, symbol_map=records, settings=definition.settings)
    counted = unknowns.groupby(["input", "kind"]).size()
    return evidence | {"checked_by_the_build": list(BUILD_CHECKED),
                       "recorded_unknowns": {name: {kind: int(count) for kind, count in counted[name].items()}
                                             for name in sorted(set(counted.index.get_level_values("input")))}}


def recorded_unknowns(manifest, records, inputs) -> pd.DataFrame:
    """The spans within each active contract's holdout where an input has no row by record: before the input's frozen
    start (declared), in the hour a contract lists or stops in (partial_hour), in a gap the snapshot manifest lists
    as tolerated (tolerated), and on a metrics day whose archive quality record shows missing slots, for the contract
    trading on that archive symbol that day (quality)."""
    definition = manifest.definition
    starts = {(item.symbol, item.input): pd.Timestamp(item.start) for item in definition.input_starts}
    spans = []
    for record in records:
        left = max(pd.Timestamp(definition.holdout_start), pd.Timestamp(record.listed_at))
        right = min(pd.Timestamp(definition.cutoff), pd.Timestamp(record.delisted_at or definition.cutoff))
        if right <= left:
            continue
        for name in inputs:
            declared = starts.get((record.symbol, name))
            if declared is not None and declared > left:
                spans.append((record.symbol, name, "declared", left, min(declared, right)))
            if name in HOURLY_INPUTS and left.ceil("h") > left:
                spans.append((record.symbol, name, "partial_hour", left, min(left.ceil("h"), right)))
            if name in ("premium_index", "metrics") and right.floor("h") < right:
                spans.append((record.symbol, name, "partial_hour", max(right.floor("h"), left), right))
    active = {record.symbol for record in records}
    for tolerated in manifest.tolerated:
        if tolerated.symbol in active and tolerated.input in inputs:
            spans += [(tolerated.symbol, tolerated.input, "tolerated", start, end)
                      for start, end in _tolerated_spans(tolerated)]
    if "metrics" in inputs:
        for receipt in manifest.source_archives:
            if receipt.quality is None or not receipt.quality.missing_slots:
                continue
            directory, start, end = _archive_symbol(receipt.url), pd.Timestamp(receipt.start), pd.Timestamp(receipt.end)
            spans += [(record.symbol, "metrics", "quality", start, end) for record in records
                      if (record.archive_symbol or record.symbol) == directory and record.listed_at < end
                      and (record.delisted_at is None or record.delisted_at > start)]
    return pd.DataFrame(spans, columns=["symbol", "input", "kind", "start", "end"])


def _tolerated_spans(tolerated) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The spans one tolerated finding record names, read from the findings the archive reader wrote. A finding of a
    kind this reader doesn't know raises, so an unread gap never passes as covered."""
    step = HOUR if tolerated.interval in (None, "1h") else pd.Timedelta(tolerated.interval.replace("m", "min"))
    spans = []
    for finding in tolerated.findings:
        listed = finding.partition("): ")[2]
        if finding.startswith("missing bars ("):
            spans += [(pd.Timestamp(time), pd.Timestamp(time) + step) for time in listed.split(", ")]
        elif finding.startswith(("absent daily files (", "files with rows off the five-minute grid (")):
            days = [pd.Timestamp(item.split(" (")[0], tz="UTC") for item in listed.split(", ")]
            spans += [(day, day + DAY) for day in days]
        elif not finding.startswith("taker buys above their totals"):
            raise ValueError(f"An unreadable tolerated finding of {tolerated.symbol} {tolerated.input}: "
                             f"{finding[:200]}")
    return spans


def _archive_symbol(url) -> str:
    """The archive symbol a daily metrics receipt's address names."""
    parts = unquote(urlparse(url).path).split("/")
    return parts[parts.index("metrics") + 1] if "metrics" in parts else ""


def _present(confirmation, name) -> pd.DataFrame:
    """The spans an input's holdout rows cover: a bar its interval and a positioning observation the hour it was
    observed in."""
    if name == "metrics":
        frame = confirmation.holdout("metrics")
        start = frame.observed_at.dt.floor("h")
        end = start + HOUR
    else:
        frame = pd.concat([confirmation.holdout(name)] + (
            [confirmation.holdout("lifecycle_bars")] if name == "klines" else []), ignore_index=True)
        start, end = frame.open_time, frame.close_time
    return pd.DataFrame({"symbol": frame.symbol, "input": name, "start": start, "end": end})


def _merged(spans: pd.DataFrame) -> pd.DataFrame:
    """Overlapping or touching spans of each contract and input joined into one."""
    if spans.empty:
        return spans.assign(start=pd.Series(dtype="datetime64[ns, UTC]"), end=pd.Series(dtype="datetime64[ns, UTC]"))
    spans = spans.assign(start=pd.to_datetime(spans.start, utc=True), end=pd.to_datetime(spans.end, utc=True))
    spans = spans.sort_values(["symbol", "input", "start"]).reset_index(drop=True)
    keys = [spans.symbol, spans.input]
    reach = spans.groupby(keys).end.cummax()
    opened = reach.groupby(keys).shift().isna() | spans.start.gt(reach.groupby(keys).shift())
    merged = spans.groupby(opened.cumsum()).agg(symbol=("symbol", "first"), input=("input", "first"),
                                                start=("start", "min"), end=("end", "max"))
    return merged.reset_index(drop=True)
