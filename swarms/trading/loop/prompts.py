"""What each loop step asks a model (5.6, D22, D27).

Prompts are built only from the typed records below, each filled from allow-listed fields of search-period records:
the window definition's search period and settings, the block registry, and this window's own exploration campaigns,
batches, trials and reviews. Nothing reads the holdout, legacy runs, the phase 7 dry run, maintenance campaigns, model
knowledge cutoffs or anything the operator wrote, so none of it can reach a model.
"""
from dataclasses import dataclass
from datetime import date, timedelta

from swarms.trading.blocks import COUNTS, DURATION_HOURS, MULTIPLIERS, QUANTILES, THRESHOLDS, registry
from swarms.trading.loop.answers import FIRST_STOP_BATCH, varied_values
from swarms.trading.loop.backtests import campaign_span
from swarms.trading.loop.reports import render_batch_report
from swarms.trading.neighbourhood import SIZES
from swarms.trading.strategy import SOURCE_SETS, compile_spec

INPUT_SET_NAMES = {"P": "prices: OHLC, volume, quote volume, trade count and taker flows per bar",
                   "F": "funding: rates and intervals of funding settlements, and the premium index",
                   "X": "positioning: open interest, top-trader and global long/short ratios, taker long/short ratio"}
GRIDS = {"D": ("durations in hours", DURATION_HOURS), "D0": ("durations in hours, or 0", (0, *DURATION_HOURS)),
         "T": ("thresholds", THRESHOLDS), "Q": ("quantiles", QUANTILES), "C": ("counts", COUNTS),
         "M": ("multipliers", MULTIPLIERS)}
SHAPES = {"per_coin": "per coin", "cross_sectional": "across coins", "market": "one market series"}
CATALOGUE_LEGEND = (
    "How to read the blocks: t is the decision bar, stamped with its UTC close time; L is hours divided by the "
    "strategy's bar hours and g is gap_hours divided by them; bars t-L+1..t are the L bars ending at t, bar t included. "
    "Missing means no value, and non-finite results are missing. A per coin block reads each coin's own series. An "
    "across coins or one market series block uses the coins taking part at t: eligible, kept by the universe filter "
    "when one is set, with every input of the strategy's long, short, filter, rebalance and exit nodes present, and "
    "with the block's own inputs present; a market series is copied to every coin. Unknown is a missing value that "
    "comes only from an across coins block leaving the coin out at t: and, or and not treat it as their definitions "
    "say, and a signal exit reads it as no exit. Warmup is the bars a block waits before its first value; a node waits "
    "its own warmup after the longest warmup among its inputs, and a coin's value is also missing unless every input "
    "is present on all of the node's warmup + 1 bars.")
SEARCH_PERIOD, CAMPAIGN_SPAN = "the whole search period", "this campaign's span"
END_REASONS = {"batch_limit": "ended after its batch limit", "budget": "ended at its call or token budget",
               "trial_cap": "ended at the window's trial cap", "workflow_failure": "ended on a workflow failure",
               "planner_stop": "ended by its planner"}


def _hours(timeframes):
    return ", ".join("1d" if hours == 24 else f"{hours}h" for hours in timeframes)


@dataclass(frozen=True)
class SearchPeriod:
    window_id: str
    start: date
    last_day: date
    input_set_starts: tuple[tuple[str, date], ...]
    timeframes: tuple[int, ...]

    @classmethod
    def of(cls, definition, settings):
        return cls(definition.window_id, definition.search_start.date(),
                   (definition.holdout_start - timedelta(days=1)).date(),
                   tuple((input_set, campaign_span(definition, ("P", input_set)).start.date())
                         for input_set in settings.input_sets), tuple(settings.timeframes))


@dataclass(frozen=True)
class Rules:
    """The protocol numbers a model needs to aim, from the window's frozen settings and the loop's."""
    listing_age_days: int
    min_daily_quote_volume: float
    base_fee_bps: float
    stress_fee_bps: float
    dsr_threshold: float
    profitable_period_fraction: float
    recent_years: int
    drawdown_volatility_multiple: float
    minimum_entries: int
    plateau_fraction: float
    pbo_threshold: float
    candidate_limit: int
    batch_limit: int
    batch_sizes: tuple[int, ...]
    liquidity_lookback_days: int
    minimum_entry_fraction: float
    concentration_days: int
    concentration_trades: int
    candidate_correlation_limit: float
    candidate_correlation_min_days: int
    pbo_blocks: int
    funding_delay_minutes: int
    metrics_delay_seconds: int
    funding_staleness_hours: int
    metrics_staleness_hours: int
    premium_staleness_bars: int
    refusals: int

    @classmethod
    def of(cls, settings, loop_settings):
        return cls(settings.listing_age_days, settings.min_daily_quote_volume, settings.base_fee_per_side * 1e4,
                   settings.stress_fee_per_side * 1e4, settings.dsr_threshold, settings.profitable_period_fraction,
                   settings.recent_years, settings.drawdown_volatility_multiple, settings.minimum_entries,
                   settings.plateau_fraction, settings.pbo_threshold, settings.campaign_candidate_limit,
                   loop_settings.batch_limit, SIZES, settings.liquidity_lookback_days, settings.minimum_entry_fraction,
                   settings.concentration_days, settings.concentration_trades, settings.candidate_correlation_limit,
                   settings.candidate_correlation_min_days, settings.pbo_blocks, settings.funding_delay_minutes,
                   settings.metrics_delay_seconds, settings.funding_staleness_hours, settings.metrics_staleness_hours,
                   settings.premium_staleness_bars, loop_settings.model_error_retries + 1)


@dataclass(frozen=True)
class Counts:
    trial_count: int
    bar: float | None
    dsr_threshold: float
    cap_trials_left: int


@dataclass(frozen=True)
class BankHypothesis:
    id: str
    mechanism: str
    expected: str
    disproof: str
    papers: tuple[str, ...]
    coins: tuple[str, ...]

    @classmethod
    def of(cls, hypothesis):
        return cls(hypothesis["id"], hypothesis["mechanism"], hypothesis["expected"], hypothesis["disproof"],
                   tuple(f"{paper['id']}v{paper['version']}" for paper in hypothesis.get("papers", ())),
                   tuple(hypothesis.get("coins", ())))


@dataclass(frozen=True)
class HypothesisSummary:
    id: str
    mechanism: str
    batches: int
    completed: int
    failed: int
    best_dsr: float | None


@dataclass(frozen=True)
class CampaignSummary:
    """An earlier exploration campaign of the window as the next drafter reads it."""
    number: int
    theme: str | None
    input_sets: tuple[str, ...]
    timeframes: tuple[int, ...]
    reason: str
    batches: int
    trial_count: int
    pbo: float | None
    pbo_status: str | None
    candidates: int
    hypotheses: tuple[HypothesisSummary, ...]
    narrative: str | None

    @classmethod
    def of(cls, campaign, end, batches, trials, narrative):
        declaration, verdict = campaign.declaration, end.verdict or {}
        tested = {batch.id: batch.hypothesis["id"] for batch in batches}
        gates = verdict.get("gates", {})
        hypotheses = []
        for hypothesis in declaration.get("hypotheses", ()):
            own = [trial for trial in trials if tested.get(trial.batch_id) == hypothesis["id"]]
            dsrs = [gates[trial.id]["dsr"] for trial in own if trial.id in gates]
            hypotheses.append(HypothesisSummary(
                hypothesis["id"], hypothesis["mechanism"],
                sum(identifier == hypothesis["id"] for identifier in tested.values()),
                sum(trial.status == "completed" for trial in own), sum(trial.status == "failed" for trial in own),
                max(dsrs, default=None)))
        return cls(declaration["number"], declaration.get("theme"), tuple(declaration.get("input_sets", ())),
                   tuple(declaration.get("timeframes", ())), end.reason, len(batches), end.trial_count,
                   verdict.get("pbo"), verdict.get("pbo_status"), len(verdict.get("candidates", ())),
                   tuple(hypotheses), narrative)


@dataclass(frozen=True)
class CampaignContext:
    """The running campaign as its planner and reporter read it."""
    number: int
    theme: str
    input_sets: tuple[str, ...]
    timeframes: tuple[int, ...]
    start: date
    last_day: date
    days: int
    bank: tuple[BankHypothesis, ...]

    @classmethod
    def of(cls, campaign):
        declaration = campaign.declaration
        return cls(declaration["number"], declaration["theme"], tuple(declaration["input_sets"]),
                   tuple(declaration["timeframes"]), campaign.search_start.date(),
                   (campaign.search_end - timedelta(days=1)).date(), (campaign.search_end - campaign.search_start).days,
                   tuple(BankHypothesis.of(hypothesis) for hypothesis in declaration["hypotheses"]))


@dataclass(frozen=True)
class BatchDesign:
    """How a batch was built: the grid parameters it moved with the values its trials ran, its centre, and the
    definition of each block the centre uses."""
    varied: str
    centre: str
    blocks: tuple[str, ...]

    @classmethod
    def of(cls, trials):
        """From the batch's trials in declaration order, the centre first."""
        moved = varied_values([trial.spec for trial in trials])
        catalog, centre = registry(), trials[0].spec
        return cls(" and ".join(f"{path} over {', '.join(_value(value) for value in values)}"
                                for path, values in moved.items()), strategy_text(centre, trials[0].symbol),
                   tuple(f"- {name}: {catalog[name].definition}"
                         for name in sorted({node["block"] for node in centre["nodes"]})))


@dataclass(frozen=True)
class ProposalSummary:
    """A building block a planner of the window proposed, with what became of it."""
    name: str
    campaign: int
    batch: int
    status: str


@dataclass(frozen=True)
class BatchSummary:
    sequence: int
    hypothesis: str
    design: BatchDesign
    report: object
    review: str | None


def catalogue(blocks) -> str:
    """The building blocks with their ports, parameter grids, input sets, timeframes, exposures and references."""
    lines = [f"Grid {name} ({label}): {', '.join(_value(value) for value in values)}"
             for name, (label, values) in GRIDS.items()]
    lines.append(CATALOGUE_LEGEND)
    for block in sorted(blocks.values(), key=lambda block: (block.category, block.name)):
        ports = ", ".join(f"{port} {kind}" for port, kind in block.inputs.items())
        parameters = "; ".join(
            f"{name} on {_grid(parameter.grid)}, default {_value(parameter.default)}"
            for name, parameter in block.parameters.items()) or "none"
        details = [f"{block.name} ({block.category}, {SHAPES.get(block.shape, block.shape)}): {ports} -> "
                   f"{block.output_type}", f"parameters: {parameters}"]
        if block.input_sets:
            details.append(f"input sets: {', '.join(sorted(block.input_sets, key='PFX'.index))}")
        if tuple(block.timeframes) != (1, 4, 24):
            details.append(f"timeframes: {_hours(block.timeframes)}")
        if block.known_exposure:
            details.append(f"exposure: {', '.join(block.known_exposure)}")
        papers = [f"{reference.title} ({reference.sample_period})" for reference in block.references
                  if not reference.post_holdout and reference.url.startswith("http")]
        if papers:
            details.append(f"references: {'; '.join(papers)}")
        lines.append("- " + "; ".join(details) + (f". {block.definition}" if block.definition else ""))
    return "\n".join(lines)


def _judging(rules: Rules) -> list[str]:
    """How a run is judged, as every role reads it."""
    return [
        f"- Every run is a strategy spec composed of the building blocks below. By default it is a pooled rule: one "
        f"rule over every coin eligible that day (listed at least {rules.listing_age_days} days, with a median daily "
        f"quote volume of at least ${rules.min_daily_quote_volume:,.0f} over the {rules.liquidity_lookback_days} days "
        "before). Each entry is sized at 1/N of the capital, with N the coins eligible at that bar whether they signal "
        "or not, so a rule holding 10 of 100 coins deploys about a tenth of it; an entry gets what is left of the "
        f"budget only while that is at least {rules.minimum_entry_fraction:.0%} of its size. Daily returns are the net "
        "P&L on that fixed capital and add up without compounding. A single-coin run needs a hypothesis that declares a "
        "coin-specific mechanism and names its coins, and stakes the whole capital on that coin.",
        f"- Returns include fees of {rules.base_fee_bps:g} bps per side, with a stress test at "
        f"{rules.stress_fee_bps:g} bps, and funding. A run needs a deflated Sharpe ratio (DSR) of at least "
        f"{rules.dsr_threshold:.2f} at the trial count, computed on its alpha: its daily return left after removing its "
        "exposure to three reference portfolios, the equal-weight market and long-short and long-only 30-day "
        "momentum, any of which is left out when it is constant or collinear. Every other gate reads the run's net "
        f"daily P&L: it needs profits under the cost stress, in at least {rules.profitable_period_fraction:.0%} of full "
        f"half-years and in the last {rules.recent_years} years, a drawdown within "
        f"{rules.drawdown_volatility_multiple:g} times its annualized volatility, at least {rules.minimum_entries} "
        f"entry days, profits without its {rules.concentration_days} best days, its best month and its best coin, and "
        f"at least {rules.plateau_fraction:.0%} of its batch's variations profitable, not counting a variation whose "
        f"daily returns equal the run's own. A single-coin run needs {rules.minimum_entries} trades instead of entry "
        f"days, and profits without its {rules.concentration_trades} best trades instead of its best days, month and "
        "coin.",
        f"- A campaign has at most {rules.batch_limit} batches of {_sizes(rules.batch_sizes)} variations, one "
        f"hypothesis each. It yields at most {rules.candidate_limit} candidates, one per hypothesis, taken by DSR and "
        f"skipping one whose daily alpha correlates above {rules.candidate_correlation_limit:g} with a candidate "
        f"already taken or shares fewer than {rules.candidate_correlation_min_days} days with it. It yields none when "
        f"its probability of backtest overfitting is {rules.pbo_threshold:g} or more or cannot be computed; that "
        f"probability uses every completed trial of the campaign, across its hypotheses, in {rules.pbo_blocks} blocks "
        "of time.",
    ]


def _refusals(rules: Rules) -> str:
    ordinal = {2: "second", 3: "third", 4: "fourth"}.get(rules.refusals, f"{rules.refusals}th")
    return (f"An answer the checks refuse comes back with the reason; a {ordinal} refused answer in one step ends the "
            "campaign.")


def strategy_language(rules: Rules) -> str:
    sources = "; ".join(f"{input_set}: " + ", ".join(f"${name}" for name, owner in SOURCE_SETS.items()
                                                       if owner == input_set) for input_set in "PFX")
    return "\n".join([
        "A strategy is a small graph of nodes. Each node applies one building block: inputs give every port of the "
        "block either the id of another node whose output has the port's type or a source of the strategy's input "
        "sets, written with a leading $; params set parameter values on the block's grids, and the others take their "
        "defaults. The graph has no cycles and no unused node.",
        f"Sources by input set: {sources}.",
        "long and short each name a bool node that opens a long or a short position on a coin where it is true, or "
        "null; at least one is set and both are never true on one coin. universe_filter names a bool node that limits "
        "which coins may trade, or null. rebalance names a bool schedule node at which holdings are rebuilt, or null.",
        "entry: trigger level (enter while the condition holds) or edge (enter when it turns true); cooldown_hours 0 "
        "or a value of grid D; opposite ignore or flip.",
        "exits: each kind at most once, and at least one exit unless rebalance is set.",
        "- horizon: hours on grid D; multiplier 1, unit fraction, input null, trail_kind chandelier.",
        "- signal: input a bool node that closes the position when true; hours null, multiplier 1, unit fraction, "
        "trail_kind chandelier.",
        "- stop and take_profit: unit fraction with a multiplier on grid T above 0 and at most 1 and input null, or "
        "unit sigma or atr with a multiplier on grid M and input a float node of that scale; hours null, trail_kind "
        "chandelier.",
        "- trail: trail_kind chandelier with a multiplier on grid M and input a float node such as an ATR, or donchian "
        "with multiplier 1 and input a float node holding a channel midline; unit fraction, hours null.",
        "Durations are hours and must hold a whole number of the strategy's bars.",
        "How a strategy runs:", *_execution(rules)])


def _execution(rules: Rules) -> list[str]:
    """How the engine runs a strategy, as every role reads it."""
    return [
        "- Decisions use a bar's close and fill at the next bar's open. A stop or take_profit triggers on a bar's close "
        "and fills at the next open, which can be past its level. Exits are checked in the order stop, take_profit, "
        "trail, signal, horizon. A sigma or atr distance is frozen at entry, sigma as a fraction of the entry price and "
        "atr as a price distance; a chandelier trail sits multiplier times its input's current value below the highest "
        "high since entry, above the lowest low for a short, and only tightens. Exits that share a unit read one input.",
        "- level enters on any bar the condition holds while the coin is flat; edge enters only on the bar it turns true "
        "and rearms after a bar without a signal, so an edge that falls in a cooldown or between rebalance bars is "
        "lost. cooldown_hours counts from an exit, and a coin re-enters on the bar it exited only as a flip or "
        "rebalance replacement. flip closes a position on an opposite signal; the reverse entry still needs every "
        "entry rule, so under edge it waits for a fresh edge.",
        "- With rebalance set, entries happen only on rebalance bars, and each rebalance bar closes a held coin whose "
        "signal no longer points its way; the other exits still fire in between. Losing eligibility or leaving the "
        "universe filter closes nothing.",
        "- Positions use 1x isolated margin: a mark price past the liquidation level between decisions liquidates the "
        "position and loses its whole stake. A bar that can't show the order of events takes the worse outcome, a "
        "liquidation, and the report says how often: one opening past the level, one crossing only the nearer level "
        "that fees and paid funding leave, and one crossing a level while a funding settlement or a margin tier change "
        "falls inside it. Funding is paid or received on positions held at each settlement, before "
        "that bar's exits and entries, so an entry at a settlement misses it and an exit then still pays it. Fees "
        "apply to the entry stake and the exit notional; the stress test reprices the same fills.",
        "- A coin enters only where long, short, rebalance and every exit input have values. While a position is "
        "held, a missing signal exit or trail input fails the whole trial on a bar its check is reached, unless a "
        "higher-priority exit closes the position first; stop and take_profit distances are read at entry only. A bar "
        "where long and short are both true on a coin that trades fails the trial too: build short as "
        "and(x, not(long)) where the two can meet.",
        "- No data before the campaign's span is loaded, so every warmup eats scored days at its start, where returns "
        "are zero.",
        f"- A funding value is usable from the first bar close more than {_quantity(rules.funding_delay_minutes, 'minute')} "
        f"after its settlement and for {_quantity(rules.funding_staleness_hours, 'hour')}; a positioning value from "
        f"{_quantity(rules.metrics_delay_seconds, 'second')} after its period, for "
        f"{_quantity(rules.metrics_staleness_hours, 'hour')}; the premium for {_quantity(rules.premium_staleness_bars, 'bar')}."]

def _quantity(value, unit):
    return f"{value:g} {unit}{'' if value == 1 else 's'}"


def drafting_prompt(number, period: SearchPeriod, rules: Rules, counts: Counts, earlier, blocks_text) -> str:
    starts = dict(period.input_set_starts)
    lines = [
        f"Draft campaign {number} of window {period.window_id}.", "",
        "You draft one exploration campaign of a research protocol that searches for directional trading strategies "
        "on Binance USD-M perpetual futures. A planner then tests your hypotheses in batches of variations, and fixed "
        "statistical gates judge every result. Your answer fixes the campaign's theme, its hypothesis bank, its input "
        "sets and its timeframes; none of them changes once the campaign is declared.", "",
        f"Search period: {period.start.isoformat()} to {period.last_day.isoformat()}, UTC days. Every result the "
        "campaign sees comes from it.",
        "Input sets, each with its first day; P is always included, and a campaign's runs start on the latest first "
        "day among its sets:",
        *[f"- {input_set}, {INPUT_SET_NAMES[input_set]}: from {starts[input_set].isoformat()}"
          for input_set, _ in period.input_set_starts],
        f"Timeframes: {_hours(period.timeframes)} decision bars; a strategy acts only at its bar closes.", "",
        "How results are judged:",
        *_judging(rules),
        f"- Every run ever declared counts as a trial, failed ones included. {_counts(counts, SEARCH_PERIOD)}"
        " Fewer, sharper hypotheses spend fewer trials.", "",
        "Papers: search arXiv with the search_papers tool. It serves only paper versions submitted before the search "
        "period ends. Cite each paper by its arXiv id and the version the tool served you in this call.", "",
        "Earlier campaigns of this window:", *(_earlier(summary) for summary in earlier), *(["- none yet"] if not earlier
                                                                                           else []), "",
        "How a strategy runs:", *_execution(rules), "",
        "Building blocks:", blocks_text, "", _refusals(rules), "",
        "Answer with a theme, a hypothesis bank (each hypothesis: the mechanism, the behaviour runs should show if it "
        "holds, the result that would disprove it, the papers it rests on, and the coins of a coin-specific mechanism "
        "or none), the input sets and the timeframes."]
    return "\n".join(lines)


def planning_prompt(campaign: CampaignContext, sequence, batches, counts: Counts, rules: Rules, window_id,
                    blocks_text, proposals=()) -> str:
    lines = [
        f"Plan batch {sequence} of campaign {campaign.number} of window {window_id}.", "",
        "You plan one batch of an exploration campaign: one hypothesis of the campaign's bank and one strategy at the "
        "batch's centre, with the grid parameters to vary around it, declared before any result exists. The batch "
        f"runs {_sizes(rules.batch_sizes)} trials, and every trial counts against every later result. You see results "
        "only through the batch summaries and reviews below.", "",
        f"Campaign {campaign.number}: {campaign.theme}",
        f"Input sets {', '.join(campaign.input_sets)}; timeframes {_hours(campaign.timeframes)}; its runs cover "
        f"{campaign.start.isoformat()} to {campaign.last_day.isoformat()} ({campaign.days} days).", "",
        "Hypothesis bank:", *(_hypothesis(hypothesis) for hypothesis in campaign.bank), "",
        "Batches so far:", *(_batch(batch) for batch in batches), *(["- none yet"] if not batches else []), "",
        "Building-block proposals of this window:",
        *(f"- {proposal.name}, with batch {proposal.batch} of campaign {proposal.campaign}: {proposal.status}"
          for proposal in proposals), *(["- none yet"] if not proposals else []), "",
        f"{_counts(counts, CAMPAIGN_SPAN)} This campaign may declare "
        f"{_many(rules.batch_limit - sequence + 1, 'more batch', 'more batches')}.", "",
        "How results are judged:", *_judging(rules), "",
        "Rules for the batch:",
        "- Name one hypothesis by its bank id; the bank never changes.",
        "- Write the centre: one strategy with every parameter on its grid. Every trial of the batch runs it with only "
        "the varied parameters moved.",
        "- Vary one or two of its grid parameters, each named by its path: nodes.<node id>.<parameter> for any "
        "parameter its node's block reads at the centre's values, set or left at its default; entry.cooldown_hours; "
        "exits.horizon.hours; exits.stop.multiplier, exits.take_profit.multiplier or, for a chandelier trail, "
        "exits.trail.multiplier. A parameter's grid holds only the values its node accepts on the centre's timeframe "
        "with its other values: durations of whole bars and windows long enough to give a value.",
        "- Choose the size: 5 trials vary one or two parameters, 9 trials vary two. The trials are the centre and its "
        "adjacent grid steps: with two parameters one step each way on each, plus the four diagonal steps for 9; with "
        "one parameter steps of 1 and 2 each way. At a grid edge a missing step becomes the next unused step on the "
        "other side, so a varied parameter needs at least 3 values on its grid, or 5 when it varies alone. Every trial "
        "must compile.",
        "- Use a timeframe the campaign declared and only its input sets.",
        "- Runs are pooled rules over every eligible coin (symbol null). A single-coin run sets symbol to a coin its "
        "hypothesis names.",
        "- A batch never stops on performance.",
        f"- From batch {FIRST_STOP_BATCH} on, while none of the campaign's trials clears a DSR of "
        f"{rules.dsr_threshold:.2f} at the current trial count, you may end the campaign instead of planning a batch: "
        "set end_campaign to why, "
        "and every batch field to null. Do so once every hypothesis has met its own disproof or cannot be tested in "
        "this window; an ended campaign still counts toward the window's campaigns.", "",
        "Strategy language:", strategy_language(rules), "",
        "Building blocks:", blocks_text, "", _refusals(rules), "",
        "Answer with the hypothesis id, the centre, the varied parameters, the size and, if the batch needs a building "
        "block the language lacks, a proposal for one (its name, what it measures, the mechanism, the sources it reads "
        "and a code sketch), else null. A proposal waits for the operator's review and never runs; one named like a "
        "building block or a proposal listed above is not filed, and the batch runs either way. The centre uses "
        "existing blocks."]
    return "\n".join(lines)


def review_prompt(campaign_number, sequence, window_id, hypothesis: BankHypothesis, design: BatchDesign,
                  report, rules: Rules) -> str:
    return "\n".join([
        f"Review batch {sequence} of campaign {campaign_number} of window {window_id}.", "",
        f"The batch tested {_hypothesis(hypothesis)[2:]}", "",
        f"It varied {design.varied} around this centre:", design.centre, "",
        "Its blocks:", *design.blocks, CATALOGUE_LEGEND, "",
        "How results are judged:", *_judging(rules), "",
        "How a strategy runs:", *_execution(rules), "",
        "Batch summary, computed by the protocol; the DSR uses the current trial count:",
        render_batch_report(report), "",
        "Write a short review, a few sentences, for the planner of the next batch: what the batch says about the "
        "hypothesis, weighed by its uncertainty. Use only the numbers above."])


def narrative_prompt(campaign: CampaignContext, ended: dict, reviews, window_id, stop_reason=None) -> str:
    best = "none" if ended["best_dsr"] is None else f"{ended['best_dsr']:.2f}"
    pbo = "not computed" if ended["pbo"] is None else f"{ended['pbo']:.2f}"
    bar = "" if ended["bar"] is None else f", where the bar is an annualized alpha Sharpe near {ended['bar']:.2f}"
    return "\n".join([
        f"Narrate the end of campaign {campaign.number} of window {window_id}.", "",
        f"Theme: {campaign.theme}", "Hypotheses:", *(f"- {hypothesis.id}: {hypothesis.mechanism}"
                                                    for hypothesis in campaign.bank), "",
        f"End: the campaign {END_REASONS[ended['reason']]} after {_many(ended['batches'], 'batch', 'batches')}"
        + (f", saying: {stop_reason}" if stop_reason else "") + "; "
        f"{_many(ended['trials_completed'], 'trial', 'trials')} completed and {ended['trials_failed']} failed; trial "
        f"count {ended['trial_count']:,} at its end{bar}; best DSR {best}; PBO {pbo}; "
        f"{_many(ended['candidates'], 'candidate', 'candidates')}.",
        "Batch reviews:", *(f"- Batch {sequence} ({hypothesis}): {review}" for sequence, hypothesis, review in reviews),
        "", "Write a short narrative, a few sentences, for the operator: what the campaign tried and what it found. Use "
        "only the numbers above."])


def _many(count, one, more):
    return f"{count:,} {one if count == 1 else more}"


def _sizes(sizes):
    return " or ".join(map(str, sizes))


def _counts(counts: Counts, span):
    bar = ("" if counts.bar is None else f", about an annualized alpha Sharpe of {counts.bar:.2f} for an independent, "
           f"normally distributed daily alpha over {span}")
    return (f"The trial count is {counts.trial_count:,} and the bar is a DSR of {counts.dsr_threshold:.2f}{bar}; "
            f"{_many(counts.cap_trials_left, 'trial remains', 'trials remain')} under the window's trial cap.")


def _earlier(summary: CampaignSummary):
    if summary.theme is None:
        return f"- Campaign {summary.number}: drafting failed; it {END_REASONS[summary.reason]} without a batch."
    pbo = (f"PBO {summary.pbo:.2f}" if summary.pbo is not None
           else f"PBO {summary.pbo_status}" if summary.pbo_status else "no PBO")
    lines = [f"- Campaign {summary.number}: {summary.theme}. Input sets {', '.join(summary.input_sets)}; timeframes "
             f"{_hours(summary.timeframes)}. It {END_REASONS[summary.reason]} after "
             f"{_many(summary.batches, 'batch', 'batches')}, at a trial count of {summary.trial_count:,}; {pbo}; "
             f"{_many(summary.candidates, 'candidate', 'candidates')}."]
    for hypothesis in summary.hypotheses:
        best = "" if hypothesis.best_dsr is None else f", best DSR {hypothesis.best_dsr:.2f}"
        lines.append(f"  {hypothesis.id}: {hypothesis.mechanism} ({_many(hypothesis.batches, 'batch', 'batches')}, "
                     f"{_many(hypothesis.completed, 'trial', 'trials')} completed and {hypothesis.failed} "
                     f"failed{best})")
    if summary.narrative:
        lines.append(f"  Narrative: {summary.narrative}")
    return "\n".join(lines)


def _hypothesis(hypothesis: BankHypothesis):
    return "\n".join([f"- {hypothesis.id}: {hypothesis.mechanism}", f"  Expected: {hypothesis.expected}",
                      f"  Disproved by: {hypothesis.disproof}",
                      f"  Papers: {', '.join(hypothesis.papers) if hypothesis.papers else 'none'}",
                      "  Coins: " + (", ".join(hypothesis.coins) + " (coin-specific)" if hypothesis.coins
                                     else "pooled rule")])


def strategy_text(spec, symbol) -> str:
    """A strategy spec on one line, as the planner and the reviewer read a batch's centre, with every parameter its
    blocks read, defaults included."""
    compiled = {node.id: node for node in compile_spec(spec).nodes}
    nodes = "; ".join(f"{node['id']} = {node['block']}(" + ", ".join(
        [f"{port}={source}" for port, source in node["inputs"].items()]
        + [f"{name}={_value(value)}" for name, value in compiled[node["id"]].params.items()
           if compiled[node["id"]].block.parameters[name].is_read(compiled[node["id"]].params)]) + ")"
        for node in spec["nodes"])
    roles = "; ".join(f"{role.replace('_', ' ')} {spec[role]}" for role in ("long", "short", "universe_filter", "rebalance")
                      if spec.get(role))
    entry = spec["entry"]
    exits = ", ".join(_exit_text(exit) for exit in spec["exits"]) or "none"
    coins = "pooled" if symbol is None else f"on {symbol} alone"
    return (f"{_hours([spec['timeframe_hours']])}, input sets {', '.join(spec['input_sets'])}, {coins}; {nodes}; {roles}; "
            f"entry {entry['trigger']}, cooldown {_value(entry['cooldown_hours'])}h, opposite {entry['opposite']}; "
            f"exits {exits}")


def _exit_text(exit):
    if exit["kind"] == "horizon":
        return f"horizon {_value(exit['hours'])}h"
    if exit["kind"] == "signal":
        return f"signal on {exit['input']}"
    if exit["kind"] == "trail" and exit["trail_kind"] == "donchian":
        return f"trail donchian at {exit['input']}"
    scale = "" if exit["input"] is None else f" of {exit['input']}"
    return f"{exit['kind']} {_value(exit['multiplier'])} {exit['unit']}{scale}"


def _batch(batch: BatchSummary):
    lines = [f"- Batch {batch.sequence} tested {batch.hypothesis}, varying {batch.design.varied} around this centre:",
             f"  {batch.design.centre}"]
    lines += [f"  {line}" for line in render_batch_report(batch.report).splitlines()]
    if batch.review:
        lines.append(f"  Review: {batch.review}")
    return "\n".join(lines)


def _grid(values):
    named = next((name for name, (_, grid) in GRIDS.items() if tuple(values) == tuple(grid)), None)
    return f"grid {named}" if named else "{" + ", ".join(_value(value) for value in values) + "}"


def _value(value):
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(_value(item) for item in value) + "]"
    return f"{value:g}" if isinstance(value, float) else str(value)
