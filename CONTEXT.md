# Glossary

> **Status (2026-12-03): retired.**
> Window 1 ended with no surviving candidate (`plans/live-timing-replay-results.json`), and window 2 won't run: searching thousands of combinations pushes the luck bar (about 1.8-2.1 alpha Sharpe) above where genuine daily strategies live. The plumbing (`binance_archives.py`, the 1m cache, `statistics.py`, `gates.py`, `causality.py`) stays reusable for small, hypothesis-first studies.

Research into directional trading strategies on cryptocurrency perpetual markets.

## Language

### Research structure

**Campaign**:
A strategy search over a declared search universe, input set and data window.

**Input set**:
The data a campaign's hypotheses may read, such as prices only or prices plus positioning.
It fixes one common search-period start for all of the campaign's runs.

**Exploration**:
The stage of a campaign that searches the search period. Every run counts toward the
trial count, and no single run found here is a verdict.
_Avoid_: brute-force results, search verdict

**Batch**:
A set of runs declared together before any of their results exist, followed by one review:
the Planner's centre and its neighbourhood. Its runs start only once its journal line has
left the host. A campaign contains many batches.
_Avoid_: trial group, sweep

**Centre**:
The strategy spec a Planner declares for a batch, every grid parameter on its grid, with the
one or two grid parameters the batch varies and the batch's size. Every run of the batch is
the centre with only those parameters moved.

**Neighbourhood**:
The runs the loop fills a batch with around its centre (D15): with two varied parameters the
centre and one grid step each way on each, 5 runs, plus the four diagonal steps for 9; with
one, steps of 1 and 2 each way, 5 runs. At a grid edge a missing step becomes the next unused
step on the other side. The rule, not the Planner, picks the neighbours G8 judges.

**Grid parameter**:
A parameter a batch can vary, named by its path in the strategy spec: each parameter of a
node's block that the block reads at the centre's values, set or left at its default
(`nodes.<node>.<parameter>`), the entry cooldown, the horizon's hours, and the multiplier of a
stop, a take-profit or a chandelier trail. A node parameter's grid keeps only the values the
compiler accepts on the spec's timeframe with the node's other values: durations of whole bars,
and windows long enough for the block to give a value.

**Hypothesis**:
A stated market mechanism with its expected behaviour and what would disprove it. One
batch tests one hypothesis through its parameter variations.
_Avoid_: idea, strategy idea

**Run**:
One backtest of one strategy spec.

**Strategy spec**:
A strategy written as a validated composition of building blocks. Every run executes
exactly one.
_Avoid_: strategy code, strategy config

**Building block**:
A predefined, lookahead-tested piece a strategy spec is composed from: a feature, a
transform, a condition, an exit or a direction. A new block joins only at a review pause,
with the operator's explicit approval.
_Avoid_: brick (fine in conversation, not in code or docs), primitive, indicator

**Building-block proposal**:
New block code the LLM suggests with a batch. It is stored, never run, and waits for a
disposition at the next review pause. The planner sees the window's proposals with their
dispositions; one named like an existing block or an earlier proposal is not filed, and the
next planner call is told why.

**Disposition**:
The operator's recorded answer to a building-block proposal, on the host: declined, or
approved with the code version that added the block.

**Review pause**:
A stop between campaigns where the operator reviews the building blocks the LLM proposed.
It starts when proposals wait and at least two campaigns ended since the last one, and
lasts until every proposal has a disposition. Approved blocks join as a new code version;
nothing joins without the operator's yes.

**Pause**:
A stop of the runner at the next campaign boundary, until `/resume`: an operator pause
(`/pause`), a review pause, or a failures pause after two failed campaigns in a row. A
pause is pending while a campaign runs and in effect once it ends. A stop at the trial cap,
the campaign limit or the forward slots is not a pause; only a protocol change or the next
window lifts it.

**Runner stop**:
The runner stopping itself because the host no longer matches what its window or campaign
recorded: a resumed campaign no longer approved, a changed host artifact, another snapshot,
or a database that doesn't serve the window. The operator lifts it by restoring the match
or ending the campaign. Unlike a pause it needs no boundary, and unlike a window's stop at
the cap it needs no protocol change.

**Served windows**:
The windows a ledger database is bound to, each with its frozen definition's hash. The
runner refuses any other window, so a real campaign can't run in the fixture database.

**Failed campaign**:
A campaign that ends as a workflow failure, or ends without a batch before the trial cap.
Two in a row start a failures pause.

**Planner stop**:
A campaign ended by its planner instead of a batch, with a stated reason. Allowed from the
third batch on, and only while no trial of the campaign clears the DSR threshold at the current
trial count, so a stopped campaign never yields a candidate. The campaign still counts toward the
window's 10.
_Avoid_: early exit, abort

**Model provider**:
The company and CLI behind a campaign's LLM calls: OpenAI through Codex or Anthropic
through Claude Code. Campaigns alternate between them; a campaign keeps one provider.
_Avoid_: model family (clashes with research family)

**Code version**:
One approved state of a window's runtime code and host artifacts, as one digest: the
freeze, then later versions that either add approved building blocks at a review pause,
are upgrade-only versions, are repair versions or are refreeze versions. Each later one
takes effect only at a campaign boundary. The engine, being data code, changes within a
window only through a refreeze version. Every campaign records the version it ran. Version 1
and each refreeze version also bind the window to a frozen definition.

**Refreeze version**:
A code version that carries a new frozen definition of the same window, differing only in
its code: the same dates, settings, contracts and inputs, with changed data code or runtime
code. Approved at a campaign boundary with every campaign ended, once every completed trial
of the window re-scores identically under it and every ended campaign that recorded a verdict
judges again, on the snapshot those re-scores ran on, to that verdict and its candidates,
reference portfolios included. It needs a new code version, so a change of data code alone
can't be one yet. The window keeps its id, its campaigns and its counts; the ledger rebinds
to the new definition.
_Avoid_: successor window, second window

**Upgrade-only version**:
A code version that changes only the pinned CLIs and the Codex model list, with the CLIs'
captured outputs. Approved once an isolation record covers its artifacts with the installed
model configuration and the wrapper's tests pass on its captured outputs.

**Repair version**:
A code version that fixes a bug in confirmation code that blocks a read, a crash or a venue
preflight refusing coverage the data has, and changes nothing else but operational files.
Approved while the read it repairs is blocked, once its maintenance campaign re-scores
exactly its seeded sample identically at the repair's commit, and the sealed verifier, running
the service's read function on each candidate's trial as the records load it, reproduces the
terminal record of every read the read itself decided, apart from a read the preflight refused
before 2026-11-07, which never ran.
Its approval marks it as the repair of its predecessor, so a candidate's read may run under
the candidate's own version or a chain of repairs of it.

**Operational file**:
A file outside the inventories that nothing the approval, the runner, the confirmation
service or the verification children run: tests, Markdown, plans, the bot, the
workstation's files and host files that aren't host artifacts. It changes without a code
version, and an additive or repair version's commit may change it, except the wrapper suite
a later upgrade must pass as approved: `tests/test_schwarma_ask.py`, the test files it loads
(`tests/__init__.py`, `tests/checkouts.py`, `tests/conftest.py`) and the CLI captures.

**Confirmation code**:
The read computation, `confirmation_read.py`: `read_of` and everything it calls that nothing
else runs, which the sealed verifier re-runs. It is all a repair version may change. Nothing
that runs campaigns, trials, re-scores or the bot imports it, nor the approval, the owner's
commands or the sealed verifier's own code; the service loop (`confirmation.py`, which always
hands the records the read) and the records, which make every ledger write (the declaration
with its journal numbering and guards, the start markers, the call of the read on the trial
they load and its result), are trusted code. So a repair version can change no result but a
holdout read's, only through the read the replay re-runs, and neither a record nor its own
checks. A crash in the loop or the records can't be repaired within a window: its reads wait
for the roll.

**Sealed payload digest**:
The SHA-256 of a holdout read's canonical research payload: its daily and stressed returns,
trade and coin P&L, entry days and flags. The payload itself never enters a table or file the
runner reads.

**Terminal record**:
What a holdout read's result keeps: its outcome, every check's verdict and number, the
preflight evidence, the coins a delisting fallback closed and its sealed payload digest.

**Campaign boundary**:
Where a new code version takes effect: an operator pause in effect, no campaign running and
every candidate read, while the approval holds the runner lock and the confirmation lock. For
a repair version the read it repairs stays blocked and the candidates behind it wait.

**Isolation record**:
A recorded passing run of the isolation checks: the digests of the wrapper bytes it loaded,
of the installed paper server, CLI pins and model list and of the `roles.toml` it ran, taken
before it ran and unchanged at its end, with the providers it checked. Upgrade-only versions and model
configurations are approved only on one that matches them exactly.

**Sealed verifier**:
The process that replays recorded holdout reads under a repair version: the read function
the service hands its records, on each candidate's trial as the records load it, as the
confirmation user, with the confirmation service's sandbox but its ledger socket, so without
network, ledger, shared memory or writable snapshots, and with its own output suppressed. It returns one digest per read, of its terminal record; any other
output refuses the replay.

**Data code**:
The code that builds and reads snapshots, and everything it imports. The window definition
fixes it; changing it needs a refreeze.

**Runtime code**:
Every other hashed file: the strategy language, blocks, gates, statistics, store, loop,
prompts and schemas. It changes only through approved code versions.

**Host artifact**:
A file installed on the host that shapes what the loop can do: the model wrapper, schemas,
the paper server, both CLIs' isolation settings and binaries, sudoers and the ledger's roles
and grants. Part of the code version; the runner compares the installed copies with the
approved ones.

**Paper cutoff**:
The date before which the paper tool serves each paper's newest version: the window's
holdout start, written per window from its frozen definition when its first code version
is approved.

**Calibration admission**:
The freeze's check that switches sizing on: a window's settings may enable allocation at a
forward bound only when the freeze is given a simulation report whose calibration, run at
the window's settings for each trailing record, selected the window's trailing record, and
whose validation, run at byte-identical settings, passed. The definition records the
report's hash.

**Model configuration**:
The approved `roles.toml`: model ids, reasoning efforts and knowledge cutoffs. Approved on
its own path, so a newer model can be adopted between campaigns, once every OpenAI model it
names is in the installed model list and an isolation record covers it.

**Verification mode**:
The one way unapproved candidate code runs: it replays a maintenance campaign's predeclared
sample, calls no model and can't produce a candidate.

**Pooled rule**:
One rule applied to every eligible coin, with results combined into one daily return
series at an equal fixed stake per coin. The default kind of run.
_Avoid_: basket strategy, portfolio strategy

**Research family**:
The trials whose count discounts a result. Exploration runs share the ordinary family:
every trial on overlapping data, legacy and literature trials included. Literature
hypotheses also form their own literature family per data window.
_Avoid_: strategy family

**Trial count**:
The number of declared runs in a research family, including failed and repeated runs and
any overlapping research assigned to that family. It sets how much its best results are
discounted.

**Trial**:
A run as written to the trial ledger when its batch is declared, before it executes.
Failed, repeated and re-scored runs are separate trials, and so is every legacy run and
every outside trial.
_Avoid_: attempt, experiment

**Outside trial**:
A run made outside the campaign loop on a window's data, such as the live-timing replay or a
study on the window's snapshot. It is written to the ledger before it runs, belongs to no
batch, counts toward every trial count its period overlaps, and records its result once.
_Avoid_: external run, side analysis

**Trial ledger**:
The append-only record of every trial. Trial counts are read from it.

**Trial cap**:
The most trials a window's exploration campaigns may declare: 2,000, in at most 10
campaigns that declared a batch, the scope the safety simulation verified. Legacy trials
and maintenance re-scores don't count toward it. Chaining stops there and the system asks
the operator; only a protocol change lifts it.
_Avoid_: run limit, run budget

**Maintenance campaign**:
A campaign that only re-scores earlier trials, to verify a new code version at a review
pause. Its trials count toward the trial count but not the trial cap, and it never
produces a candidate.

**Holdout overlap**:
The months of a window's holdout that fall inside an LLM's training knowledge. Recorded per
campaign as the window's running maximum over every model whose text reaches its prompts; the window's money promise must hold even when the overlap makes the holdout
check worthless.

**Literature family**:
The literature hypotheses declared in one data window and every trial run for them. Its
trial count excludes all other research.

**Plateau**:
The neighbouring parameter variations in a run's batch being mostly profitable too, as
opposed to a single lucky setting. A run becomes a candidate only from a plateau. The loop,
not the planner, picks the neighbours: the adjacent grid steps around the planner's centre,
and a neighbour that trades identically doesn't count.
_Avoid_: spike (for the opposite), robustness surface

**Candidate**:
A strategy frozen at the end of exploration, or declared from outside the data, awaiting
its single read on the sealed holdout. At most three per campaign and one per hypothesis.
_Avoid_: winner, promoted strategy

**Campaign verdict**:
The deterministic outcome of a campaign's exploration: each trial's risk gate result, the
campaign's probability of backtest overfitting and its candidates, computed once with the
trial count at campaign end.
_Avoid_: campaign result, campaign score

**Confirmation**:
The stage that reads each candidate once on the sealed holdout and then follows it through
the forward period. Its results never flow back into exploration.
_Avoid_: certification, promotion

**Near-copy**:
A candidate whose search-period daily alpha correlates above 0.7 with a candidate already
selected in its campaign, or with a slot-holder of its window, over at least 365 shared
days; when the correlation can't be established it counts as a near-copy. It is skipped at
selection and refused at slot admission.

**Slot-holder**:
A candidate holding one of its window's forward slots.

**Overflow candidate**:
A candidate that passes the sealed holdout after its data window's five forward slots are
taken. Its result is recorded and it expires at the window roll; a real edge comes back
through the next window's own search.

**Holdout read**:
A candidate's single run on the sealed holdout by the confirmation service: declared with
its journal line, run only once that line has left the host and only under its execution
identity, and ended by one terminal result: passed, failed, failed on its own data, lost in
a restore or expired at the window roll.
_Avoid_: test, evaluation, promotion run

**Kill-only re-read**:
A second run on the sealed holdout of a candidate that passed its holdout read on fills a live
account can't get, made at live timing. Failing drops the candidate; passing leaves it where it
was and adds no evidence for capital.
_Avoid_: re-test, second read, appeal

**Venue preflight**:
The check before a holdout read runs its candidate: every contract active during the holdout
carries every input the candidate uses, as rows or as gaps the build recorded. Funding
settlements carry no span of their own, so on the venue that built the window their coverage is
the build's own check, which the snapshot's hashes keep. A refusal fails the read's attempt, so
the breaker stops the service and the operator decides; it never ends a read on its own.
_Avoid_: coverage check

**Execution identity**:
What a holdout read runs under: the window and the frozen definition the database serves it
with, the confirmation snapshot and the candidate's code version or an approved repair
successor of it. A host that no longer matches stops the confirmation service before any
holdout data is read.

**Breaker**:
The stop of the confirmation service after three failed attempts at one holdout read since its
last recovery event, a crash or a venue preflight refusal. The owner then fails the read on its
own data or resumes it under an approved repair version.

**Lost read**:
A holdout read a restore lost track of: declared in the journal, or in the restored ledger
without a terminal result. It may have run, so it never runs again, and it consumes a
forward slot position as if admitted.

**Window roll**:
The yearly end of a data window, recorded by the owner's closure of it. Nothing is declared
or admitted for the window afterwards; a declared read without a result and every overflow
candidate expire.

### Data

**Data window**:
A search period plus the sealed holdout that follows it, renewed yearly. All campaigns in
a window share its holdout and its five forward slots.
_Avoid_: campaign window, history

**Window manifest**:
The frozen record of a data window's protocol settings, contract identities, input
history and provenance.

**Unknown value**:
An input value the archives lack or hold inconsistently. The data stays missing, never filled
or read as zero, and the window build records it; only a strategy that asks for it with
`fill_forward` carries the last real value over a bounded number of hours, inside a counted
trial. Only inputs that feed signals may carry unknowns; prices that carry P&L and liquidation
fail the build instead.
_Avoid_: gap fill, imputed value

**Contract lifecycle**:
A perpetual contract's listing, trading stop and settlement, including any documented
rename or redenomination into a successor contract.

**Search period**:
The part of a data window before the sealed holdout. Everything in it is visible to the
search and counts as in-sample.
_Avoid_: validation data, training data, train/val folds

**Sealed holdout**:
The final block of a data window, never shown to the search and read at most once per
candidate, apart from a kill-only re-read. A kill switch: failing it drops a candidate, passing it is not evidence for
capital.
_Avoid_: test set, test months

**Forward period**:
Market data arriving after a candidate's freeze date, used to evaluate it for capital.
Hidden from the search until a later data window makes it part of its search period.
_Avoid_: paper data, live test

**Archive symbol**:
The Binance symbol whose archive directory holds a contract's data. When Binance relaunches
a coin under an old symbol, both contracts share one archive directory.

**Relaunch**:
A later contract on a reused archive symbol. The first contract keeps the plain symbol; a
relaunch is named after its listing date, so no relaunch inside the holdout shows to the
search.

**Final archive day**:
The day Binance archived under `<SYMBOL>SETTLED` when a relaunch took over the archive
symbol: the earlier contract's last day of data.

**Search universe**:
The coin perpetuals eligible for new trades on a given date, under a campaign's declared
listing and liquidity rules. It includes coins that were later delisted.
_Avoid_: coin list, selected symbols

**Trading venue**:
The exchange a strategy would actually trade on, Binance or Hyperliquid. A candidate's
sealed holdout and forward period are read on that venue's own prices, funding and fees.
_Avoid_: exchange (when the research data source is meant)

**Timeframe**:
The bar size a strategy decides on; it can act only at its bar closes.
_Avoid_: interval, frame

**Lookback**:
How many past bars a strategy's signal reads.

**Horizon**:
How many bars a trade is held.

### Measurement

**Daily return series**:
A run's gain or loss after fees and funding for each UTC day, with open positions valued
at every bar and days without a position counted as zero. The basis of every performance
metric.
_Avoid_: per-trade returns, equity curve

**Fixed stake**:
The research convention of fixed entry stakes and a one-unit concurrent notional budget.
Realized gains and losses do not change that budget; finite-account cash management is
outside this return measurement.
Maintenance tier caps and cumulative amounts use these same normalized notional units.
Converting venue currency amounts requires a declared currency value per capital unit.
_Avoid_: compounding, position sizing

**Liquidation**:
The forced close of a 1x isolated position, in practice a short, when a bar's mark price
crosses its trigger under the window's maintenance tiers. It fills at the trigger and loses
the whole stake: the exchange keeps the margin left there, so the trade's price and funding
P&L come to minus its stake, and the exit fee is charged on top.
_Avoid_: stop-out, margin call

**Worst-case liquidation**:
A strategy run's liquidation in a bar that can't show the order of events: the bar crosses
only the nearer trigger that fees and paid funding leave, opens past a trigger, or crosses one
while a funding settlement or a maintenance tier change falls inside it. The run takes the
worse outcome, a liquidation, flags it and goes on; the batch report counts them. An open
already past the trigger of the stake itself liquidates there, before that open's exits,
entries and the bar's funding; every other one liquidates at the bar's end at the dearest
price it could have had: a short's at the bar's high, a long's at the lower of the bar's high
and its most depleted trigger. A scheduled exit at an open past only
the depleted trigger can't fill, so the position holds to that liquidation and a flip's or
rebalance's replacement is cancelled. Reference
portfolios still refuse all but the first, since a worse reference return can raise a
strategy's alpha.
_Avoid_: ambiguous liquidation (the old refusal), liquidation guess

**Live timing**:
Fills at a funding settlement placed where a live account can trade them: an exit that must
collect the settlement's funding, or an entry that must not pay it, fills no earlier than 60
seconds after the stamp, since the venue may take its funding snapshot up to 15 seconds late.
_Avoid_: realistic fills, delayed fills

**Cost stress**:
A run's recorded path re-scored with trading costs above the base assumption, standing in
for spread and slippage that candles cannot show; passing it is required by the risk gate.
_Avoid_: slippage model, sensitivity run

**Benchmark basket**:
Holding every eligible coin at an equal stake over the same period. One of the three
reference portfolios.
_Avoid_: market, index

**Reference portfolios**:
Three fixed, never-searched portfolios: the benchmark basket, a long-short 30-day momentum
basket and a long-only 30-day momentum basket. Their influence is removed from a run's
returns before its deflated Sharpe ratio is computed.

**Alpha**:
A run's daily returns minus its exposure to the reference portfolios times their returns.
It keeps the run's own average edge. The risk gate judges it, not the raw returns.
_Avoid_: excess return, residual

**Risk gate**:
Fixed quantitative requirements a strategy must pass on the search period before being
considered for further evaluation.

**Deflated Sharpe ratio**:
An estimated confidence score that a run's Sharpe exceeds a trial-count-adjusted
luck threshold under the statistical model; it is not a posterior probability of an edge.
_Avoid_: p-value, significance test

**Sharpe bar**:
The annualized alpha Sharpe a result needs for the deflated Sharpe ratio threshold at the
current trial count, if its daily alpha were independent and normal: the luck bar (G1's SR₀)
plus the threshold's margin. It rises with the trial count; autocorrelated or fat-tailed alpha needs
more.

**Probability of backtest overfitting**:
The share of ways to halve a campaign's search period in which the best trial on one half
ranks in the bottom half of the other. It measures whether picking a campaign's best runs
is reliable or noise.
_Avoid_: PBO score, overfitting score

### Capital

**Out-of-sample record**:
A candidate's forward-period results counted from the day it was frozen, growing as data
arrives. Capital decisions rest on it alone.
_Avoid_: test results, OOS performance

**Progressive sizing**:
Setting a candidate's capital from a calibrated lower confidence bound of its forward
alpha's Sharpe ratio: nothing beyond the live sleeve while the bound is not positive,
full size once it is high enough, shrinking again whenever the record weakens.
_Avoid_: small capital, scale-up step

**Live sleeve**:
A tiny real-money copy of a candidate's forward trading. It measures real costs and tests
execution, and is never the evidence for a capital decision.
The current simulator treats it as a separate execution-test budget. Its amount must be
set before live trading; the simulation's allocation-loss estimates exclude it.
_Avoid_: pilot, live test

**Raw trading**:
Trading a candidate with its factor exposure left on. Window 1's paper record and its raw-P&L
rules (D19, D20) judge candidates this way, as the simulations model them. A book-level
hedge of candidates' beta would be the operator's separate risk decision.
_Avoid_: unhedged alpha

**Exposure cap**:
The live sleeve's book-wide limit on beta times notional, market and momentum exposure summed
across venues and slot-holders. It counts the operator's MA book at full notional. Collateral
limits stay per venue; the cap's level is still open.
_Avoid_: notional cap, venue cap

### Operations

**Operator message**:
A message for the operator that the runner or the confirmation service writes into its own
outbox in the ledger, in the same transaction as the change it reports. Each outbox numbers
its own messages. The operator bot sends them to Telegram; nothing else calls Telegram.
_Avoid_: notification, alert (an alert is one kind of operator message)

**Journal line**:
The operator message for each declared batch or holdout read, sent to a muted channel apart
from the operator's chat and numbered per window among its producer's lines: an off-host
record a restored ledger must match.

**Journal barrier**:
The wait before a batch's runs or a holdout read start until the bot has recorded its journal
line as delivered, so nothing runs that the journal does not hold (D16). Only the bot records
deliveries. A batch waits in the store, which hands its runs out only there: to the runner,
to verification re-scores and to the dry run alike.

**Seal**:
A fresh random nonce sent to the journal channel after a restore: an export of the channel
that holds it, and every message before it, holds every journal line sent before it.

**Narrative**:
The reporter's few sentences at the end of a campaign message. Every number in that
message comes from code.
