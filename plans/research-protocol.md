# Research protocol and build plan

Status: design agreed with the operator on 2026-10-08 and revised after a first
independent validation round on 2026-10-09 (see section 10). Phases 1, 2, 3a, 3b, 4, 5, 6
and 7 are implemented; phase 3b's follow-up simulation accepted the 95% sizing bound, and a
revalidation after G3 moved to full half-years kept it (section 4). On 2026-10-19 the bound
also held without the holdout kill switch at the 2,000-trial cap but not at 4,000 or 6,000
trials, where a 99% bound for windows with holdout overlap is proposed (section 4).
Phase 6's migrations and legacy backfill went live on 2026-10-11. Phase 7's dry run ran on
2026-10-18 and emitted no candidate, and the legacy engine is deleted. Phase 8 is next.
Vocabulary is defined in [CONTEXT.md](../CONTEXT.md); use those terms.

## 1. Why

A review of the repo and of its 854 historical runs (654 June daemon runs, 200 Codex
campaign runs) found:

- The Evaluator judged every run without its family history from 2026-03-20 until
  `caa6b2d`: 520 of 637 recorded reasonings say "first run for this family".
- The risk gate used per-trade, non-annualized Sharpe (worst fold > 0.30). That equals an
  annualized Sharpe of about 2.5 on 1d and about 14 on 15m, in the worst fold. All 200
  Codex runs failed it, for the wrong reason.
- The gate's t-test was two-sided: 40 of the 42 "significant" Codex runs were significant
  losers.
- Campaign folds dropped the oldest complete fold (fixed in `399c016`), so each run was
  judged on 4 months of validation data. Sealed test months were 1-month slices
  interleaved with data the search had seen.
- The LLM Planner searched adaptively with no trial count. 12 of 654 June runs passed a
  per-run gate, which is consistent with chance.
- The universe was hand-picked (June) or today's liquid survivors (Codex campaign).
  Funding and slippage were absent.
- Codex orchestration cost about 600k tokens per run: long-lived subagents re-read their
  whole conversation for every answer (97% of tokens were cached re-reading).

Goal: a protocol in which anything that reaches full size is unlikely to be a fluke, and
smaller or brief exposures fit declared experimental loss limits, checked in simulation
before capital. It follows the principles of a colleague's quant research repo: tests
declared before results, every trial counted, deterministic verdicts, fees and funding in
every return, a point-in-time universe with delisted coins, lookahead tests, and forward
evidence before capital.

## 2. Lifecycle

```
Data window (renews yearly)
├─ Search period   Jan 2020 → Oct 2025; each campaign starts at its input set's earliest date
│    Campaigns → batches (one hypothesis + 5 or 9 variations around a centre on the protocol's grid) → runs.
│    Every run is counted. Risk gate + campaign PBO → at most 3 candidates per campaign,
│    one per hypothesis.
├─ Sealed holdout  Oct 2025 → Oct 2026. Kill switch only, read once per candidate.
└─ Forward period  from each candidate's freeze date. At most 5 candidates per window.
     Paper record (the evidence) + tiny live sleeve → progressive sizing from day 90.
```

## 3. Decisions

### Measurement

- **D1 Daily return series.** Every run produces one value per UTC day: positions valued at
  every bar, days without a position count as zero, annualized with 365 days. Every metric
  comes from it. Per-trade numbers stay as diagnostics. Why: one Sharpe means the same on
  every timeframe, drawdown includes open-trade losses, and DSR, PBO and portfolios need
  returns on a common calendar.
- **D2 Fixed stake.** A trade's daily pieces sum to its gross trade return. A pooled rule
  has a one-unit concurrent notional budget: a new entry receives the smaller of 1/N
  (N = coins eligible on the entry day) and the available budget (one minus open stakes),
  fixed for the trade; an entry with less than half of 1/N available is skipped and
  recorded. Entries on the same bar draw on the budget in a fixed pseudo-random order,
  ranked by the SHA-256 hash of the bar's open time and the symbol, so the order is
  reproducible and favours no coin. Realized gains and losses never change this research
  budget. It is a
  normalized exposure convention, not a finite trading account or a funding guarantee.
  The research liquidation approximation uses 1x isolated margin and the maintenance-margin
  tiers recorded in the window manifest. Window 1's tiers are brackets by position notional
  from the common small-coin table Binance publishes, shared by 51 coins on 2026-10-23
  (5% up to 10,000 USDT, 10% to 60,000, 12.5% to 70,000, 16.67% to 250,000, 25% to 2,500,000
  and 50% to 5,000,000), applied to every coin (decided 2026-10-22, table chosen 2026-10-23, replacing a flat 2.5% that was
  conservative only while every position sat in the first bracket, which a single-coin run
  at 100,000 USDT full size doesn't). At 1x only shorts can be liquidated: a bar whose
  mark-price high crosses the computed liquidation price closes the position there, exit fee
  included, and books the whole stake as lost before fees, as the exchange keeps the remaining
  margin (decided 2026-10-23:
  booking only the loss up to the trigger had made stricter tables book smaller losses).
  The baseline trigger ignores fees so cost stress can re-score a frozen path. A strategy
  path whose bar crosses only the trigger of the collateral that stress fees and paid
  funding leave is liquidated there: a strategy run's since 2026-11-04, which until then was
  invalid, and a reference portfolio's, which nothing re-scores, each position losing the stake
  it held since its last rebalance. A strategy run likewise takes the worse outcome, a
  liquidation, when its bar opens past a trigger or crosses one while a funding settlement or
  a maintenance tier change falls inside it, and flags each such worst-case liquidation, which
  batch reports count: an open already past the trigger of the stake itself liquidates there,
  before that open's exits, entries and the bar's funding, and every other such liquidation
  happens at the bar's end at the dearest price it could have had, a short's at the bar's high
  and a long's at the lower of that high and its most depleted trigger;
  a scheduled exit at an open past only the depleted trigger holds the position to it and
  cancels a flip's replacement. Reference portfolios still refuse those three, since a worse reference
  return can raise a strategy's alpha. Fees, funding, gaps and intrabar
  ordering can change real liquidation and fills; phase 3a tests these limits explicitly.
  This approximation does not guarantee survival or cap realized losses at the stake.
- **D3 Funding included.** A position open at a funding settlement pays or receives
  rate × its notional at the settlement-time mark price, booked on that day. Sources:
  Binance monthly `fundingRate` archives (settlement time, interval, rate) and mark-price
  klines, from Jan 2020 or listing, delisted coins included.
- **D4 Costs.** Base cost: Binance's regular taker fee, 5 bps per side on the traded notional of each
  fill (the legacy engine charged 4). **Cost stress:** the run must stay profitable at 10 bps
  per side. The benchmark basket and the reference portfolios pay the same costs and funding.

### Data

- **D5 Data window.** Search period from Jan 2020 (start of Binance futures archives) to
  12 months before the cutoff; sealed holdout = the final 12 months; each candidate's
  forward period starts at its freeze date. The window rolls forward yearly. Window 1 (cutoff Oct 2026) has a
  contaminated holdout: legacy runs trained and validated inside it.
- **D6 No train/validation split inside the search period.** The search sees every month
  whose results it is shown, so all of the search period is in-sample. Each run is scored
  on its whole span; fitted reference exposures do not create independent validation.
- **D7 Point-in-time search universe.** On each date a coin is eligible for new trades if it
  is a Binance USDT-margined coin perpetual (stock and commodity perps excluded, delisted
  coins included while they traded), listed for at least 30 days, and has a median daily
  quote volume of at least $10M over the previous 30 days, using only data before that
  date. Dropping below the floor stops new entries and never forces an exit. A delisting
  closes open positions at the contract's settlement time and price, taken from Binance's
  verified settlement record and delivery date; when that is unavailable, the predeclared
  fallback closes at the last mark-price close before trading stops and flags the run.
  Missing both makes the run invalid. A coin counts for a hypothesis on a
  date only if all of the hypothesis's inputs exist as of that date; gaps are never
  forward-filled. A manual symbol map in the window manifest handles renames and 1000x
  redenominations. When Binance relaunches a coin under its old symbol, both contracts share
  one archive directory; a record then names its archive symbol and date range, so the
  earlier contract stays in the universe as its own instrument (decided 2026-10-22). The
  first contract keeps the plain symbol and a relaunch is named after its listing date, so a
  relaunch inside the holdout never shows. Window 1 adds 9 of its 16 such contracts, about
  13 coin-years; ICP, BNX and TLM stay out because Binance never archived their first
  contracts' funding, MINA traded one hour, and three others lack dates.
- **D8 Venues.** Research runs on Binance data. A candidate's holdout and forward period are
  read on its trading venue (Binance or Hyperliquid) with that venue's prices, funding
  and fees, over the venue's own listings. A venue read requires every input the candidate
  uses to exist on that venue for the whole read period, including the full 12-month
  holdout, checked before candidate admission (positioning metrics have no
  Hyperliquid history, and Hyperliquid 1h candles reach back about 7 months); otherwise the
  candidate is read and traded on Binance only. The preflight result is recorded. HIP-3
  markets and on-chain position data are out of scope. A Hyperliquid recorder is specified in issue #14 and deferred.
  Window 1 trades on Binance (decided 2026-10-21, after the operator's USD-M futures order
  from the EU went through despite Binance's partial EU exit under MiCA); Hyperliquid stays
  the fallback venue if that access ends.
- **D9 Timeframes.** 1h, 4h and 1d by default. Others (6h, 8h, 12h) only when a hypothesis
  states why its decision schedule matters, for example 8h bars aligned with Binance
  funding settlements. Nothing shorter than 1h (enforced in the batch schema): at the cost
  stress, 15m strategies in the Codex campaign carried about 640% a year in costs.
- **D10 Inputs.** Binance 1h klines with every column (OHLC, volume, quote volume, trade
  count, taker buy volume and quote volume), funding, 1h mark-price klines, the 1h premium
  index, and
  positioning metrics (open interest, long/short ratios, taker long/short ratio) resampled
  to 1h as of each bar close. Order books, tick data and liquidation feeds are out:
  order-book depth starts in 2023 and is missing for coins delisted before then.
- **D11 Input sets.** Each campaign declares its input set, which fixes one common
  search-period start for all its runs: the latest start among its inputs. Price, funding
  and premium inputs start in Jan 2020 (or listing); positioning metrics in Dec 2021 (BTC's
  archive from Sep 2020 holds every row twice until May 2021 and is skipped). DSR uses each
  campaign's own length.

### Risk gate (search period, all deterministic)

A run becomes eligible as a candidate only if all of these hold:

| # | Check | Rule |
|---|---|---|
| G1 | Deflated Sharpe ratio of the alpha | ≥ 0.80, computed exactly as in "G1 equations" below, N = the trial count (D16) |
| G2 | Cost stress | Profitable at 10 bps per side |
| G3 | Consistency | Profitable in at least 55% of the full calendar half-years (Jan-Jun, Jul-Dec) inside the campaign's span |
| G4 | Recent era | The last 2 years of the search period profitable on their own |
| G5 | Drawdown | Worst drawdown no deeper than 2.5 × the run's annualized volatility |
| G6 | Trade count | At least 50 distinct entry days (pooled rules) or 50 trades (single-coin runs) |
| G7 | Concentration | Still profitable without its 5 best days and without its best month (pooled) or its 5 best trades (single-coin) |
| G8 | Plateau | At least half of its batch's variations profitable after base costs: the run itself counts, another variation whose daily returns are identical to the run's own doesn't, and the denominator is the batch's declared count, failed trials included as unprofitable |
| G9 | Best coin (pooled rules) | Still profitable without its single best coin |

#### G1 equations

All quantities are daily over the campaign's span of T days; Sharpe ratios are per day and
annualized (× √365) only for reporting.

- **Reference portfolios**, rebuilt at each UTC day close d over the coins eligible that day
  (D7), net of base costs on traded notional and funding, delisted coins closed at
  settlement, flat on days with fewer than 9 eligible coins:
  - B: equal-weight long every eligible coin (the benchmark basket);
  - M_LS: rank eligible coins by their 30-day return ending at the close before d; long the
    top third and short the bottom third, equal weight within each leg, half the capital
    per leg;
  - M_LO: equal-weight long the top third of the same ranking.
  If any portfolio's variance inflation factor over the span exceeds 10, M_LO is dropped
  and the drop is recorded. A portfolio with zero variance over the span is dropped and
  recorded. A run whose alpha has zero variance fails G1 as degenerate.
- **Alpha.** Fit r_t = a + b·F_t + e_t by least squares, where r_t is the run's net daily
  return and F_t the reference portfolios' returns. The alpha series is
  α_t = r_t − b·F_t = a + e_t. The residual e_t alone has zero mean by construction and is
  never used.
- **Effective sample.** Center the alpha, c_t = α_t − mean(α), and fit c_t = ρ·c_{t−1} + u_t
  by least squares, capping ρ at ±0.97 (Andrews and Monahan 1992). With
  L = ⌊4·(T/100)^(2/9)⌋, the residuals' Newey-West variance is
  S_u = [Σ u_t² + 2·Σ_{k=1..L} (1 − k/(L+1))·Σ_t u_t·u_{t−k}] / (T − 1), and
  n_eff = (1 − ρ)²·Σ c_t² / S_u.
- **Luck bar.** SR₀ = √(1/n_eff) · [(1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))], with
  γ = 0.5772 and N the trial count.
- **Deflated Sharpe ratio.** With SR = mean(α)/sd(α), skewness g₃ and kurtosis g₄ of α:
  DSR = Φ( (SR − SR₀)·√(n_eff − 1) / √(1 − g₃·SR + (g₄ − 1)/4·SR²) ). Pass at ≥ 0.80.
- The protocol simulator (phase 3b) checks this bar under correlated, fat-tailed and
  persistent returns (section 4).

Campaign-level: the probability of backtest overfitting (CSCV, 10 blocks, on the alpha
series over the campaign's common span) must be below 0.5, or the campaign produces no
candidates. Failed trials have no return series: they count as unprofitable variations in G8
and are left out of PBO and recorded. A trial whose alpha is constant on a half, such as one
that never trades or is still warming up, ranks there as zero edge and is recorded. A PBO
that cannot be computed is recorded as not computable, never as 1, and the campaign then
produces no candidates. PBO stays per campaign for window 1 (decided 2026-10-21): a
hypothesis often has only one batch of 5 near-identical variations, too few for CSCV, and
the D20a simulations verified the campaign-level rule. A simulation compares per-hypothesis
PBO before window 2.

Reported, not gated: half-year trajectory (a steady decline is flagged), funding versus
price attribution, per-coin breakdown, exposure to each reference portfolio.

Reported offline, outside the frozen pipeline (decided 2026-10-26): a candidate's exposure to
size and funding carry, which B, M_LS and M_LO leave in its alpha. A script run by the operator
reads only the exploration snapshot, fits the candidate's search-period daily returns on B,
M_LS, M_LO, SIZE and CARRY together, and reports the SIZE and CARRY exposures with their
t-statistics and the alpha left after them. It gates nothing and reaches no model. The two
series, fixed before its first run, are built like M_LS: at each UTC day close d over the
coins eligible that day, equal weight within each leg, half the capital per leg, net of base
costs and funding, flat on days with fewer than 9 eligible coins:
- SIZE: rank by mean daily quote volume over the 30 days ending at the close before d; long
  the lowest third, short the highest third;
- CARRY: rank by the sum of the funding rates settled over the 7 days ending at the close
  before d; long the lowest third, short the highest third, so both legs tend to collect
  funding.

The old clauses go: per-trade Sharpe, the two-sided p-value, the fixed -20% drawdown, the
train/validation Sharpe ratio, "15 validation trades summed across folds", and "Sharpe
above the benchmark basket" (replaced by the alpha in G1).

### Research structure

- **D12 Pooled rules by default.** A run is one rule applied to every eligible coin, pooled
  into one daily series at an equal fixed stake per eligible coin; coins without a
  position count as zero. Single-coin runs only with a declared coin-specific mechanism: a
  bank hypothesis that names its coins.
  No dedicated comparison campaign: the re-score of the 200 single-coin Codex runs (D30)
  is the single-coin reference.
- **D13 Strategy specs and building blocks.** Every run executes one strategy spec: a
  validated JSON composition of building blocks (features, transforms including
  cross-coin ranks, conditions, exits, directions). The initial block inventory comes from
  a literature-only research run (no returns computed on project data):
  the building-block inventory (kept private), 25 ranked blocks with
  evidence, sample periods and red flags. The LLM may
  propose new blocks as code at any time; a proposal is logged with its batch and never
  runs. Blocks join only at a review pause between campaigns, each with the operator's
  explicit approval after the D29 tests and a review that looks mainly for hard-coded
  hindsight (dates, coins, fitted thresholds). The operator records each proposal's
  disposition on the host: declined, or approved with the code version that added the
  block. An approved set joins as a new code version:
  the engine, existing blocks, gates and settings stay byte-identical, and a seeded sample
  of earlier trials re-scores to an identical research payload. Those re-scores form a
  maintenance campaign: they count toward the trial count but not the trial cap, and it
  never produces a candidate. Generated code never runs unreviewed. The 4 legacy signals become the first specs and must reproduce the legacy
  engine.
- **D14 Two stages.** Exploration searches the search period and produces at most 3
  candidates per campaign, one per hypothesis, ranked by G1. A candidate whose daily alpha
  over the search period correlates above 0.7 with one already selected is skipped, so a
  near-copy under another hypothesis can't take a second place (decided 2026-10-22; distinct
  hypotheses correlate around 0.15 in the simulation). Confirmation reads each
  candidate once on the holdout and follows it through the forward period. Holdout and
  forward outcomes never flow back into exploration. Literature hypotheses may skip
  exploration only if the paper version used was submitted before the holdout start, the
  hypothesis uses the paper's published parameters, and it is declared before the window's
  first result. Literature hypotheses declared in a window form one family: G1 uses N = the
  number of runs in that family, initially 5 times the number of declared hypotheses.
  Each runs on its published parameters plus a fixed neighbourhood of 4 settings on the
  protocol grid; neighbours serve only G8, so the published setting must sit on a plateau.
  It still runs through G2-G9 on the search period. This independently declared family is
  the sole exception to D16's overlapping-campaign aggregation: its N excludes other
  research, while its trials still count toward overlapping exploration campaigns. Every
  declaration still enters the ledger, and failures, repeats and re-scores increase its N. Any hypothesis
  selected or changed after results are seen uses ordinary exploration and D16 instead.
  Window 1 declares no literature hypotheses (decided 2026-10-26): the literature review found
  none with strong, independent, cost-aware evidence on liquid perpetuals (section 5), and the
  loop has no declaration path yet. Window 2's build adds that path before its first result.
- **D15 Batches.** One batch = one hypothesis (mechanism, expected behaviour, what would
  disprove it) plus 5 or 9 variations on a grid the protocol fixes, so variations cannot be
  re-centred on the last best result. All declared before any result exists. A batch stops
  early only on workflow failure, never on performance. Within a campaign a strategy
  structure belongs to one hypothesis: a plan that repeats a structure declared under
  another hypothesis id is refused. The planner declares a centre on the grid and one or two
  parameters to vary, each with at least 3 grid values (5 when only one varies; a duration's
  grid keeps only whole bars of the centre's timeframe), and the loop
  fills the variations as the adjacent grid steps around it: the centre and one step each way on each parameter (5),
  plus the four diagonal steps (9), or steps of 1 and 2 each way when one parameter varies
  (5); at a grid edge a missing step is replaced by the next unused step on the other side
  (decided 2026-10-22, as D14 fixes the literature neighbourhood; sizes fixed 2026-10-23). The planner chooses where to
  look; the rule chooses which neighbours G8 judges.
- **D16 Trial count.** Every run counts: failed, repeated, earlier campaigns' runs on the
  same coins and overlapping periods, re-scores after code fixes, and analyses run outside
  the runner. A single-coin follow-up counts as one trial per coin. Trials are written when
  a batch is declared, before execution. June's 654 and Codex's 200 runs count toward later
  exploration campaigns on overlapping data and are hidden from every prompt. They never
  recorded their data start, so each counts toward any search period that begins before its
  data end (the data cutoff for Codex runs, the run time for June runs). Pooled campaigns
  trade every eligible coin, so trials on any coin count. D14 defines
  the separate independently declared literature family. Gate results during a
  campaign are provisional; the verdict uses the trial count at campaign end. A window's
  campaigns declare at most its trial cap (D28); the trial count and the resulting bar are
  reported on Telegram. The trial count never decreases, even through a restore (decided
  2026-10-22): a declared batch runs only once its journal line has reached a muted
  Telegram chat off the host, and after any restore a root-owned marker keeps the runner and
  confirmation stopped until a reconcile command matches every line of the exported journal
  against the restored ledger; a window whose missing declarations can't be restored
  retires.

### Confirmation and capital

- **D17 Holdout as kill switch.** A candidate is read once on the holdout, on its trading
  venue: it must stay profitable under the cost stress, within G5, G7 and (pooled) G9.
  Failing drops it; passing is not evidence for capital. No cap on holdout reads. A failed
  candidate is never tweaked and re-read. A candidate whose read passed on fills a live account
  can't get gets one kill-only re-read at live timing, which can drop it and never promotes it
  (decided 2026-12-01, section 7). A confirmation service, the only process that can
  see holdout data, reads each candidate automatically as soon as its campaign ends and
  posts the result (decided 2026-10-23): the read is fixed history, so its timing can't
  change the result, and reading at once lets chaining stop when the slots fill (D28). The
  operator's message carries the full result: pass or fail, each check's number (G2, G5,
  G7, G9) and the candidate's slot, overflow or near-copy outcome, stating that a holdout
  result can only kill a candidate. It goes through an outbox the runner can't read, so no
  result reaches a model. A read that fails 3 times stops the confirmation service and
  alerts the operator; nothing is dropped automatically, and the waiting candidates stay
  unread. When the failure comes from the candidate's own data, such as a coin without a
  settlement price (an invalid run under D7), the operator records the read as failed with
  the owner command and that candidate drops; when it comes from a bug in the confirmation
  code, a repair version (D21) fixes it before the reads resume; a bug in the engine, which
  is data code frozen with the window, leaves those candidates waiting until the window's
  roll, where they expire like overflow (decided 2026-10-23). A venue preflight that refuses
  a read fails its attempt the same way, so the operator decides whether the data lacks the
  coverage or the preflight is wrong; a refusal never ends a read on its own (decided
  2026-11-07).
- **D18 Forward slots.** At most 5 candidates enter the forward period per data window,
  shared by all its campaigns. A candidate whose search-period alpha correlates above 0.7
  with one already holding a slot in the window is not admitted (D14). A candidate that
  passes the holdout after the slots are taken is an overflow candidate: its holdout result
  is recorded and it expires at the window roll, never taking a later window's slot
  (decided 2026-10-22, since no simulation covers a record that predates its admission). A
  real edge comes back through the next window's own search.
- **D19 Forward period.** The out-of-sample record is a paper record on the trading venue's
  data, counted from the candidate's freeze date: signal at bar close, fill at the next
  open, or at live timing where that open is a funding stamp (amended 2026-12-01, section 7),
  venue fees and funding. It can be computed from recorded bars after the fact. A
  tiny live sleeve (positions of $20-50; venue minimums are 5 USDT on Binance and $10 on
  Hyperliquid) measures real fills against paper fills and tests execution. Drop rules:
  raw P&L net-losing at day 90, forward alpha Sharpe below 0 after 12 months, or breaking G5.
  A dropped
  candidate is never tweaked. Window 1 trades candidates raw (decided 2026-10-26): the paper
  record, these drop rules and D20's zero-size rule use the candidate's own P&L with its
  factor exposure, as the D20a simulations model it (exposure 0.5 to B, 0.2 to M_LS and 0.1 to
  M_LO, with D19's and D20's raw-P&L rules applied). A book-level hedge of candidates' beta,
  if the live sleeve adds one, is the operator's risk decision and stays out of the
  candidates' paper records; hedged versions of these rules are revisited for window 2.
- **D20 Progressive sizing.** Monthly, from day 90. Forward alpha = forward daily returns
  minus the reference portfolios' returns times the exposures b measured on the search
  period and frozen at the freeze date. Size = the 95% lower confidence bound of the forward
  alpha Sharpe divided by 1.0, clamped to [0, full size]: nothing beyond the live sleeve
  until the bound is positive, full size once the bound at that monthly check reaches 1.
  The bound is SR − z·σ(SR), annualized, with σ(SR)² = (1 − g₃·SR + (g₄ − 1)/4·SR²) /
  (n_eff − 1) on the forward alpha, as in G1. Because it is re-checked monthly, it is not a
  per-candidate 95% guarantee; the bound level (95% to start) is a protocol number that the
  phase 3b simulator calibrates to meet the window targets (D20a). Size is zero whenever
  cumulative raw P&L is negative. The bound uses the weaker of the
  whole record and its last 12 months, so decay shrinks the size. The operator chose a
  24-month trailing record instead (2026-10-22): one year's Sharpe wobbles by about ±1.0, so
  the 12-month record zeroes a true-2.0 candidate in about a third of its months, against
  about one in eight at 24 months, at the price of cutting a dying edge about half as fast.
  It applies only if the D20a simulation passes with it; otherwise the 12 months stay. The final
  simulation's v8 run passed with it (2026-10-26, section 4), so window 1 uses the 24-month
  record. Full size is the
  operator's risk budget per strategy: 100,000 USDT for window 1 (raised from 50,000 on
  2026-10-21); window definitions use it as `currency_per_capital_unit`, and each new window
  may set a new one. The operator may lower full size or stop a strategy at any time, since
  that only removes risk; raising it waits for the next window (decided 2026-10-22). A
  candidate whose whole-record bound is still at or below zero when its forward record
  reaches 3 years retires (decided 2026-10-21, defined on the whole record on 2026-10-22):
  its live sleeve stops and it is never sized again; its paper record may continue for
  information. The whole record decides because the trailing record of a true-2.0 candidate
  sits at or below zero about a third of the time, so one trailing check would retire about
  a third of real edges, against about 4% on the whole record; about 95% of no-edge
  candidates retire either way. Three years is the forward horizon the D20a simulations
  verify, so a no-edge candidate gets no unverified chances after it.
- **D20a Window targets.** Per data window, over the whole pipeline (search gates, kill
  switch, forward slots, sizing): at most a 5% chance that any no-edge candidate reaches
  full size; expected loss from no-edge candidates at most 0.05 of one year's full-size
  volatility, and at most 0.25 in the 1-in-20 worst case. Discovery rates are reported,
  not targeted. The evaluation horizon, loss denominator, estimator and Monte Carlo
  tolerances are frozen before phase 3b simulations. These are acceptance targets for the
  simulated policy, not guarantees about real-market losses.
  The simulations cover 10 to 30 campaigns and three forward years per window. They
  exclude the fixed-dollar live sleeve, treated as a separate execution-test budget
  until the operator sets its amount. These finite-scope results cannot validate
  unlimited campaign chaining or a sleeve-inclusive loss target. Because the research
  models may know part of a window's holdout (D26), the targets must also hold with the
  holdout kill switch disabled; where they do not, windows with holdout overlap get
  stricter forward rules before any sizing. The checks of 2026-10-19 (section 4) found that
  they hold without the kill switch at the 2,000-trial cap, so no stricter rule applies
  within it. Above the cap they failed the split check, and sizing at the 99% bound restored
  them at 6,000 trials; that rule is proposed, not adopted. Over the 6-year forward
  horizon of the final simulation the three targets stay the same numbers for the whole
  horizon (decided 2026-10-23): a window's budget for no-edge losses doesn't grow because its
  candidates are followed longer. The mean null loss is judged by the larger of two upper
  bounds, the split estimate's and the direct estimate's (the direct mean window loss plus 2.5
  standard errors); the split check, which compares them, is reported and no longer fails a
  scenario (decided 2026-10-26, after the final simulation's v7 validation failed on the split
  check alone, section 4). The direct bound takes 2.5 standard errors where the other bounds
  take 2, because most windows lose nothing and a few lose much: at a true mean loss of 0.05,
  2 standard errors would pass wrongly 4.1% of the time against the 2.3% promised, and 2.5
  pass wrongly 1.9% of the time (a coverage check on v7's persistent records, section 4). The check exists so an understated split estimate is never
  trusted, and taking the larger bound does that directly; a rerun of the old rule on new
  seeds was ruled out as fishing for a pass, so v8 reruns calibration and validation on
  fresh seeds under the new rule. Campaigns that end early or
  differ in size keep the targets too: the checks of 2026-10-21 at 10 campaigns of 1 batch
  of 5 variations, of 5 batches of 5, and of 1-20 batches of 5-10 passed without the kill
  switch, so the loop forbids no campaign shape (section 4).
- **D21 Protocol freeze.** Protocol numbers come only from the hashed window manifest;
  `SCHWARMA_*` environment overrides are removed. Code and prompts are hashed per window
  and enforced. A window's runtime code may move through approved code versions: the first
  is the freeze, and each later one either adds only building blocks approved at a review
  pause (D13), or changes only the pinned CLIs and the Codex model list, approved after the
  four D23 isolation checks pass on the new artifacts and the wrapper's tests pass on the
  new CLI's captured outputs (decided 2026-10-22, so a forced upgrade can't lock a provider
  out for the rest of the window). The isolation run is recorded, and an upgrade or a new
  model configuration is approved only on a passing run of exactly what it approves. Each
  takes effect at a campaign boundary with every candidate read finished. A repair version
  fixes a bug in the confirmation code that blocks a read, a crash or a preflight refusing
  coverage the data has, in the read computation the sealed comparison re-runs, which is
  runtime code (decided 2026-10-23, the preflight 2026-11-07):
  the maintenance campaign's seeded sample re-scores to an identical payload, every earlier
  holdout read the read itself decided reproduces its recorded terminal record, payload
  digest included, in a sealed comparison that reveals nothing new (a read failed on its own
  data keeps its outcome, and a read the preflight refused before refusals failed attempts
  isn't replayed, since it never ran), no
  gate, setting, prompt or schema changes, and the operator approves it. It is approved as
  the repair of its predecessor, at a campaign boundary with its read blocked by the
  breaker, and a read may run under its candidate's version or a chain of repairs of it. A
  fix that reproduces every earlier result exactly can't be tuning, and a blocked read
  produced no result to tune towards. Outside the hashed code, a later version's commit
  changes only tests, docs, plans and operational files (the bot, workstation and
  non-artifact host files), and only an upgrade changes the wrapper's tests and CLI
  captures. The service loop and the records, which make every ledger write (the declaration
  with its numbering and guards, the start markers, the call of the read on the trial they
  load and its result), are outside what a repair may change, so a repair changes a read
  only through the read the sealed comparison re-runs; a crash there waits for the roll,
  like an engine bug in a pending read. The engine is data code, fixed by the window's
  definition, so it changes within a window only through a refreeze version (decided
  2026-11-04): a later version that binds the window to a new definition differing from the
  one it froze last only in its code version and data code hashes, approved at a campaign
  boundary with every campaign ended and every candidate read, once a maintenance campaign
  has re-scored every completed trial of the window identically under it and every ended
  campaign that recorded a verdict judges again, on the snapshot those re-scores ran on, to
  that verdict and its candidates' dated alpha, its reference portfolios recomputed there (a
  reference change that left every recorded number equal wouldn't show, so the reference
  portfolios' frozen oracle tests guard their code). A refreeze needs a new code version, which
  hashes runtime code and host artifacts only, so a change of data code alone can't be one yet.
  The window keeps its
  id, campaigns and counts, and the ledger rebinds to the new definition. A change that
  reproduces every completed result can't be tuning; one that would alter a completed result
  waits for the next window. Each campaign runs one version and records it, and the data
  snapshot depends only on the data code, so a new version needs no rebuild unless it is a
  refreeze. Version 1 and each refreeze version bind the window to a frozen definition and
  the search-only form its snapshot carries. The runner compares
  the installed host artifacts and the window's paper cutoff with the approved ones at
  start, at each campaign boundary and before each model call, and stops on any mismatch.
  Model ids are fixed per campaign and recorded in its declaration, so a newer model is
  adopted by starting a new campaign, once its model configuration is approved: every OpenAI
  model must be in the installed model list, and the approval reruns the isolation checks; a model configuration or code change under a running
  campaign stops the runner instead of being adopted mid-campaign. Calibration admission
  (decided 2026-10-22): a window's settings switch allocation on at a forward bound only
  when its freeze is given a simulation report that accepted that bound with byte-identical
  protocol settings, and the definition records that report's hash; without one the freeze
  keeps allocation off and refuses a real window. The operator changes protocol numbers only
  for the next window, declared at the current window's cutoff, never mid-window and never
  through an LLM.

### Visibility and isolation

- **D22 Data access.** The data window exposes search, holdout and forward data through
  separate accessors; only confirmation code may call the holdout and forward ones
  (enforced by an import-lint test). Prompts are built from allow-listed fields of
  new-protocol search-period records, never by filtering keys. Each data window is built as
  two snapshots: an exploration snapshot holding only the search period, readable by the
  runner's OS user, and a confirmation directory holding holdout and forward data, owned by
  a separate confirmation user. The yearly roll builds the next window's snapshots; nothing
  is moved.
- **D23 LLM isolation.** Every research LLM call runs through a dedicated Codex home
  (`CODEX_HOME` with its own login and a minimal `config.toml`) from an empty working
  directory, with every tool that can reach files, a browser or other agents disabled:
  `shell_tool`, `unified_exec`, `view_image`, `browser_use`, `browser_use_external`,
  `in_app_browser`, `computer_use`, `apps`, `plugins`, `multi_agent`, `hooks` and skills.
  The only MCP server is our paper server. For each paper it serves the newest version
  submitted before the holdout start, read from the window's own paper cutoff, which the
  approval of the window's first code version writes from its frozen definition, fetched by its versioned address; it re-fetches that
  version's abstract instead of passing search results through (arXiv search shows the
  latest version); it omits papers with no earlier version; and it logs id, version and
  date. Example: He et al. (2212.06888) has a v7 from 2026-09-17, so the server serves v6
  from 2024-08-21. There is no web search. Research Codex calls run as a dedicated OS user
  that cannot read the repo, the data, `.env` or the confirmation directory. Acceptance
  needs four checks: an effective runtime capability inventory exposing only the paper tool,
  including inherited configuration, built-in tools and loaded skills;
  forced shell and file requests that fail as unavailable tools in Codex's event log;
  direct reads by that OS user that fail with permission denied; and canary tokens (one
  beside the holdout data, one in a later-version paper fixture) that never appear in any
  answer. Both providers' calls (D26) pass all four checks. Model ids and knowledge
  cutoffs are recorded per call. These limits apply only
  to the research loop's calls; development work keeps full tools.
- **D24 Reporting.** Operator directives no longer reach the Planner. The reporter LLM never
  sees confirmation outcomes; confirmation messages are sent by deterministic code. The
  runner accepts four Telegram commands, only from the operator's chat (decided 2026-10-20):
  `/status`, `/batches` (the latest batch summaries), `/pause` (stop at the next campaign
  boundary) and `/resume`, which clears operator and failures pauses (D28), and a review
  pause once every proposal has a disposition, but never a D28 stop. None reaches the
  Planner, and building blocks are approved only on the host (D13).

### LLM and operations

- **D25 Roles.** The Planner proposes batches; one reporter call per batch summarizes for the
  next Planner call, and the summary is kept in the ledger. No per-run verdicts: selection is
  deterministic. Telegram (decided 2026-10-20, issue #9) gets a message when a campaign is
  declared and when it ends, plus immediate alerts: a candidate emerging, a review pause
  waiting for approval, a failures pause (D28), the trial cap reached or the forward slots
  filled, a provider login to reseed, a crash the runner cannot recover from, and a
  usage-limit wait over 3 hours. Declarations, alerts and every number come from
  deterministic code; the reporter adds only a short narrative to the campaign-end message.
  Batch summaries are sent on request. The runner writes each message into the ledger with
  the change it reports, and a separate bot sends them and answers the commands (D24). The
  bot sits outside the hashed code, since it can't change a result.
- **D26 Calls.** One interface, `ask(role, prompt, schema) -> answer`, with a Codex adapter
  and a scripted adapter for tests. The Codex adapter calls the root-owned `schwarma-ask`
  wrapper through sudo as the dedicated Codex user: the role is its only argument, the
  prompt goes in on stdin and the answer comes back on stdout. The wrapper runs `codex exec`
  with the dedicated `CODEX_HOME`, `-C <empty dir> --skip-git-repo-check --ephemeral
  --output-schema <schema>` and the D23 feature flags, and maps failures to exit codes
  (0 answer, 75 usage limit, 77 broken login, 1 anything else). Drafter and planner: `gpt-6-astra` at `max`, the deepest single-model
  effort (raised from `xhigh` on 2026-10-26; `ultra` delegates to sub-agents, which D23 disables), and
  `claude-opus-5-5` at `max` on the Anthropic side. Reporters: the same flagship models at `high`
  (moved from `gpt-6.1-sol` and `claude-sonnet-5-5` on 2026-10-26, since their batch reviews feed the
  next plan). Frontier models are used even
  when their training knowledge covers part of the window's holdout (GPT-6 Astra knows up to
  2026-04-30, 7 of window 1's 12 holdout months): a model one to two years older would be the
  only clean choice in every window. Each campaign declaration records its holdout overlap
  as the window's running maximum over every model whose text reaches its prompts, since
  earlier campaigns' themes and narratives come from the other provider, and D20a must then
  hold without the holdout kill switch. A per-campaign token budget, and wait-and-retry on
  usage-limit errors. A failed call is retried in process with growing waits, and 8 failures
  in a row of one step end the campaign as a workflow failure. The operator has the $100 ChatGPT Pro plan and a
  $100 Claude Max plan. Campaigns alternate between two model providers (decided 2026-10-20):
  GPT through Codex as above, and Claude through the unmodified Claude Code CLI in print
  mode on the Max plan, authenticated by a `claude setup-token` token (Planner and drafter
  Opus 5.5 at max effort, the operator's choice of 2026-10-20; reporter Sonnet 5.5). The
  wrapper runs either CLI with equivalent isolation. Each campaign's provider and model ids are
  fixed and recorded; a provider outage or usage limit moves the next campaign to the other
  provider, never a running one. Claude's training knowledge reaches June 2026, 9 of window 1's
  12 holdout months, inside the D20a check without the kill switch. An API adapter is added
  only when needed.
- **D27 Context.** At campaign drafting the LLM builds a hypothesis bank from the date-filtered
  arXiv tool, fixed for that campaign; a draft may cite only paper versions the tool served
  in that same call. Between campaigns the drafter reads earlier
  new-protocol exploration summaries and may fetch new papers. Planner summaries show
  uncertainty ("best Sharpe 1.1 ± 0.42, indistinguishable from luck after 37 trials") with
  per-coin and per-half-year breakdowns, never raw run lists.
- **D28 Chaining.** Campaigns chain automatically until the window's 5 forward slots are
  used, its 10 campaigns are spent (counting only campaigns that declared a batch) or its
  trial cap of 2,000 trials is reached, whichever
  comes first: the scope the phase 3b simulation verified, 10 campaigns of at most 20
  batches of at most 10 variations, which batches of 5 or 9 (D15) stay within. The cap counts only trials of the window's exploration
  campaigns; legacy trials, the phase 7 dry run and maintenance re-scores (D13) count toward
  the trial count but not the cap. These limits rise only after a simulation verifies the
  D20a targets at the larger scope, never through an operator command. Two failed
  campaigns in a row (a workflow failure, or an end without a batch before the cap) pause
  the window until `/resume`, and the count then starts over, so a broken prompt or
  provider can't loop through campaigns that don't count toward the 10.
  A planner may end its campaign before the batch limit, with a stated reason (planner
  stop, decided 2026-10-27): from the third batch on, and only while no trial of the
  campaign clears the DSR threshold at the current trial count. The verdict judges G1 at
  that same count, so a stopped campaign never yields a candidate, and stopping only spares
  later trials. The campaign still counts toward the 10.
  On 2026-10-19 the 95% bound held at 6,000 trials with the kill switch but not at 4,000 or
  6,000 without it (section 4). Frontier models overlap each window's holdout (D26), so the
  cap stays at 2,000 unless the operator adopts the 99% bound for windows with holdout
  overlap, which the simulation verified at 6,000 trials.
  The drafting LLM chooses the exploration focus (hypotheses, input set, timeframes);
  protocol settings stay locked. Every campaign declaration is posted to Telegram. The
  system asks the operator when the slots are used or the cap is reached, for any capital
  step, and on failures it cannot resolve.
- **D29 Lookahead tests.** No building block can be searched until it passes two automatic
  tests: altering the last bars leaves every earlier value unchanged (ranking blocks must
  shuffle the ranking itself), and the value at day t matches between data cut at t and
  full data, for many random t. Plus tests for the as-of joins of 5-minute metrics and an
  engine test that a signal at a bar's close fills at the next bar's open. Blocks that need
  the next funding time use the interval recorded at the last settlement, never intervals
  inferred from later settlements.
- **D30 Old runs.** The 200 Codex runs are re-scored as a dry run, clipped at Oct 2025. No
  candidates can come from them.
- **D31 No LangGraph or LangChain.** The loop is plain functions: declare, record trials,
  execute, summarize, report, check stop conditions. The store is the state; resuming means
  finding the first batch without results.

## 4. Numbers behind the decisions

This public copy keeps the raw results of the final run only ([protocol-simulation-results-v8.json](protocol-simulation-results-v8.json)). The earlier runs' result files and archived simulators named below stay in the private repo, and their numbers are quoted here.

Phase 3b simulation, 2026-10-11, after the follow-up changes in section 10. Reproduce at
commit `b1e95c9`, whose sources the window definition freezes, with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.simulate_protocol \
  --window-manifest plans/protocol-simulation-window.json \
  --window-sha256 3a073463c9bf4eca388b76e00cf1864646cfef455548b1457c6905919521646c \
  --output <new report> --workers 24
```

The [model](protocol-simulation-model.json) freezes scenarios, seeds, estimators and
tolerances; the synthetic [window definition](protocol-simulation-window.json) freezes the
protocol settings and runtime code hashes. The recorded results (`protocol-simulation-results-v3.json`)
include both hashes, producer hashes, every simulated window and every forward record's
loss. Each scenario ran 1,024 calibration, 1,024 validation and 64 discovery windows of ten
campaigns and three forward years, plus 8,192 forward-only null records per phase. Losses
are in units of each candidate's annual raw search-period volatility, frozen before holdout.
The live sleeve is a separate execution-test budget and is excluded. The first recorded run
of 2026-10-09 accepted no bound; it stays as history in
`protocol-simulation-results.json`. Both runs replay from
their archived producers.

**The 95% sizing bound is accepted.** It is the first bound in the 95%, 97.5%, 99% and
99.5% grid, and every grid bound passed calibration in all three scenarios. Calibration
upper estimates at 95%:

| Scenario | Any null reaches full size | Mean null loss | 1-in-20 window loss |
|---|---:|---:|---:|
| Reference: t(3), GARCH | 0.39% | 0.0006 | 0 |
| Persistent: AR(0.8), t(3), GARCH | 0.88% | 0.0041 | 0 |
| Heavier tails: t(2.5), GARCH | 0.39% | 0.0005 | 0 |

Validation at 95% on fresh seeds, observed values with upper estimates in brackets:

| Scenario | Any null reaches full size | Nulls admitted per window | Loss per admitted null | Mean null loss | Direct mean loss | 1-in-20 window loss |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 0 of 1,024 (0.39%) | 0.0010 (0.0214) | 0.0182 (0.0199) | 0.00002 (0.0004) | 0 | 0 (0) |
| Persistent | 6 of 1,024 (1.29%) | 0.0146 (0.0438) | 0.0770 (0.0838) | 0.0011 (0.0037) | 0.0028 ± 0.0018 | 0 (0) |
| Heavier tails | 0 of 1,024 (0.39%) | 0.0010 (0.0214) | 0.0209 (0.0229) | 0.00002 (0.0005) | 0 | 0 (0) |

Targets are 5%, 0.05 and 0.25; upper estimates use two standard errors. Nulls admitted per
window are bounded by five slots times the Wilson upper of the admitted share of slots, the
loss per admitted null comes from the forward-only records, and the mean-loss bound is the
product of both uppers. The Wilson upper for any null being admitted was at most 2.43% in
validation and 3.14% in calibration, below 5%, so the 1-in-20 window loss is 0. The split
check passed in every scenario and bound. In persistent validation the 15 admitted nulls
lost 0.19 each on average against 0.077 in the forward records, a direct excess of one
standard error; the direct estimate's own upper, 0.0064, is also far below 0.05. Nulls are
now admitted rarely, so the check has little power. Prewhitening cut persistent null
selections from 98 in 128 calibration windows to 76 in 1,024.

Planted-edge discovery, 64 windows per scenario, true annual alpha Sharpe 2.5 and no decay,
at 95%:

| Scenario | Planted rule selected | Planted rule reaches full size |
|---|---:|---:|
| Reference | 95.31% | 79.69% |
| Persistent | 9.38% | 4.69% |
| Heavier tails | 96.88% | 87.50% |

These are outcomes of the synthetic daily-return model within its finite scope. They do not
establish the power or profitability of a real strategy, do not cover unlimited campaign
chaining and do not guarantee real-market losses.

**Revalidation after G3 moved to full half-years.** G3 now counts only full calendar
half-years inside the span, so the 95% bound was run again alone with the current producer
on fresh seeds, disjoint from both earlier runs. The
[model](protocol-simulation-model-v4.json) differs from the follow-up model only in its seeds
and in running the 95% bound alone, the
[window definition](protocol-simulation-window-v4.json) freezes the sources of commit
`3d26f5c` and the results (`protocol-simulation-results-v4.json`) record both hashes.
Reproduce at that commit with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.simulate_protocol \
  --manifest plans/protocol-simulation-model-v4.json \
  --window-manifest plans/protocol-simulation-window-v4.json \
  --window-sha256 805783fc0b755c57180d9552e010db5aacc4b1266f8465b81514c130d8edda0b \
  --output <new report> --workers 24
```

Every D20a target held again, so the 95% bound stays accepted. Calibration upper estimates
at 95%:

| Scenario | Any null reaches full size | Mean null loss | 1-in-20 window loss |
|---|---:|---:|---:|
| Reference | 0.57% | 0.0006 | 0 |
| Persistent | 1.42% | 0.0048 | 0 |
| Heavier tails | 0.39% | 0.0005 | 0 |

Validation at 95%, observed values with upper estimates in brackets:

| Scenario | Any null reaches full size | Nulls admitted per window | Loss per admitted null | Mean null loss | Direct mean loss | 1-in-20 window loss |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 0 of 1,024 (0.39%) | 0.0039 (0.0267) | 0.0200 (0.0219) | 0.00008 (0.0006) | 0.0001 ± 0.0001 | 0 (0) |
| Persistent | 5 of 1,024 (1.16%) | 0.0166 (0.0466) | 0.0743 (0.0807) | 0.0012 (0.0038) | 0.0055 ± 0.0031 | 0 (0) |
| Heavier tails | 0 of 1,024 (0.39%) | 0 (0.0195) | 0.0221 (0.0241) | 0 (0.0005) | 0 | 0 (0) |

The Wilson upper for any null being admitted was at most 2.18% in validation and 3.84% in
calibration, so the 1-in-20 window loss is 0. The split check passed in every scenario. In
persistent validation the 17 admitted nulls lost 0.33 each on average against 0.074 in the
forward records, a direct excess of 1.5 standard errors; the direct estimate's own upper,
0.0117, is far below 0.05. The planted rule was selected in 95.31%, 6.25% and 95.31% of
discovery windows (reference, persistent, heavier tails) and reached full size in 76.56%,
3.12% and 85.94%.

**Trial cap and holdout overlap (2026-10-19).** The operator capped a window's campaigns at
the 2,000 trials verified above, and research uses frontier models that know part of each
window's holdout (D26, D28). So the 95% bound was checked at 20 and 30 campaigns per window,
4,000 and 6,000 trials, with the kill switch, and at 10, 20 and 30 campaigns with the kill
switch disabled. That is the worst case of a model that remembers the holdout: every
candidate read on the holdout passes it, its holdout checks are still recorded, and forward
slots and sizing are unchanged. Each model differs from the revalidation model only in its
seeds, its campaign count and, without the kill switch, `holdout_kill_switch: false`; window
counts, forward records, estimators and tolerances are unchanged. The seeds are disjoint from
those of every earlier run and of each other. The
[window definition](protocol-simulation-window-v5.json) differs from the revalidation's only
in its source hashes, those of the commit that adds these results. Reproduce at that commit
with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m scripts.simulate_protocol \
  --manifest plans/protocol-simulation-model-v5-<run>.json \
  --window-manifest plans/protocol-simulation-window-v5.json \
  --window-sha256 f362e173fe268b5f4081f2b0a4da36351a923d2a1639ce974f9af015e21b8293 \
  --output <new report> --workers 14
```

where `<run>` is one of `campaigns-20`, `campaigns-30`, `no-kill-switch-campaigns-10`,
`no-kill-switch-campaigns-20`, `no-kill-switch-campaigns-30` and
`no-kill-switch-campaigns-30-stricter-bounds`, recorded as
`protocol-simulation-results-v5-<run>.json`. With 14 workers at nice 10 on the operator's
workstation a run took 28 minutes at 10 campaigns, 39 to 40 at 20 and 52 to 53 at 30, 4.4
hours for all six, in at most 3.2 GB.

Calibration upper estimates at 95%:

| Check | Scenario | Any null reaches full size | Mean null loss | 1-in-20 window loss | Targets |
|---|---|---:|---:|---:|---|
| 20 campaigns, kill switch | Reference | 0.39% | 0.0006 | 0 | pass |
| 20 campaigns, kill switch | Persistent | 1.68% | 0.0072 | 0 | pass |
| 20 campaigns, kill switch | Heavier tails | 0.39% | 0.0005 | 0 | pass |
| 30 campaigns, kill switch | Reference | 0.39% | 0.0005 | 0 | pass |
| 30 campaigns, kill switch | Persistent | 1.94% | 0.0075 | 0 | pass |
| 30 campaigns, kill switch | Heavier tails | 0.39% | 0.0006 | 0 | pass |
| 10 campaigns, no kill switch | Reference | 0.57% | 0.0006 | 0 | pass |
| 10 campaigns, no kill switch | Persistent | 1.55% | 0.0114 | 0 | pass |
| 10 campaigns, no kill switch | Heavier tails | 0.57% | 0.0009 | 0 | pass |
| 20 campaigns, no kill switch | Reference | 0.73% | 0.0009 | 0 | pass |
| 20 campaigns, no kill switch | Persistent | 4.29% | 0.0144 | 0 | pass |
| 20 campaigns, no kill switch | Heavier tails | 0.39% | 0.0010 | 0 | pass |
| 30 campaigns, no kill switch | Reference | 0.39% | 0.0011 | 0 | pass |
| 30 campaigns, no kill switch | Persistent | 3.95% | 0.0195 | 0 | fail (split check) |
| 30 campaigns, no kill switch | Heavier tails | 0.73% | 0.0013 | 0 | pass |

Validation at 95%, observed values with upper estimates in brackets:

| Check | Scenario | Any null reaches full size | Nulls admitted per window | Loss per admitted null | Mean null loss | Direct mean loss | 1-in-20 window loss | Targets |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 20 campaigns, kill switch | Reference | 0 of 1,024 (0.39%) | 0.0059 (0.0300) | 0.0186 (0.0206) | 0.0001 (0.0006) | 0 | 0 (0) | pass |
| 20 campaigns, kill switch | Persistent | 6 of 1,024 (1.29%) | 0.0303 (0.0659) | 0.0687 (0.0745) | 0.0021 (0.0049) | 0.0046 ± 0.0025 | 0 (0) | pass |
| 20 campaigns, kill switch | Heavier tails | 0 of 1,024 (0.39%) | 0.0020 (0.0232) | 0.0188 (0.0207) | 0.00004 (0.0005) | 0 | 0 (0) | pass |
| 30 campaigns, kill switch | Reference | 1 of 1,024 (0.57%) | 0.0029 (0.0249) | 0.0184 (0.0202) | 0.00005 (0.0005) | 0 | 0 (0) | pass |
| 30 campaigns, kill switch | Persistent | 8 of 1,024 (1.55%) | 0.0498 (0.0917) | 0.0739 (0.0802) | 0.0037 (0.0074) | 0.0049 ± 0.0020 | 0 (0) | pass |
| 30 campaigns, kill switch | Heavier tails | 0 of 1,024 (0.39%) | 0.0020 (0.0232) | 0.0194 (0.0213) | 0.00004 (0.0005) | 0 | 0 (0) | pass |
| 10 campaigns, no kill switch | Reference | 1 of 1,024 (0.57%) | 0.0117 (0.0393) | 0.0186 (0.0205) | 0.0002 (0.0008) | 0.00002 ± 0.00002 | 0 (0) | pass |
| 10 campaigns, no kill switch | Persistent | 8 of 1,024 (1.55%) | 0.0664 (0.1128) | 0.0722 (0.0783) | 0.0048 (0.0088) | 0.0067 ± 0.0034 | 0 (0) | pass |
| 10 campaigns, no kill switch | Heavier tails | 1 of 1,024 (0.57%) | 0.0078 (0.0332) | 0.0210 (0.0230) | 0.0002 (0.0008) | 0.0003 ± 0.0003 | 0 (0) | pass |
| 20 campaigns, no kill switch | Reference | 1 of 1,024 (0.57%) | 0.0146 (0.0438) | 0.0188 (0.0203) | 0.0003 (0.0009) | 0.00006 ± 0.00006 | 0 (0) | pass |
| 20 campaigns, no kill switch | Persistent | 27 of 1,024 (3.84%) | 0.1143 (0.1711) | 0.0737 (0.0801) | 0.0084 (0.0137) | 0.0204 ± 0.0058 | 0 (0) | fail (split check) |
| 20 campaigns, no kill switch | Heavier tails | 1 of 1,024 (0.57%) | 0.0107 (0.0378) | 0.0227 (0.0263) | 0.0002 (0.0010) | 0.0001 ± 0.0001 | 0 (0) | pass |
| 30 campaigns, no kill switch | Reference | 2 of 1,024 (0.73%) | 0.0186 (0.0495) | 0.0181 (0.0202) | 0.0003 (0.0010) | 0.0004 ± 0.0004 | 0 (0) | pass |
| 30 campaigns, no kill switch | Persistent | 26 of 1,024 (3.72%) | 0.1436 (0.2056) | 0.0695 (0.0754) | 0.0100 (0.0155) | 0.0137 ± 0.0047 | 0 (0) | pass |
| 30 campaigns, no kill switch | Heavier tails | 2 of 1,024 (0.73%) | 0.0176 (0.0481) | 0.0210 (0.0229) | 0.0004 (0.0011) | 0.0002 ± 0.0001 | 0 (0) | pass |

**With the kill switch the 95% bound held at 4,000 and 6,000 trials.** The persistent
scenario stayed the only one near a limit: at 30 campaigns a null reached full size in 1.07%
of calibration windows (upper 1.94%), and every mean null loss upper stayed below 0.0075.

**Without the kill switch it held at the 2,000-trial cap and failed at 4,000 and 6,000.** So
windows with holdout overlap need no stricter forward rule within the current cap. Both
failures are the persistent scenario's split check, each in one phase: in 20-campaign
validation the direct mean loss, 0.0204 ± 0.0058, exceeded the split estimate, 0.0084, by
2.16 standard errors, and in 30-campaign calibration 0.0221 ± 0.0047 exceeded 0.0130 by 2.11,
where 2 are allowed. The other phase passed both times. Every target value stayed inside its
tolerance: a null reached full size in at most 3.03% of windows (upper 4.29%), the direct
mean loss stayed below 0.032 with two standard errors, and the 1-in-20 window loss was 0.
The split estimate understates the loss once many nulls are admitted: an admitted null lost
0.13 and 0.18 in those two phases, an unselected null of the forward records 0.074 to 0.075.
The revalidation showed the same direction with fewer admissions. The kill switch is what keeps
admissions down. It dropped 67% to 74% of the persistent null candidates in every check that
kept it, and at 30 campaigns 0.050 to 0.054 nulls were admitted per window with it against
0.14 to 0.17 without it.

**Proposed, not adopted: windows with holdout overlap size at the 99% bound once the cap
exceeds 2,000 trials.** The
[tightening model](protocol-simulation-model-v5-no-kill-switch-campaigns-30-stricter-bounds.json)
repeats the 30-campaign check without the kill switch on fresh seeds with a grid of 97.5%,
99% and 99.5%; calibration takes the first bound that passes every scenario and validation
checks it. 97.5% failed the split check again, at 2.73 standard errors, and 99% passed
calibration and validation in every scenario. A window's first campaigns are the same at
any campaign count, so its full-size flag and loss only grow with campaigns, and the
30-campaign result covers every cap up to 6,000 trials. The split check passed narrowly, at
1.65 and 1.89 standard errors in persistent calibration and validation: the direct mean
loss, 0.0080 ± 0.0027 and 0.0113 ± 0.0038, still ran two to three times the split estimate:
the stricter bound passes by shrinking the losses, and the split estimate still understates
them. It costs discovery: the
planted rule reached full size in 67% of reference and 80% of heavier-tail discovery windows
at 99%, against 86% and 91% at 95% on other seeds, 64 windows each.

Calibration upper estimates per bound, 30 campaigns without the kill switch, with the split
check's excess in standard errors:

| Bound | Scenario | Any null reaches full size | Mean null loss | 1-in-20 window loss | Split check excess | Targets |
|---|---|---:|---:|---:|---:|---|
| 97.5% | Reference | 0.39% | 0.0004 | 0 | -3.40 SE | pass |
| 97.5% | Persistent | 3.95% | 0.0107 | 0 | 2.73 SE | fail (split check) |
| 97.5% | Heavier tails | 0.57% | 0.0006 | 0 | 1.08 SE | pass |
| 99% | Reference | 0.39% | 0.0002 | 0 | -3.33 SE | pass |
| 99% | Persistent | 2.43% | 0.0059 | 0 | 1.65 SE | pass |
| 99% | Heavier tails | 0.39% | 0.0003 | 0 | 0.51 SE | pass |
| 99.5% | Reference | 0.39% | 0.0001 | 0 | -3.25 SE | pass |
| 99.5% | Persistent | 2.31% | 0.0038 | 0 | 1.14 SE | pass |
| 99.5% | Heavier tails | 0.39% | 0.0002 | 0 | -0.54 SE | pass |

Validation at 99%, observed values with upper estimates in brackets:

| Check | Scenario | Any null reaches full size | Nulls admitted per window | Loss per admitted null | Mean null loss | Direct mean loss | 1-in-20 window loss | Targets |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 30 campaigns, no kill switch, 99% | Reference | 0 of 1,024 (0.39%) | 0.0137 (0.0423) | 0.0042 (0.0049) | 0.00006 (0.0002) | 0 | 0 (0) | pass |
| 30 campaigns, no kill switch, 99% | Persistent | 12 of 1,024 (2.06%) | 0.1729 (0.2396) | 0.0251 (0.0287) | 0.0043 (0.0069) | 0.0113 ± 0.0038 | 0 (0) | pass |
| 30 campaigns, no kill switch, 99% | Heavier tails | 0 of 1,024 (0.39%) | 0.0195 (0.0509) | 0.0054 (0.0062) | 0.0001 (0.0003) | 0.00006 ± 0.00006 | 0 (0) | pass |

An unrecorded pilot on separate seeds, from 9,000,000, with 512 windows per scenario,
measured the runtime and compared two kinds of tightening without the kill switch at 10, 20
and 30 campaigns: stricter bounds and a later first sizing review, at day 180, 270 or 360.
Both shrank the split check's excess, but at 30 campaigns 15 of 512 persistent windows put a
null at full size at 95%, 13 at 97.5%, 6 at 99% and 3 at 99.5%, while the later reviews left
15, 14 and 12. So the recorded tightening run calibrated stricter bounds, the protocol number
D20 already calibrates.

Planted-edge discovery, 64 windows per scenario, true annual alpha Sharpe 2.5 and no decay,
at each run's bound:

| Check | Scenario | Planted rule selected | Planted rule reaches full size |
|---|---|---:|---:|
| 20 campaigns, kill switch | Reference | 100.00% | 73.44% |
| 20 campaigns, kill switch | Persistent | 12.50% | 1.56% |
| 20 campaigns, kill switch | Heavier tails | 100.00% | 89.06% |
| 30 campaigns, kill switch | Reference | 93.75% | 71.88% |
| 30 campaigns, kill switch | Persistent | 1.56% | 0.00% |
| 30 campaigns, kill switch | Heavier tails | 90.62% | 76.56% |
| 10 campaigns, no kill switch | Reference | 90.62% | 81.25% |
| 10 campaigns, no kill switch | Persistent | 0.00% | 0.00% |
| 10 campaigns, no kill switch | Heavier tails | 100.00% | 95.31% |
| 20 campaigns, no kill switch | Reference | 93.75% | 81.25% |
| 20 campaigns, no kill switch | Persistent | 6.25% | 4.69% |
| 20 campaigns, no kill switch | Heavier tails | 95.31% | 84.38% |
| 30 campaigns, no kill switch | Reference | 95.31% | 85.94% |
| 30 campaigns, no kill switch | Persistent | 10.94% | 0.00% |
| 30 campaigns, no kill switch | Heavier tails | 98.44% | 90.62% |
| 30 campaigns, no kill switch, 99% | Reference | 100.00% | 67.19% |
| 30 campaigns, no kill switch, 99% | Persistent | 3.12% | 1.56% |
| 30 campaigns, no kill switch, 99% | Heavier tails | 93.75% | 79.69% |

These are outcomes of the synthetic model within its finite scope, like the runs above.

**Early-ending and mixed campaign shapes (2026-10-21).** Every run above simulated campaigns
of 20 batches of 10 variations, but the loop ends a campaign early at its budget, the cap or a
workflow failure, and campaigns differ in size. Three models checked the 95% bound without
the kill switch at 10 campaigns per window: 1 batch of 5 variations per campaign (50 window
trials), 5 batches of 5 (250), and batch and variation counts drawn per campaign from 1-20
and 5-10 (271 to 1,376 window trials). Each differs from v5's 10-campaign model without the
kill switch only in its shape and its seeds, which start at 2,400,000 and are disjoint from
every earlier run's and from each other's. A shape fixes each campaign's batch and variation
counts or draws them from the window's own seed, apart from its market and strategy shocks;
the full shape reproduces recorded v5 windows with the v6 simulator. The
[window definition](protocol-simulation-window-v6.json) keeps v5's settings in the current
format, with the data-code hashes and code version of the commit that adds these results,
and `tests/fixtures/protocol_simulation_producer_v6.zip` archives the simulator that ran
them. Reproduce at that commit with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m scripts.simulate_protocol \
  --manifest plans/protocol-simulation-model-v6-<run>.json \
  --window-manifest plans/protocol-simulation-window-v6.json \
  --window-sha256 b9e183d829fee8a28c81f2161ec8b844eea39ba167a471f187ab92fbfb770474 \
  --output <new report> --workers 20
```

where `<run>` is one of `no-kill-switch-batches-1-variations-5`,
`no-kill-switch-batches-5-variations-5` and `no-kill-switch-batches-1-20-variations-5-10`,
recorded as `protocol-simulation-results-v6-<run>.json`. With 20 workers at nice 10 on the
operator's workstation the runs took about 18, 23 and 21 minutes.

**Every shape passed in every scenario, so the loop forbids none.** Fewer trials admit fewer
nulls; the drawn shapes come closest to the full shape, with persistent validation putting a
null at full size in 12 of 1,024 windows (upper 2.06%) against 8 (1.55%) at the full shape.

Calibration upper estimates at 95%, 10 campaigns without the kill switch:

| Shape | Scenario | Any null reaches full size | Mean null loss | 1-in-20 window loss | Targets |
|---|---|---:|---:|---:|---|
| 1 batch of 5 | Reference | 0.39% | 0.0005 | 0 | pass |
| 1 batch of 5 | Persistent | 0.39% | 0.0017 | 0 | pass |
| 1 batch of 5 | Heavier tails | 0.39% | 0.0006 | 0 | pass |
| 5 batches of 5 | Reference | 0.39% | 0.0004 | 0 | pass |
| 5 batches of 5 | Persistent | 1.02% | 0.0032 | 0 | pass |
| 5 batches of 5 | Heavier tails | 0.39% | 0.0005 | 0 | pass |
| 1-20 batches of 5-10 | Reference | 0.39% | 0.0006 | 0 | pass |
| 1-20 batches of 5-10 | Persistent | 1.42% | 0.0059 | 0 | pass |
| 1-20 batches of 5-10 | Heavier tails | 0.57% | 0.0007 | 0 | pass |

Validation at 95%, observed values with upper estimates in brackets:

| Shape | Scenario | Any null reaches full size | Nulls admitted per window | Loss per admitted null | Mean null loss | Direct mean loss | 1-in-20 window loss | Targets |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 batch of 5 | Reference | 0 of 1,024 (0.39%) | 0.0000 (0.0195) | 0.0176 (0.0192) | 0.0000 (0.0004) | 0 | 0 (0) | pass |
| 1 batch of 5 | Persistent | 0 of 1,024 (0.39%) | 0.0020 (0.0232) | 0.0701 (0.0761) | 0.0001 (0.0018) | 0 | 0 (0) | pass |
| 1 batch of 5 | Heavier tails | 0 of 1,024 (0.39%) | 0.0010 (0.0214) | 0.0201 (0.0220) | 0.0000 (0.0005) | 0 | 0 (0) | pass |
| 5 batches of 5 | Reference | 0 of 1,024 (0.39%) | 0.0020 (0.0232) | 0.0180 (0.0196) | 0.0000 (0.0005) | 0 | 0 (0) | pass |
| 5 batches of 5 | Persistent | 3 of 1,024 (0.88%) | 0.0166 (0.0466) | 0.0715 (0.0776) | 0.0012 (0.0036) | 0.0020 ± 0.0013 | 0 (0) | pass |
| 5 batches of 5 | Heavier tails | 0 of 1,024 (0.39%) | 0.0029 (0.0249) | 0.0206 (0.0225) | 0.0001 (0.0006) | 0.0000 ± 0.0000 | 0 (0) | pass |
| 1-20 batches of 5-10 | Reference | 1 of 1,024 (0.57%) | 0.0098 (0.0363) | 0.0193 (0.0210) | 0.0002 (0.0008) | 0 | 0 (0) | pass |
| 1-20 batches of 5-10 | Persistent | 12 of 1,024 (2.06%) | 0.0576 (0.1017) | 0.0727 (0.0792) | 0.0042 (0.0081) | 0.0026 ± 0.0012 | 0 (0) | pass |
| 1-20 batches of 5-10 | Heavier tails | 0 of 1,024 (0.39%) | 0.0039 (0.0267) | 0.0194 (0.0213) | 0.0001 (0.0006) | 0.0002 ± 0.0002 | 0 (0) | pass |

**Short campaigns are safe but nearly blind.** With one batch per campaign the planted rule
was selected in 25% of reference discovery windows against 91% at the full shape: in 48 of
the 64 its campaign had runs past the risk gates but no candidate, because the campaign PBO
then ranks only one batch's 5 near-identical variations. Replaying the first 8 of those
windows gave a PBO of 0.575 to 0.845, or none computable. From 5 batches on, discovery
matches the full shape.

Planted-edge discovery, 64 windows per scenario, true annual alpha Sharpe 2.5 and no decay,
at 95%:

| Shape | Scenario | Planted rule selected | Planted rule reaches full size |
|---|---|---:|---:|
| 1 batch of 5 | Reference | 25.00% | 20.31% |
| 1 batch of 5 | Persistent | 1.56% | 0.00% |
| 1 batch of 5 | Heavier tails | 35.94% | 34.38% |
| 5 batches of 5 | Reference | 96.88% | 79.69% |
| 5 batches of 5 | Persistent | 7.81% | 1.56% |
| 5 batches of 5 | Heavier tails | 98.44% | 96.88% |
| 1-20 batches of 5-10 | Reference | 95.31% | 76.56% |
| 1-20 batches of 5-10 | Persistent | 0.00% | 0.00% |
| 1-20 batches of 5-10 | Heavier tails | 95.31% | 85.94% |

**The final simulation's v7 run failed validation on the split check alone (2026-10-26).**
[The v7 model](protocol-simulation-model-v7.json) ran window 1's final settings over a 6-year
forward horizon: 10 campaigns without the kill switch, four shapes (20 batches of 9, 1 batch
of 5, 5 batches of 5, and 1-20 batches of 5 or 9 drawn per campaign), the three scenarios,
the 730- and 365-day trailing records and retirement at 3 years, on fresh seeds, in about 45
minutes with 20 workers. Calibration passed all 24 cells, so it selected the 730-day record.
Validation of that record on untouched seeds passed 11 of 12 cells. The full shape's
persistent scenario failed the split check alone: the direct mean loss, 0.0130 ± 0.0036,
exceeded the split estimate by 2.18 standard errors, where 2 are allowed, while every target
value held with room to spare (any null at full size: upper 2.79% against 5%; mean null loss:
split upper 0.0105 and direct upper 0.0203 against 0.05; 1-in-20 loss 0). It is the pattern
of the v5 checks: in the persistent scenario an admitted null loses more than a typical null
of the forward records, so the split estimate understates the loss, and the direct estimate
still sits far below the target. `policy_accepted` came out false and the freeze refuses the
report. The report and its [window](protocol-simulation-window-v7.json) are kept as evidence,
and `tests/fixtures/protocol_simulation_producer_v7.zip` archives the simulator that ran it.
D20a now judges the mean null loss by the larger of the two upper bounds (decided
2026-10-26), and v8 reruns calibration and validation on fresh seeds under that rule.

**The direct bound takes 2.5 standard errors (decided 2026-10-26, before v8 ran).** A review
of the new rule found the direct bound, the mean of 1,024 window losses plus 2 standard
errors, too optimistic for losses this lumpy: most windows lose nothing and a few lose about
0.7 of a year's full-size volatility. A coverage check on v7's persistent validation records
measured how often the bound falls below the true mean when windows are redrawn, 20,000
times each. At the observed shapes, where it can't change a verdict, it missed 6.3% of the
time in the full shape (18 windows with a loss) and 11.1% in the drawn shape (7). At the
boundary that matters, losses in 7.2% of windows drawn from the 47 observed losses so the
true mean is exactly 0.05, it passed wrongly 4.1% of the time at 2 standard errors, 1.9% at
2.5 and 0.9% at 3, against the 2.3% that 2 standard errors promise for a bell-shaped
average. The direct bound takes the smallest of these that keeps the promise. A report with
a missing, non-finite or negative loss is refused rather than judged.

Validation at 95% on the 730-day record, v7, with Wilson or z-standard-error upper estimates
in brackets:

| Shape | Scenario | Any null reaches full size | Mean null loss, split upper | Direct mean loss | Split check excess | Targets (v7 rule) |
|---|---|---:|---:|---:|---:|---|
| 20 batches of 9 | Reference | 1 of 1,024 (0.57%) | 0.0007 | 0.0002 ± 0.0002 | 0.18 SE | pass |
| 20 batches of 9 | Persistent | 18 of 1,024 (2.79%) | 0.0105 | 0.0130 ± 0.0036 | 2.18 SE | fail (split check) |
| 20 batches of 9 | Heavier tails | 0 of 1,024 (0.39%) | 0.0010 | 0.0002 ± 0.0002 | -0.14 SE | pass |
| 1 batch of 5 | Reference | 0 of 1,024 (0.39%) | 0.0004 | 0 | - | pass |
| 1 batch of 5 | Persistent | 2 of 1,024 (0.73%) | 0.0022 | 0.0005 ± 0.0005 | 0.48 SE | pass |
| 1 batch of 5 | Heavier tails | 0 of 1,024 (0.39%) | 0.0005 | 0 | - | pass |
| 5 batches of 5 | Reference | 1 of 1,024 (0.57%) | 0.0007 | 0.0003 ± 0.0003 | 0.62 SE | pass |
| 5 batches of 5 | Persistent | 6 of 1,024 (1.29%) | 0.0044 | 0.0004 ± 0.0004 | -2.16 SE | pass |
| 5 batches of 5 | Heavier tails | 0 of 1,024 (0.39%) | 0.0005 | 0 | - | pass |
| 1-20 batches of 5 or 9 | Reference | 0 of 1,024 (0.39%) | 0.0006 | 0.0001 ± 0.0001 | -0.89 SE | pass |
| 1-20 batches of 5 or 9 | Persistent | 11 of 1,024 (1.94%) | 0.0068 | 0.0066 ± 0.0031 | 1.14 SE | pass |
| 1-20 batches of 5 or 9 | Heavier tails | 0 of 1,024 (0.39%) | 0.0006 | 0 | - | pass |

The 1-in-20 window loss was 0 in every cell of both phases.

**The final simulation's v8 run passed, and window 1's freeze admits it (2026-10-26).**
[The v8 model](protocol-simulation-model-v8.json) is v7 on fresh seeds, with D20a's new rule:
the mean null loss judged by the larger of the split upper and the direct upper at 2.5
standard errors. It ran from commit c01eec0 on [its window](protocol-simulation-window-v8.json)
in about 40 minutes with 20 workers. Calibration passed all 24 cells and selected the 730-day
trailing record; validation of that record on untouched seeds passed all 12, and
`policy_accepted` is true. No cell reached the old split check's limit either: the largest
excess was 1.90 standard errors, so the old rule would have passed these seeds too. The
freeze's admission check accepts [the report](protocol-simulation-results-v8.json), SHA-256
b4be8fc18ad268defa5237c7a0eebac0e67aeff25e3db346fcfe7385f6eb2c22, against window 1's settings
(allocation at the 95% bound, the 730-day record), and window 1's definition records that hash.
The persistent full shape stays the scenario nearest a limit, and the direct upper binds there.

Reproduce at commit c01eec0 with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m scripts.simulate_protocol \
  --manifest plans/protocol-simulation-model-v8.json \
  --window-manifest plans/protocol-simulation-window-v8.json \
  --window-sha256 04f2f7e79b3dc3418833a867ac548427b94f0da140524b0e8262613f4451531c \
  --output <new report> --workers 20
```

Validation at 95% on the 730-day record, v8, with Wilson or standard-error upper estimates in
brackets:

| Shape | Scenario | Any null reaches full size | Split upper | Direct mean loss (upper at 2.5 SE) | Mean null loss upper | Split check excess | Targets |
|---|---|---:|---:|---:|---:|---:|---|
| 20 batches of 9 | Reference | 1 of 1,024 (0.57%) | 0.0008 | 0.0001 (0.0003) | 0.0008 | -1.04 SE | pass |
| 20 batches of 9 | Persistent | 20 of 1,024 (3.02%) | 0.0117 | 0.0120 (0.0201) | 0.0201 | 1.80 SE | pass |
| 20 batches of 9 | Heavier tails | 1 of 1,024 (0.57%) | 0.0009 | 0.0002 (0.0005) | 0.0009 | -0.49 SE | pass |
| 1 batch of 5 | Reference | 0 of 1,024 (0.39%) | 0.0004 | 0 (0) | 0.0004 | - | pass |
| 1 batch of 5 | Persistent | 0 of 1,024 (0.39%) | 0.0024 | 0.0003 (0.0010) | 0.0024 | -0.42 SE | pass |
| 1 batch of 5 | Heavier tails | 0 of 1,024 (0.39%) | 0.0005 | 0 (0) | 0.0005 | -1.00 SE | pass |
| 5 batches of 5 | Reference | 1 of 1,024 (0.57%) | 0.0006 | 0.0005 (0.0017) | 0.0017 | 0.87 SE | pass |
| 5 batches of 5 | Persistent | 5 of 1,024 (1.16%) | 0.0050 | 0.0072 (0.0154) | 0.0154 | 1.66 SE | pass |
| 5 batches of 5 | Heavier tails | 0 of 1,024 (0.39%) | 0.0005 | 0 (0) | 0.0005 | -1.41 SE | pass |
| 1-20 batches of 5 or 9 | Reference | 1 of 1,024 (0.57%) | 0.0008 | 0.0002 (0.0006) | 0.0008 | -0.14 SE | pass |
| 1-20 batches of 5 or 9 | Persistent | 5 of 1,024 (1.16%) | 0.0068 | 0.0035 (0.0084) | 0.0084 | 0.17 SE | pass |
| 1-20 batches of 5 or 9 | Heavier tails | 0 of 1,024 (0.39%) | 0.0006 | 0 (0) | 0.0006 | -1.73 SE | pass |

The 1-in-20 window loss was 0 in every cell of both phases. Calibration's worst cell, the
persistent full shape, read 19 of 1,024 nulls at full size (upper 2.91%) and a mean null loss
upper of 0.0180 on the 730-day record, 0.0185 on the 365-day record.

Planted-edge discovery on the 730-day record, 64 windows per scenario, true annual alpha
Sharpe 2.5 and no decay, with the planted candidates' forward drops:

| Shape | Scenario | Planted rule selected | Reaches full size | Without retirement | Dropped at day 90 on raw loss | Dropped on drawdown |
|---|---|---:|---:|---:|---:|---:|
| 20 batches of 9 | Reference | 100.00% | 87.50% | 87.50% | 8 of 64 | 0 |
| 20 batches of 9 | Persistent | 7.81% | 1.56% | 1.56% | 2 of 5 | 3 |
| 20 batches of 9 | Heavier tails | 95.31% | 90.62% | 90.62% | 3 of 61 | 0 |
| 1 batch of 5 | Reference | 29.69% | 25.00% | 25.00% | 3 of 19 | 0 |
| 1 batch of 5 | Persistent | 6.25% | 3.12% | 3.12% | 2 of 4 | 1 |
| 1 batch of 5 | Heavier tails | 29.69% | 29.69% | 29.69% | 0 of 19 | 0 |
| 5 batches of 5 | Reference | 100.00% | 87.50% | 87.50% | 7 of 64 | 1 |
| 5 batches of 5 | Persistent | 10.94% | 6.25% | 6.25% | 1 of 7 | 6 |
| 5 batches of 5 | Heavier tails | 96.88% | 93.75% | 93.75% | 2 of 62 | 1 |
| 1-20 batches of 5 or 9 | Reference | 96.88% | 89.06% | 89.06% | 4 of 62 | 1 |
| 1-20 batches of 5 or 9 | Persistent | 6.25% | 4.69% | 4.69% | 0 of 4 | 4 |
| 1-20 batches of 5 or 9 | Heavier tails | 90.62% | 90.62% | 90.62% | 0 of 58 | 0 |

**Retirement cost no discovery, and the raw rules drop about one real edge in ten.** A
planted edge reached full size as often with the 3-year retirement as without it in every
cell. Window 1 trades candidates raw (D19), with the reference exposure 0.5 to B, 0.2 to M_LS
and 0.1 to M_LO, and D19's day-90 rule dropped 22 of 209 planted candidates in the reference
scenario (10.5%), 5 of 200 with heavier tails (2.5%) and 5 of 20 in the persistent scenario.
Most of it is the edge's own noise: an alpha Sharpe of 2.5 is below zero after 90 days about
11% of the time with no beta at all. That rate is no reason to change a rule within window 1;
hedged versions of the raw rules stay on the list before window 2 (section 7).

Data availability (Binance archives, checked 2026-10-09):

| Data | Starts |
|---|---|
| 1h klines (all columns), funding, premium index | Each coin's listing, Jan 2020 for the oldest |
| Positioning metrics | Dec 2021 for most coins, Sep 2020 for BTC, or listing if later |
| Order-book depth (excluded) | 2023 at the earliest, missing for coins delisted before |

Market facts: 376 of 900 archived USDT symbols no longer trade (FTT and LUNA history
present); 173 of Hyperliquid's 178 live perps also trade on Binance; Hyperliquid candles
stop at 5000 bars (1h about 7 months); Hyperliquid funding is hourly; default funding
0.01% per 8 hours is about 11% a year for an always-open long.

## 5. Accepted tradeoffs and known limits

- Broad exploration surfaces only strong edges (true alpha Sharpe around 2 and up over
  5.75 years); modest edges need few declared hypotheses and a long forward period.
- The literature review found no building block with strong, independent, cost-aware
  evidence on liquid perpetuals at 1h-1d over 2020-2025. Clean NO-GOs are the likely
  outcome of early campaigns, and they are complete results.
- A colleague's findings and pre-registered study cover data into window 1's holdout, so using their
  "spent" marks moves holdout-period information into exploration. Under D17 this only
  weakens a kill switch that is already contaminated.
- Capital evidence is forward-only: about a year slower than counting the holdout.
- Progressive sizing can let a zero-edge candidate touch full size. The phase 3b
  simulation accepted the 95% bound against D20a within its finite scope (section 4): the
  2,000-trial cap with or without the kill switch, 6,000 trials with it, three forward years
  and the live sleeve excluded.
- The alpha in G1 gives no credit for plain momentum; a momentum-flavoured hypothesis must
  add something beyond it.
- The market changed from retail to institutional. Mitigated by G4, the half-year
  trajectory and forward-only evidence; an edge that exists only since 2024 cannot be
  proven from history.
- Positioning hypotheses have about 3.9 years of history and a higher bar.
- Neighbouring variations share luck, so G8 stops knife-edge flukes only.
- The operator sees forward records; the leak is bounded by forward slots and the
  protocol freeze.
- Slippage is unmeasured until a live sleeve runs.
- Pooled rules dilute edges that live in a few coins.
- The paper tool finds papers through arXiv's live search, which ranks by each paper's
  latest version, so which papers come up can carry a faint hint from text written after
  the cutoff, though the text served is always an earlier version. The holdout year is
  covered by the D20a check without the kill switch; for the forward period this ranking
  is the only channel, and it carries an ordering, never content (accepted 2026-10-22;
  a frozen local index of earlier versions would cost hundreds of thousands of fetches).
- The loop's structure check stops an identical strategy under another hypothesis id, and
  a batch whose every trial repeats a trial of the window, node names aside; a near-copy
  with one extra node is caught later, at selection, only when the two alphas correlate
  above 0.7 (D14). Strategies that differ but return identically are only reported.
- Exploration computes a trial from its campaign's span start, a holdout read from the
  window's search start, since the read loads every earlier day for warmup. Blocks with a
  fixed lookback, the bounded `latch` among them, give identical values once warm; the
  recursive smoothers (`ema`, `rma`, `rsi`, `atr`) keep a fading weight of the earlier days:
  by window 1's holdout about e^-93 for a 30-day EMA and about 0.05% for a one-year one,
  for a campaign starting in December 2021. Both runs read only data before each bar, so
  this is no leakage (accepted 2026-10-27). `buffered_select` keeps a pick while its coin
  stays between its two cut-offs, however long that is, so a coin parked there can be held
  in one run and not the other until it enters or leaves; a forward or live evaluation of a
  candidate using it computes its picks from the search start (accepted 2026-11-06).
- The trial count and PBO count how many strategies were tried, not that a planner designed
  one after reading the search period's breakdowns, and the protocol simulator has no
  adaptive planner. A block approved for a hypothesis's weakness, such as `buffered_select`
  for h2's fees, invites a re-run that inherits that hypothesis's luck; capital still rests
  on the forward record (accepted 2026-11-06).
- The sealed replay of a repair runs every replayed read on one pair of snapshots, so no
  repair can be approved once reads ran on both sides of a refreeze. Window 1 has none: its
  one read before its second refreeze is the refused one the replay skips.
- On the venue that built the window, a holdout read takes funding coverage from the build and
  checks none of it again, so it trusts that the confirmation snapshot whose hash the operator
  pinned is the build's output, as it already trusts that snapshot's prices. A snapshot written
  by other code under a pinned hash would pass; only someone with root on the host can do that
  (accepted 2026-11-07).
- Warmups follow a node's input ports, so a cross-coin block can still see its membership
  filling for a few dozen bars after its declared warmup at the start of a span.
- New building blocks are restricted by syntax, but code inside `building_blocks()` can
  still call libraries with global effects, so the operator's review stays the control.
- A process killed outside a trial run or a drafted span's reference portfolios restarts
  without a marker, so a step that is killed every time there still loops.
- A campaign that ends after its first batch almost never yields a candidate: its PBO ranks
  only one batch's near-identical variations (section 4).
- Hyperliquid-only coins, HIP-3 markets and order books are out of scope.

## 6. Build plan

Each phase ends with automated checks that pass before the next starts. Phases 3a and 3b
run in parallel on the fixture window from phase 2.
The operator also authorized phase 4 to proceed while phase 3b calibration was still
unaccepted. The follow-up simulation of 2026-10-11 accepted the 95% bound (section 4), and
the revalidation after G3 moved to full half-years kept it.

**Phase 0 (done, merged into `main`).** Evaluator family history,
verdict normalization, fold off-by-one with a guard, missing-threshold default. 138 tests
pass. It produced the runs the dry run re-scores.

**Phase 1 (done, 2026-10-09): remove the old protocol.** Delete `main.py`, `core/{memory,state}.py`,
`agents/base.py`, `swarms/trading/{config,state,planner,evaluator,promote,campaign_runner}.py`,
`data_fetcher.py` (after moving `_resample` out), `scripts/{run_campaign,next_campaign_request,backfill_verdicts}.py`
and their tests, plus the LangGraph and LangChain dependencies. Keep the signals, the
engine `_run` as a test oracle, `_resample`, the archive parser, legacy DB reads and the
Telegram send. Done: 35 tests pass and the repo has no old-protocol writers. The engine oracle and
legacy DB reads live under `swarms/trading/legacy/`; resampling and archive parsing are
standalone modules. The old campaign preparation CLI was also removed. Phase 7 deleted all
of them except the Telegram send; the signals stay frozen in `tests/legacy_signals.py`.

**Phase 2 (done, 2026-10-09): result contract and fixture window.** A run result holds daily gross P&L, cost
legs and funding (so frozen-path cost stress is arithmetic), coin × half-year totals, the
trade list, open positions and the eligible-coin count per day. A synthetic fixture window
of about 40 coins with a planted market factor, momentum structure and alpha, including one delisted coin, one
listed late, one illiquid one and one with a planted edge, with synthetic funding, mark
prices and metrics. This compact market fixture tests accounting and factor mechanics;
phase 3b uses longer return fixtures for multi-year gates. Done when: both serialize and
round-trip deterministically; the fixture
has at least nine simultaneously eligible coins after warmup; hand-built long, short and
open-position records reconcile daily P&L and cost legs on fill notional; liquidation is a
valid exit reason; malformed IDs, duplicate records, inconsistent fills, missing cost legs
and out-of-window accounting are rejected. Fixture checks cover listing and delisting,
illiquidity, known input availability and nonconstant planted factor paths.
Implemented in `swarms/trading/results.py`, with serialized fixtures in `tests/fixtures/`.
The 40-coin market fixture has 30 warmup days and 60 scored days; the full suite passes
94 tests. Engine behavior and statistical gate validation remain in phases 3a and 3b.

**Phase 3a: engine and lookahead harness.** Trades in, daily pieces out: fixed stake,
valuation every bar, funding at settlement mark prices, settlement close of delisted
contracts, capital reservation, 1x liquidation, scoring start separate from
data start, pooled stake, benchmark and reference portfolios rebalanced daily. The
`assert_causal` harness (perturb and truncate) over the block registry. Done when: the
engine matches `_run` (the legacy engine, deleted in phase 7) on signal timing, fills and
gross trade returns for all 200 Codex configs (not on net returns: `_run` charges the exit
fee on the entry stake, books profit only at exit and force-closes at fold ends), fee legs
on traded notional and funding legs on mark price match hand-built fixtures, a 1x short triggers the declared liquidation
approximation at its mark-price boundary, total open stake never exceeds one, and every
existing signal passes both lookahead tests. A loss followed by a new entry demonstrates
the normalized notional convention explicitly. Liquidation tests cover historical tier
changes, fee and funding depletion, a gap across the trigger, and ambiguous intrabar
ordering; missing tiers or insufficient mark data produce an invalid result. Any affected
path whose outcome cannot be bounded conservatively is invalid for gate decisions. (Since
2026-11-04 a strategy run bounds the intrabar orderings conservatively, as worst-case
liquidations: D2.)
Hand-computed collateral-sensitive fixtures reject paths that the approximation lets
survive incorrectly. Frozen-path cost stress remains a research measurement; live account
cash management stays with the deferred execution layer.
References use closes available before rebalance, exclude only coins missing rank
history, and check existing holdings for opening liquidation gaps before resetting their
daily basis. Missing whole-market bars invalidate the return series. Intrabar funding
checks retain the worst collateral depletion even if later settlements credit it back.

**Phase 3b: statistics and gate.** Alpha regression on the reference portfolios, G1 with
AR(1)-prewhitened Newey-West and V = 1/T, PBO on the alpha over the common span, G2-G9, candidate selection
(at most 3 per campaign, one per hypothesis), and a committed protocol simulator that runs
the complete sequence (all gates, repeated campaigns per window, 5 forward slots, monthly
sizing and drop rules) and reports per window the discovery rate for planted edges and the
false allocations and losses of no-edge candidates. Its reference scenario uses correlated,
fat-tailed returns (pairwise correlation 0.5-0.7, t(3) tails, GARCH volatility, a universe
growing from 20 to 100 coins); seeds are fixed and outputs committed; it sets the D20 bound
level. Done when: G1 matches the G1 equations on hand-computed fixtures, the alpha
regression removes the planted exposure and recovers the planted alpha on the fixture
window, every D20a target holds by at least 2 Monte Carlo standard errors, the simulator's
recorded outputs replace section 4, a planted strong rule is selected, and each check's
boundary cases pass. Before simulation, freeze the D20a horizon, loss measurement and
numerical calibration tolerances in its manifest. Use separate fixed seeds to calibrate
the D20 bound and validate the chosen policy, including repeated monthly checks and both
forward lookbacks across all candidates. Tests cover zero-variance factors and alpha,
collinear factors, N = 1, short samples and invalid effective sample sizes. Coverage checks
include persistent serial dependence and heavy tails beyond the reference scenario.
PBO fixtures ensure each split fits exposures using its selection half and applies those
frozen exposures to its other half, with block boundaries and ties fixed in advance.
Dedicated longer daily-return fixtures cover G3 half-year and G4 two-year boundaries;
a distributed planted edge passes G9, while an edge isolated to one coin fails it. These
fixtures supply the full-gate selection check that the short phase 2 market fixture cannot.
Numerical conventions: sample standard deviation; population skewness and Pearson
kurtosis; least-squares AR(1) prewhitening capped at ±0.97, with residual lag
cross-products divided by the residual count; zero luck threshold for one trial. PBO uses ten contiguous `numpy.array_split` blocks,
earliest blocks receiving the remainder, lexical selection ties and worst held-rank ties.
The drawdown boundary uses relative tolerance `1e-12` and no absolute tolerance. Forward
G5 runs once two daily observations exist, with the initial equity peak included.

**Phase 4: strategy language.** Building-block registry from the literature inventory,
JSON spec schema, interpreter, the current 4 signals as specs. Interface, from the
inventory's section 6:
- blocks map aligned panels (bar close × coin) to panels or market series, in three shapes
  (per coin, across coins, market) with one signature;
- a spec is a small DAG of named, typed, multi-input ports, validated for types, input set
  and timeframe, with one decision timeframe per spec;
- parameters are typed and published on fixed grids (durations in hours); no free-form
  expression language;
- warmup is a function of parameters, composed along the DAG;
- entries are pure, exits are state machines with entry-time context and a recorded reason;
- rebalancing keeps a coin that stays selected, and an exit and an entry may happen on the
  same bar; rank operands and directions are explicit in every spec;
- the output is a side per coin, never a size;
- cross-coin selection takes a minimum count per side, because the universe is about 20 coins
  in 2020;
- registry metadata includes input set, warmup, references with sample periods, and a known
  exposure tag (beta, momentum-like, carry, timing) so the Planner knows what G1 cancels.

Done when: the 4 specs reproduce `_run`, every block passes the phase 3a harness, event
blocks report entry days and coins per entry day, and weekly rebalance fixtures retain
selected holdings while allowing same-bar exits and entries without skipping a week.
Rank-based fixtures verify the named operand and long/short direction.

Phase 4 is implemented: 72 composable blocks, typed JSON DAGs, causal input preparation
and stateful execution policies. The 158 legacy configurations on 1h, 4h and 1d bars match
signal sides, and strategy specs reject the 42 on 15-minute bars (D9); 12 end-to-end cases
match trade timing, fills and gross returns after warmup. Every block
passes future perturbation and truncation checks. Weekly and event fixtures exercise
the spec-to-execution path. Implementation conventions are recorded in inventory section 6.
Since phase 7 these parity checks compare against the legacy signals frozen in
`tests/legacy_signals.py` and the trades the tests build from them.

**Phase 5: data.** Binance archives (1h klines with all columns, funding, mark prices, premium index,
positioning metrics as of bar close), the point-in-time universe, window manifest with
hashes and the symbol map, parquet under `data/historical/binance/`, built per window as
an exploration snapshot and a confirmation directory with separate OS users (D22). Every
input carries an explicit availability time. Known archive traps: klines are labelled by open time; the
positioning metrics' `create_time` marks the period start in every file whose labels show
it (checked on 2026-10-13: BTC from Sep 2020, ETH and a small coin from Dec 2021),
although issue #491 reports period ends until 2026-06-25, their daily files have missing
5-minute slots, repeated rows and rows out of time order, and some days have no file at
all; funding has no publication field and is applied at its settlement time; funding
intervals change without notice since 2025-05-02, so each settlement's recorded interval is
used, never intervals inferred from later settlements; mark-price klines supply funding
notionals; the monthly mark-price files lack whole days that the daily files hold (2022-10-02
and 2023-02-24 in every coin checked on 2026-10-13), as do most monthly premium-index files.
Window 1's first full exploration build also found: the 2020-12-01T23:00 premium-index bar
absent from both files of all 74 window 1 coins listed by then; funding gaps longer than the
recorded interval in 18 coins (FTT and SOL around 2022-11-10T00:00-04:00, when Binance
changed intervals); JUP's first settlement one 4h interval after its listing; metrics rows
stamped off the 5-minute grid in 127 files of seven coins (every row of ICP's 2022-10-30); and
an UNFI bar (2023-11-30T12:00) whose taker buy volume exceeds its volume in both files,
while its quote volumes agree with its prices. The first confirmation build (2026-10-16)
found premium-index days with no file in either archive in 29 coins listed in 2026, up to
57 days per coin, while their klines and mark prices are complete, and no funding
settlements recorded between 2026-06-24T00:00 and 05:00 in all 395 coins on 4h or 1h
intervals, an exchange-side pause read as tolerated gaps.
Done when: changing data at
or after date d leaves eligibility up to d unchanged, FTT and LUNA appear and drop out at
their delistings, resampled 4h and 1d bars equal Binance's own archives, availability
times are asserted for every input, and the runner's user cannot read the confirmation
directory. Fresh and cached klines, mark prices, premium index and funding reject missing
files and duplicate source rows. A monthly kline, mark-price or premium-index file lacking
bars takes each such day whole from its daily file, and the build records which daily file
patched which month. Klines and mark prices carry P&L and liquidation, so a bar missing from
both files still fails, as does invalid OHLC (a non-positive price, or a high below or a low
above the open or close). Inputs that only feed signals may carry unknowns, and nothing is
filled: a premium-index bar missing from both files, or on a day with no premium file at
all, stays missing and reads as unknown, never
as zero or older than the premium staleness limit; a bar whose taker buy volume exceeds its
volume, or taker buy quote volume its quote volume, keeps its prices while both fields of
that pair become unknown (negative flows still fail); and a day with an unknown hourly quote
volume does not count among the 30 complete days of the liquidity median. Funding books
exactly the settlements the archive records: a gap longer than the recorded interval is
tolerated up to 24 hours, and the first settlement may fall up to one recorded interval
after the read start, with nothing owed before it; a longer gap or a later first settlement
fails.
Positioning metrics take each file's label
convention from its own midnight labels (00:00 of its day for period starts, the next
midnight for period ends), else from the nearest such file (period starts on a tie), else
period starts; every observation sits at its period end and becomes usable only after the
publication buffer. Exact duplicate rows are dropped, the last of conflicting rows for one
time is kept, missing slots stay missing and the staleness limit turns older values into
unknowns. A metrics file the archive lacks (a 404) reads as a day of 288 missing slots, and
rows stamped off the 5-minute grid are dropped, leaving their slots missing; a failed
download, timeout, checksum mismatch or corrupt archive fails the build, as do on-grid rows
outside their file's day or a wrong symbol. The build records each file's convention, rows,
missing slots, duplicates, conflicts and rows off the grid, or that the archive lacks it.
The build report and the snapshot manifest list every tolerated item per symbol and input:
missing premium bars and absent premium files, unknown trade flows, funding gaps, late first settlements and metrics
files with rows off the grid. Incomplete resampled bars never appear complete, and a later funding settlement cannot change an
earlier interval or next-settlement feature. Delisting fixtures distinguish verified
settlement from the predeclared flagged last-mark fallback; missing both invalidates the
run. The venue preflight checks full-period coverage of every required input and the
12-month holdout before candidate admission, with Binance as the default when another
venue fails coverage.
Maintenance-tier fixtures convert venue currency caps and cumulative amounts into the
engine's normalized stake units using a currency-per-capital-unit value frozen in the
manifest. Mixing currency amounts with normalized stakes must fail validation.
Manifest integration tests cover every protocol number used by execution, reference
portfolios, statistics, gates and forward sizing; no runtime consumer retains a separate
hard-coded setting or environment override.

**Phase 6: store.** New Supabase tables (trials, campaigns, batches, run summaries, holdout
reads, forward slots) with SQL migrations in the repo; the old `runs` table frozen as
legacy and backfilled into the trial ledger. Writes raise on failure; counts are exact.
Done when: one test suite passes against both the local and the Supabase store. Decided
2026-10-20: before the first real campaign the ledger moves to our own PostgreSQL cluster on
the research server, because Supabase's free plan pauses after a week idle,
caps the database at 500 MB and has no backups.
The suite covers ordinary and D14 family counts, failed and repeated runs, code-fix
re-scores, and declaration-before-execution across crash recovery.

**Phase 7 (done, 2026-10-19): dry run.** Declare the 200 Codex re-scores in the trial ledger, then re-score
them clipped at Oct 2025. The 42 Codex configurations on 15-minute bars cannot run on hourly
data (D9); they are declared and recorded as failed trials, so they still count. Then delete
`_run`, the fold code and the old gate. Done when:
the report exists, the ledger holds all 200 declarations, and no candidate is emitted.
Implemented in `scripts/dry_run.py`, outside the frozen sources so window 1's build still
loads. Each re-score is a single-coin run of its legacy spec over the whole search period.
The reference portfolios are computed before the declaration, since they are no trial. A
Codex run whose coin is no window contract or never eligible, or that the strategy language
cannot express, is declared and recorded as failed too. The dry-run campaign stays hidden
from prompts like the runs it re-scores (D16), while its trials count. The deletion follows
the run, because it changes the hashed sources.
The dry run ran on the research server on 2026-10-18 at commit `fd30d90`, on window 1's exploration
snapshot (definition `19ca5b9c`, manifest `2d226a29`): campaign
`33b208e5-0278-4da7-8574-2c002c969c93`, batch `fb8d0774-ceb5-46bb-a62d-eccc3cc95eb1`. All 200
re-scores were declared; 158 completed and 42 failed under D9. The ledger's trial count was
1,054, the 854 legacy trials plus the 200 re-scores. No re-score passed the risk gate, so no
candidate was emitted or withheld: the best DSR was 0.044 (NEARUSDT, 1d breakout) against the
0.8 bar. 41 of the 158 were profitable at base costs and 28 under the cost stress. A re-score
took about 31 s on 1h bars, 9 s on 4h and 3 s on 1d. The report is
[dry-run-window-1-codex-rescores.json](dry-run-window-1-codex-rescores.json). Then `_run`, the
fold code, the old gate and the 4 bps metrics were deleted, with the legacy DB reads, the
Supabase API client, the minute archive reader and `_resample`. The deletion changed the hashed
sources, so window 1 needs a refreeze and a rebuild before phase 8's first campaign.

**Phase 8: LLM loop.** `ask()` with Codex and scripted adapters, the dedicated Codex home
with tools disabled (D23), batch Planner and reporter, hypothesis bank through the date-filtered arXiv
tool, uncertainty summaries, token budget, chaining with Telegram declarations, and the
forward-slot ledger that chaining stops on. The loop runs on the research server.
Done when: several batches run unattended on
the fixture window, a crash between declaring and executing a batch resumes without
duplicate trials, a campaign's trial count freezes when it ends and later batches for it
are rejected, no prompt contains data from the holdout start onwards, and all four
isolation checks pass on the research server. Real campaigns start only after phase 9 is built, so
one refreeze locks the loop, confirmation and the engine for window 1 (D21); phase 8 is
tested on the fixture window meanwhile.
Engine cost (2026-10-19): three reviews measured a pooled window 1 run on the research server at 16 to
24 minutes and 26 to 30 GiB on 1h bars, 7 to 9 minutes on 4h and 3 to 5.5 on 1d, with the
reference portfolios at about 24 minutes. Exact-result fixes, checked against the pre-fix
engine frozen as a test oracle, bring a run to about 1.5 minutes and 12 GiB on 1h bars, 0.6
minutes on 4h and 0.2 on 1d, and the reference portfolios to about 2 minutes. The array-engine rewrite is dropped: the reviews estimated about 1
minute and 5 to 7 GiB per 1h run for 5 to 12 days of work. Revisit only if a window's runs
near the memory cap.

**Phase 9: confirmation.** Holdout kill-switch reads (once per candidate), forward-slot
routing, overflow, the import-lint test, all running as the confirmation user. Done when: a second read of a candidate is
refused, a sixth candidate in a window becomes overflow and expires at the window roll, and
only confirmation code reads holdout or forward data, in the database too: the runner's
database role cannot read holdout reads. No slot is ever chosen by comparing forward
outcomes. Venue
preflight failure prevents a read on that venue, and flagged delisting fallback handling
is declared before any candidate is read. Before the refreeze, the 3-year retirement of
D20 becomes a protocol setting, and a simulation over 6 forward years checks the D20a
targets for candidates that still hold money after year 3, with the 24-month trailing
record of D20, the correlation rule of D14 in candidate selection, the 6-year targets
frozen in its model before it runs and the retirement's cost to discovery reported. The
loop-filled neighbourhood of D15, G8's identical-returns rule and D16's wait for a batch's
journal delivery land before the refreeze too, with D21's upgrade-only versions in the
code-version check and the approvals, and the data code reads an earlier contract on a
reused archive symbol by date range, with window 1's 9 records added before its rebuild
(D7), and window 1's maintenance-margin brackets replace its flat tier, with their sources;
the restore marker and the reconcile command come with part F. That run, on window 1's final settings, is the report its
freeze admits for allocation at 95% (D21). Today `forward_trailing_days` sets both that record and the 12-month drop rule
of D19, so the trailing record gets its own setting and the drop rule keeps 365 days.

**Deferred until the first candidate passes its holdout:** the forward record service on
the trading venue's data, the live sleeve execution layer (fill confirmation with a polling
backstop, startup reconciliation, balance checks, duplicate-safe order IDs, journal, kill
path), containment (dedicated subaccount or wallet with a fixed small balance, trade-only
API key restricted to the host's IP, 1x leverage, Telegram commands accepted only from the
operator's chat) and progressive sizing operations. The Hyperliquid recorder is
issue #14.

## 7. Open implementation choices

Decided on 2026-10-21 and 2026-10-22, in the phase 9 interview and after the system review:
- candidates whose whole-record bound is still at or below zero retire at 3 forward years
  (D20);
- PBO stays per campaign for window 1 (the PBO rule above);
- sizing is switched on through calibration admission (D21);
- candidates correlated above 0.7 are deduplicated at selection and at slot admission (D14,
  D18);
- the loop fills each batch's neighbourhood around the planner's centre (D15, G8);
- a batch runs only after its journal line has left the host, and restores are reconciled
  against the exported journal (D16);
- CLI and model upgrades come in as checked upgrade-only code versions (D21);
- window 1 keeps 9 of its 16 earlier contracts on reused archive symbols; the other 7 lack
  archived funding, a full day or dates (D7);
- window 1's maintenance margin uses the common small-coin brackets, and a liquidation books
  the whole stake as lost (section 3, measurement);
- overflow candidates expire at the window roll (D18);
- the paper tool's search ranking stays an accepted limit (section 5);
- holdout reads run automatically after each campaign, and the operator sees their full
  result (D17);
- a read that keeps failing stops the confirmation service instead of dropping candidates,
  and repair versions can fix a crash bug in the confirmation code; the engine is never
  repaired within a window (D17, D21).

Decided on 2026-10-26:
- the mean null loss is judged by the larger of the split and direct upper bounds (D20a);
- window 1 declares no literature hypotheses (D14);
- window 1 trades candidates raw (D19);
- size and carry exposures are reported offline (section 3, risk gate).

Decided on 2026-10-27, after part F's fixture campaigns, in which 83 of 264 trials never
traded and about 19 more repeated an earlier batch's returns:
- a planner may end its campaign from the third batch on, only while no trial of the
  campaign clears the DSR threshold at the current trial count (planner stop, D28);
- the planner sees each earlier batch's centre and varied parameters, and the reviewer sees
  its batch's; these are designs, never per-run results, so D27's ban on raw run lists
  stands;
- every role reads the same judging and execution rules; the drafter and the planner read
  every block's definition with its warmup, the reviewer those of its batch's blocks; and
  the answer schemas restate the length limits the strict schema used to hide;
- batch reports count the variations that never traded and group failure messages;
- a batch whose every trial repeats a trial of the window, node names aside, is refused
  before declaration, and reports name the earlier batch whose returns a variation
  repeats exactly (in the fixture, 9 of campaign 2's 20 batches were exact repeats);
- the planner sees the window's building-block proposals with their dispositions, and a
  proposal named like an existing block or an earlier proposal is not filed; there is no
  cap, since proposals never run and only cost the operator's review time (campaign 1 of
  the fixture filed 13, nearly all one idea, because no planner call saw the earlier ones);
- a batch can vary only parameters its blocks read at the centre, and steps only through
  values its node accepts on the timeframe; a block refuses a window too short to give a
  value and an hour its bars never close at, and a hypothesis may name only coins eligible
  in the campaign's span;
- a single-coin run evaluates its graph on every coin and trades only its own, in
  exploration and confirmation alike, so market context such as `coin(BTCUSDT)` and
  cross-sectional ranks reach it;
- `top` and `bottom` count from their own ends and pick floor(quantile x n) coins each,
  where `top` used to round up, take one coin more than `bottom`, and take every coin at a
  quantile of 0.8 or 0.9 when quantile x n was whole;
- nine blocks join the language: `constant`, `add`, `multiply`, `where`, `mask`, `latch`,
  `event_reduce`, `cs_wmean` and `ts_pair_stat` (building-block inventory, section 5).

Decided on 2026-11-04, after window 1's first two campaigns, in which 39 of 124 trials failed
on liquidations the engine wouldn't order inside a bar (four whole batches of campaign 2,
the whole first batch of campaign 1) and campaign 2 ended at its token budget after 13 of its
20 batches:
- a strategy run resolves a liquidation its bar can't order to the worse outcome and flags it
  instead of failing the trial; batch reports count them and the execution rules tell every
  role, while reference portfolios keep refusing all but the depleted-collateral case (D2);
- the token budget rises from 5,000,000 to 12,000,000 tokens, still counting cache reads:
  Claude at max effort counted 5.33M for 13 batches, two thirds of it cache re-reads, where
  OpenAI's three-batch campaign counted 0.33M (D26);
- `fill_forward` joins the language, approved from campaign 2's proposal: a coin's last
  present value carried over at most L - 1 missing bars, for hours up to 48, so one missing
  positioning snapshot no longer blanks every rolling window over it (building-block
  inventory, section 5);
- window 1 takes these as its first refreeze version, which re-scores all 85 of its completed
  trials identically and judges both campaigns again to their recorded verdicts before
  approval; the window keeps its id, its two campaigns and its
  counts, and the readiness and warmup changes below, which would alter completed results,
  wait for window 2 (D21);
- the ledger cluster's start checks that /srv/schwarma is the mounted dataset: datasets
  that zfs-mount.service mounts have no mount units, so after the power outage of 2026-10-28
  the cluster started before its pool imported.

Decided on 2026-11-06 and 2026-11-07, after campaign 4's candidate (h2, funding beyond the
trend, DSR 0.87, PBO 0.37) had its holdout read refused before its strategy ran: the
preflight covered each funding settlement forward over its own interval, while the window
build reads it back to the settlement before, so 144 moves of 115 coins to a longer funding
schedule in the holdout year read as gaps:
- on Binance, which built the window, funding coverage is the build's own check: settlements
  carry no span of their own, the build writes a snapshot only once they cover every contract,
  and the snapshot's hashes keep what it checked, so a second rule could only disagree with
  it. The preflight walks the inputs whose rows carry their own span (phase 9 brief, 5.3);
- a refused preflight fails the read's attempt, so the breaker stops the service and the
  operator records the read as failed on its own data or ships a repair of the preflight
  (D17, D21);
- campaign 4's candidate keeps its failed record and is not read while the window's campaigns
  run: a second read would rework the records' one read per candidate mid-window (replaced on
  2026-12-01, below: with the campaigns over, it gets its first and only read in the
  live-timing replay). The sealed replay skips reads
  refused before this change, since replaying one under a fixed preflight would run it on
  the holdout for the first time. Later campaigns may return to h2; their models never learn
  of the read;
- `buffered_select` joins the language, approved from campaign 4's proposal on 2026-11-06,
  before any window-1 holdout number existed: a pick that enters at one rank share and holds
  inside a wider one up to 0.5, moving only on bars where its `when` input is true, with
  min_count over the whole pick. The literature-only inventory already prescribed this
  buffer as a hysteresis exit (building-block inventory, section 6 item 14);
- window 1 takes these as its second refreeze version, which re-scores every completed trial
  identically and judges all four campaigns again to their recorded verdicts (D21).

Decided on 2026-12-01, after the December audit found that the engine fills at a funding
stamp's first trade, which a live account can't get while it collects that settlement's
funding or avoids paying it. The rules below pre-register the live-timing replay; the replay's brief
(kept private) holds its run list and its clarifications; the results are in
[live-timing-replay-results.json](live-timing-replay-results.json):
- **live timing:** when a bar opens on one of a contract's funding settlements, an exit or an
  entry in that contract at that bar fills at the price 60 seconds after the stamp. That price
  is the open of the first 1-minute bar at or after T+60 s and before the hour ends, from
  Binance's 1-minute archive of the contract's directory (monthly where cached or covering
  several needed days, daily otherwise), or the close of the hourly
  kline that starts at the stamp where the archive has none. Only the price moves: the fill's
  time stays the bar's open. Delisting and liquidation exits keep their own prices, intrabar
  liquidation and trailing checks stay on hourly marks as an accepted approximation, and the
  reference portfolios keep their 00:00 opens for this replay. The engine runs at live timing
  only when a run asks for it, so every earlier result keeps its fills;
- D19's paper record fills at live timing at stamps;
- **the replay:** window 1's three funding strategies are re-run exactly as frozen, at live
  timing, with each candidate's batch on the search period: campaign 8's batch 1 (5 runs) for
  the sniper, campaign 8's batch 12 (9 runs) for the bounce and campaign 4's batch 8 (9 runs)
  for the spark. They are judged by G1-G9, G1 at N = 2,001 (window 1's 1,974 trials, these 23
  and the 4 outside trials of Astraeus's sleeve, backfilled first) and G8 on the re-run batch.
  The sniper and the bounce then get their kill-only re-read of the holdout at live timing
  (D17), and the spark its first and only read there if it clears G2-G9 on the search period;
- **each strategy's outcome:** works if it clears G1-G9 on the search period and G2, G5, G7 and
  G9 on the holdout; unproven_candidate if it clears all of those but G1, for the operator to
  judge at the testing bar's door; dead otherwise, which releases its forward slot. PBO is
  waived for the replay as a scope cut; its earlier values were computed on stamp fills;
- campaign 4's candidate gets its first and only read in the replay, replacing the
  2026-11-07 decision above: the window's campaigns are over, its read never ran on holdout
  data, and its spec is frozen in the ledger;
- **outside trials:** runs made outside the campaign loop on a window's data are written to
  the ledger as their own kind before they run, count toward every trial count their period
  overlaps, and record their result once, through the owner. The replay's holdout runs lie
  outside window 1's search period and count toward window 2's;
- **a data-code override:** a named outside analysis may open a frozen snapshot under changed
  data code. It skips only the data-code check and keeps every manifest, artifact and row
  check, and the analysis records both data-code hashes, its commit, its code version and the
  SHA-256 of every 1-minute archive it read. The replay runs from its own checkout on the host,
  outside window 1's code versions;
- the replay reports aggregate holdout diagnostics (price against funding P&L, per-trade edge
  by year, and P&L by month, coin, funding interval and leg), which a read otherwise keeps
  sealed.

Still open, before the live sleeve: the level of a total exposure cap and running the
execution layer off the shared host. The cap's measure is decided (2026-10-26): beta times
notional, market and momentum exposure, summed book-wide across venues, while collateral
limits stay per venue. It counts the operator's long-only MA book ("hpm daily": BTC, ETH and
SOL against USDC spot on daily signals) at its full notional, about 33,300 USD long with every
signal on, rather than its daily state, so schwarma's sizing never depends on the MA signals.
A later book-level hedge targets schwarma candidates' beta, never the MA book's directional
position, and keeps its P&L out of the candidates' paper records.

Before window 2: the declaration path for literature hypotheses (D14), due before window 2's
first result; a simulation of per-hypothesis PBO (the PBO rule above); hedged versions of
D19's and D20's raw-P&L rules, if the live sleeve hedges candidates' beta; a holdout read
that starts its history at its candidate's campaign span, carried in the candidate record
and its sealed payload, so it continues exploration's computation exactly; warmups that
count the membership a cross-coin block reads; readiness that blanks a lagged input
only over the bars a block reads, so one missing value no longer blanks `lag` over 720
hours for 721 bars; a token budget that counts cache reads at their cost, or one per
provider; a rule for reference portfolios' intrabar ambiguities that can't raise a
strategy's alpha; a code identity that covers data code, so a change of the engine alone
can be a refreeze version; a near-copy check against candidates whose read failed, so a
cheaper sibling of a failed candidate isn't read on the same holdout; a one-line reason
with each block disposition that cites no holdout or forward outcome; a simulation of a
planner that re-runs its best hypothesis in later campaigns; a sealed replay across a
refreeze; and a build that fetches a delisting's last funding settlement from the
`<SYMBOL>SETTLED` directory when the delisting falls on the contract's final archive day, which
it now misses (no window-1 contract delists on its final archive day).

## 8. Issue mapping

#1 (short splits) → D5, D6. #2 and #10 (test execution, certification) → D17-D20. #3 and
#8 (coverage map) → D27. #4 (provenance) → D21, phase 5 manifest, model ids per call. #5
(repeated plans) → D15, D27. #7 (pinned-anchor campaigns) → D5. #9 (Telegram) → D24, D25,
D28. #11 (DSR, PBO, perturbation) → G1, PBO rule, G8. #12 (validate the backtester) → D29,
phase 3a. #13 (structured output) → D26. #14 (Hyperliquid data) → D8.

## 9. Validation brief

For an independent reviewer. Read this file, [CONTEXT.md](../CONTEXT.md), the code under
`swarms/trading/`, and a colleague's research principles. Do not
edit anything. Report findings ranked by severity, each with evidence and a suggested fix.

1. **Integrity.** Do the decisions contradict each other? Is there any path by which
   information from the sealed holdout or the forward period reaches exploration, the
   candidate selection, or the protocol settings? Is any trial left uncounted? Does
   anything violate those principles?
2. **Power.** Taken together, is the protocol too strict to ever find a real strategy?
   Which checks bind for a genuine Sharpe 1.5-2.5 pooled rule, given correlated trials,
   fat tails, crypto's common market factor and a universe that grows from few coins in
   2020? Which numbers would you change, and what would that cost in false positives?
3. **Architecture.** Is the build plan sound against the current code? Where should the
   seams go, what is the migration path, what is missing, and is the phase order right?

## 10. Changes after validation (2026-10-09)

First round, three reviews (integrity, power simulation, architecture):

- **Holdout becomes a kill switch; capital evidence is forward-only from each candidate's
  freeze.** Window 1's holdout was contaminated by legacy runs, LLM training data likely
  covers recent months, and each window's forward period becomes the next window's
  holdout.
- **Forward slots replace holdout checks** as the per-window cap (5).
- **Progressive sizing replaces "small capital, then full size at 99%".** Repeated looks at
  a growing record inflated the false-positive rate, and long proof periods wasted edges
  that decay.
- **G1 is computed on the alpha** after removing the three reference portfolios, at 0.80,
  with Sharpe variance 1/T and Newey-West; "beat the basket" (G10) is gone. Trend timing in
  trending markets was the real false-positive source.
- **PBO at 0.5 on the alpha** over the campaign's common span; it adds little once G1 applies.
- **One candidate per hypothesis; a fixed variation grid; trials written at declaration;**
  re-scores, outside analyses and single-coin follow-ups counted.
- **Pooled checks reworked:** entry days instead of trades, best days and best month instead
  of best trades.
- **Visibility enforced in the data layer and by isolating LLM calls;** directives removed;
  confirmation messages sent by code; legacy runs hidden from prompts.
- **Protocol frozen per window** in a hashed manifest, with environment overrides removed.
- **LangGraph and LangChain removed;** one `ask()` interface.
- **LLM isolation made concrete** after a homelab review: a dedicated Codex home with every
  file, browser and agent tool disabled, a date-filtered arXiv server as the only tool, and
  a canary test; per-window snapshots with a separate confirmation user; model ids fixed per
  campaign.
- **Inputs widened** to every kline column, the premium index and positioning metrics, with
  input sets per campaign; a strategy language with reviewed building blocks added.
- **Build order rewritten** around a result contract and a synthetic fixture window.

Second round, an independent reviewer:

- **G1 written as equations,** with exact reference-portfolio recipes, a collinearity rule,
  the alpha keeping its intercept, and the effective sample used in both the luck bar and
  the confidence.
- **Capital reservation and 1x liquidation:** introduced a one-unit concurrent budget and
  a liquidation check; D2's revised approximation and phase 3a tests qualify their limits.
- **Fees on traded notional, funding on mark price, delistings at settlement;** parity with
  the old engine limited to timing, fills and gross returns.
- **Sizing:** no floor, the 95% bound, forward alpha with frozen exposures, raw P&L must be
  positive; the goal reworded to match.
- **Literature hypotheses form one family per window** with a fixed neighbourhood for G8.
- **The trial ledger comes before the dry run** (phases 6 and 7 swapped).
- **Paper versions pinned** to the newest one before the holdout start; funding schedules
  taken as known at the time; overflow queue order fixed at admission.
- **A committed protocol simulator** replaces the unpreserved validation numbers.
- **Rebalancing semantics and rank directions made explicit;** the B03 direction error in the
  inventory corrected.

Third round, the same reviewer on the revised plan:

- **Notional accounting stated:** gains and losses never change capacity; the cap covers
  concurrently open stake only.
- **Liquidation approximation:** recorded maintenance-margin tiers, triggered by the
  bar's mark-price extreme; phase 3a checks collateral-sensitive and ambiguous cases.
- **Sizing bound defined** with the G1 uncertainty formula, worded as a monthly check, and
  calibrated by the simulator against new window targets (D20a).
- **Fixture widened to about 40 coins** with planted factor structure; degenerate cases
  defined.
- **Venue preflight, a concrete delisting fallback, and four isolation checks** including a
  dedicated OS user for research LLM calls.

Deployment, agreed with a homelab review (2026-10-11):

- **The research loop runs on a dedicated host** from phase 8; `host/` and
  `scripts/install-host.sh` hold its users, paths, wrappers, units and provisioning.
- **Calls cross OS users through two sudo wrappers** (`schwarma-ask`, `schwarma-confirm`)
  with fixed exit codes, so the runner never parses Codex output (D26). Phase 9 replaced the
  `schwarma-confirm` wrapper with a separate, sandboxed confirmation service the runner never
  calls (2026-10-23).

Phase 3b calibration follow-up (2026-10-11), decided after the first recorded simulation:

- **The effective sample prewhitens with AR(1)** before Newey-West, in G1 and the D20 bound.
  The fixed lag rule alone left the Sharpe standard error about 1.37 times too small at
  AR(0.8), so persistent null runs passed G1 far too often.
- **Mean null loss splits** into the expected number of nulls admitted per window, bounded
  from the pipeline windows even when none is admitted, times the expected loss of an
  admitted null, measured on 8,192 forward-only null records per scenario and phase. The
  split is checked against the direct window losses; "unresolved" is no longer an outcome.
  When the bound on any null being admitted is below 5%, the 1-in-20 window loss is 0.
- **Calibration uses 1,024 windows per scenario.** 128 windows could pass the 5% full-size
  target with at most one event.
- **Fresh seeds** for calibration, validation, discovery and the forward records, disjoint
  from every earlier run and frozen in the simulation model before the run. The first
  recorded results stay beside the new ones as history.
- **Host moved to a bigger server** (2026-10-12): the first host's 8 GB can't hold a
  full-window pooled run. The research server gives schwarma a 40 GiB cap beside the team's
  databases and services.

Archive defects found by window 1's first exploration build (2026-10-15), one policy per kind
approved by the operator:

- **Klines and mark prices stay strict,** because P&L and liquidation come from them. Inputs
  that only feed signals may carry listed unknowns; nothing is invented or filled.
- **Tolerated as unknowns:** premium-index bars missing from both files or on a day with no
  premium file at all (added after the first confirmation build, 2026-10-16), trade flows a bar
  holds inconsistently and metrics rows off the 5-minute grid. Funding books only recorded
  settlements and fails on gaps over 24 hours or a first settlement more than one interval
  after the read start.
- **The build report and the snapshot manifest list every tolerated item.**

Reference liquidation on depleted collateral (2026-10-18). The phase 7 dry run's first
reference computation on real data stopped at one bar of the search period that crossed only
the depleted-collateral trigger: an M_LS short in SRMUSDT at 2022-11-14T23:00, during the FTX
collapse, after paying 7.4% of its stake in funding that day, spiked to 1.88 times its entry
against a full-collateral trigger of 1.95. Binance takes funding from isolated margin, so
reference portfolios now exit at the depleted-collateral trigger and flag it; strategy runs
still treat such a path as invalid.
