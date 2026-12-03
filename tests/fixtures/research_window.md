# Synthetic research window

`research_window.zip` contains CSV tables and JSON metadata. It contains no market data.
Load it with `tests.fixture_window.load_fixture_window()`; the result exposes `metadata`
and `tables`. The loader parses each table's declared clocks as UTC timestamps.

Regenerate from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m tests.fixture_window
```

The seed is `20261009`. The window covers 2024-01-01 00:00 through 2024-03-31 00:00 UTC.
Scoring starts on 2024-01-31 after 30 complete warmup days, leaving 60 scored calendar
days. Hourly bars cover `[open_time, close_time)` and carry the close-time label.
The last close belongs to the final interval ending at the exclusive window cutoff.

There are 42 synthetic symbols and 87,201 traded hourly bars. Applying D7's listing-age
and prior-30-day quote-volume rules gives 38-39 eligible coins throughout scoring.

| Table | Content | Availability |
|---|---|---|
| `klines` | OHLC, base/quote volume, trade count, taker-buy base/quote volume | Bar close |
| `mark_prices` | Separate mark OHLC, with nonzero basis to traded prices | Bar close |
| `premium_index` | Premium-index OHLC | Bar close |
| `metrics` | Open interest and value; top-trader account/position, global-account and taker ratios | Observation + 5 minutes |
| `funding` | 11,380 settlements with rate, recorded interval and settlement mark | Settlement + 1 minute |
| `factors` | 2,160 rows of generator factors and planted-edge truth | Test-only truth |

`metadata.json` identifies tradable input tables separately from truth. The factors are
synthetic log-return drivers, not the G1 reference portfolios. Future tests must construct
the actual reference portfolios from tradable inputs. No strategy may consume truth.

| Symbol | Case |
|---|---|
| `SYN003USDT` | Premium sign predicts a planted log-return component two bars later |
| `SYN004USDT` | Funding changes from 8-hour intervals to 4 hours after day 50, then 1 hour after day 70 |
| `SYN037USDT` | Delisted on March 16; metadata records a March 9 notice and explicit delivery settlement price |
| `SYN038USDT` | Daily quote volume remains below the $10M eligibility floor |
| `SYN039USDT` | Listed February 10; reaches 30 days of listing history on March 11 |
| `SYN040USDT` | Below the eligibility floor; stops on March 2 at 09:00, its final archive day is March 4 |
| `SYN040USDT-20240304` | Relaunch on `SYN040USDT`'s archive symbol, listed March 4 with bars of its own |

The planted edge contributes `0.0012 * sign(premium_close[t-2])` to hourly log return.
Its signal is available a full hour before the target bar opens. The first two bars use
the declared initial signal. The edge coin has no additional independent noise; market
and momentum exposures remain. Other coins have varying factor loadings and independent
noise. Momentum includes drift and a varying common component, allowing 30-day return
ranks and portfolio exposures to vary.

The manifest also records synthetic maintenance-margin tiers for engine tests. These
values, funding lags and publication delays are fixture assumptions, not venue claims.
Metric/funding rows can become available after the final cutoff; consumers must filter
by `available_at` when reading as of a decision time.

CSV floats use 10 significant digits; tests recover the planted component within
`2e-9` and compare every serialized table against regeneration. ZIP entry timestamps are
fixed, so regeneration is byte-identical with the pinned environment.

This window exercises accounting, clocks, lifecycle and factor mechanics. Its 90 days
cannot validate G4's two-year requirement, and its single-coin edge cannot pass G9.
Phase 3b supplies longer daily-statistical fixtures and pooled edges for full gate tests.
