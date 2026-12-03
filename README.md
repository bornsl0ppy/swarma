# swarma

A research framework where LLM agents propose crypto trading strategies from papers and market mechanisms, and
deterministic code tests every one of them under rules built to keep the search from fooling itself.

I built it to see what happens when you point a swarm of agents at six years of Binance perpetual futures. One
research window ran in November 2026: about 2,000 counted trials, three finalists, no survivors. The project is
retired. The framework is the part worth reading.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/spark-dark.svg">
    <img src="docs/charts/spark-light.svg" width="760" alt="The spark strategy climbs to +100.6% over the 2020-2025 search period, then loses 20.1 points in its sealed holdout year to end at +80.4%.">
  </picture>
</p>

| Finalist | Idea | Search, 2020-2025 | Sealed year | Outcome |
|---|---|---|---|---|
| Spark | Short coins whose funding runs high for their price trend, long the opposite | +100.6% | -20.1% | lost on the sealed year |
| Sniper | Short crowded coins into the funding payment and collect it | +5.4% | +3.1% | failed the search gates |
| Bounce | Buy the rebound right after the funding payment | +3.0% | -0.1% | failed the search gates |

Returns are on a fixed stake, after fees and funding. A fill that lands on a funding payment is taken 60 seconds late,
as a live account would get it. The full record is
[plans/live-timing-replay-results.json](plans/live-timing-replay-results.json).

## How it works

```mermaid
flowchart LR
    A["arXiv papers dated<br/>before the holdout"] --> D["Drafter<br/>hypothesis bank"]
    D --> P["Planner<br/>a batch per hypothesis"]
    P --> L[("Trial ledger<br/>declared before running")]
    L --> E["Engine<br/>frozen 2020-2025 data"]
    E --> G{"Gates<br/>G1-G9"}
    G -- batch summary --> R["Reporter"] --> P
    G -- candidate --> H["Sealed holdout<br/>one read"]
    H -- pass --> F["Forward paper record"]
```

- **Agents.** For each campaign a drafter builds a hypothesis bank from an arXiv tool that serves only paper versions
  submitted before the holdout starts. A planner turns one hypothesis at a time into a batch: a stated mechanism, a
  strategy composed from 83 lookahead-tested building blocks, and 5 or 9 neighbouring parameter variants. A reporter
  summarizes each batch for the next plan, with its uncertainty ("best Sharpe 1.1 ± 0.42, indistinguishable from luck
  after 37 trials"). Campaigns alternate between OpenAI's Codex CLI and Anthropic's Claude Code CLI.
- **Sandbox.** The agents run through a root-owned wrapper as their own Unix user, in an empty directory, with the
  paper search as their only tool and a strict JSON schema for every answer. Before a model is approved, a scripted
  stand-in takes its place and tries shell, file, web and agent tools, reads a planted token, and hunts for canaries
  beside the holdout data and in later paper versions. Every attempt has to fail.
- **Engine.** A deterministic backtester on frozen snapshots of Binance's public USD-M archives: hourly candles, mark
  and premium prices, funding and positioning. It charges fees and funding, liquidates on the exchange's margin
  brackets, handles delistings, and takes the worst case whenever a bar can't tell the order of events.
- **Ledger.** An append-only Postgres ledger records every trial before it runs. Failed, repeated and re-scored trials
  all count, and the count sets the bar the best of them has to clear.
- **Gates.** Nine deterministic checks judge each run's alpha, its returns minus what the market and momentum explain.
  No agent decides anything.

  | Gate | Passes when |
  |---|---|
  | G1 | Deflated Sharpe ratio is at least 0.80 at the full trial count |
  | G2 | Still profitable at 10 bps per side |
  | G3 | Profitable in at least 55% of calendar half-years |
  | G4 | The last two years are profitable on their own |
  | G5 | Worst drawdown within 2.5 times annualized volatility |
  | G6 | At least 50 entry days or trades |
  | G7 | Still profitable without its 5 best days and without its best month |
  | G8 | At least half of the batch's variants are profitable |
  | G9 | Still profitable without its best coin |

- **Sealed holdout.** The last year of data sits behind a separate Unix user and database role that the search can't
  read. Each candidate gets one read, as a kill switch: failing it drops the candidate, and passing it only earns a
  forward record.
- **Frozen versions.** Data snapshots, code and host artifacts are hashed, and every result records the hashes. A
  refreeze re-scores every earlier trial and has to reproduce each one exactly.
- **Calibrated first.** Before the first real campaign, simulations of planted edges hidden among null strategies
  checked that selection and sizing behave (section 4 of the protocol).
- **Operator.** A Telegram bot posts declarations, results and alerts and takes `/status`, `/batches`, `/pause` and
  `/resume`. Nothing typed there reaches the agents.

## Why the bar is so high

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/luck-bar-dark.svg">
    <img src="docs/charts/luck-bar-light.svg" width="760" alt="The annualized alpha Sharpe needed to pass G1 rises with the number of strategies tested: 0.35 for one, 1.14 for twenty, 1.79 for this project's 2,001.">
  </picture>
</p>

The more strategies you try, the luckier the best one looks. G1 corrects for it by asking the best of N trials for a
Sharpe that grows with N. One idea needs an alpha Sharpe of 0.35 to pass. This project's 2,001 trials needed 1.79,
and real daily strategies rarely get that high.

<details>
<summary>The numbers behind the chart</summary>

| Strategies tested | Alpha Sharpe needed |
|---:|---:|
| 1 | 0.35 |
| 10 | 1.01 |
| 20 | 1.14 |
| 100 | 1.41 |
| 1,000 | 1.71 |
| 2,001 | 1.79 |
| 10,000 | 1.96 |

5.75 years of daily returns, a Deflated Sharpe of 0.8, from `swarms.trading.loop.significance.sharpe_bar`.
</details>

## What I learned

- **A wide search mostly finds luck or bugs.** I expected a big agent sweep to turn up an edge. On six years of data,
  2,000 tries push the bar to a Sharpe near 1.8, so whatever clears it is more likely a lucky draw or a simulator
  artefact than a strategy. The next study gets a few pre-registered hypotheses and a small trial count.
- **The guards did their job.** The spark cleared all nine gates and still lost 20% in the year it never saw. The single
  sealed read caught it.
- **Model the fill you can actually get.** The sniper and the bounce first passed everything with fills at the funding
  payment's own price. Filled a minute later, both edges were gone. An outside review caught that one.
- **Agents are cheap, tireless hypothesis generators.** Window 1 ran 10 campaigns and 600 trials in a week on two
  consumer subscriptions, and the agents proposed two new building blocks that made it into the catalogue.

## Repo map

| Path | Contents |
|---|---|
| `swarms/trading/` | engine, building blocks, gates, statistics, ledger store, holdout reads |
| `swarms/trading/loop/` | the agent loop: prompts, calls, batches, reports, runner |
| `host/` | agent wrapper, paper server, verifier, answer schemas, systemd units |
| `operator_bot/` | the Telegram bot |
| `scripts/` | window build and freeze, approvals, isolation checks, simulations, the live-timing replay |
| `supabase/migrations/` | the ledger schema, named after where the ledger first lived |
| `plans/` | the research protocol, window 1's definition, simulation evidence, results |
| `docs/charts/` | the charts above and the script that draws them |

## Run it

```bash
uv sync --locked
uv run pytest -q
```

The tests run offline. The ledger's Postgres tests need a disposable server that trusts its roles:

```bash
docker run --rm -d -p 127.0.0.1:55418:5432 -e POSTGRES_HOST_AUTH_METHOD=trust postgres:18
STORE_TEST_DATABASE_URL="host=127.0.0.1 port=55418 user=postgres dbname=postgres" uv run pytest -q
```

The dump tests also want that server version's `pg_dump` and `pg_restore` first on `PATH`.

A real window downloads Binance's public archives (several GB) with `scripts/build_window.py` and wants a Linux host
with about 40 GiB of memory. `host/` and `scripts/install-host.sh` describe that host.

## Check the published numbers

Every result in [plans/live-timing-replay-results.json](plans/live-timing-replay-results.json) records the code
version that produced it. This tree hashes to the same one:

```bash
uv run python -c "from swarms.trading.code_versions import code_version; print(code_version('.'))"
# 0a4ba10dc10c6d0a8ca34a4e87df69c5c374ae13f5422b8320c89168ab6852af
```

## Read more

- [plans/research-protocol.md](plans/research-protocol.md): every decision, the numbers behind it and the known limits
- [CONTEXT.md](CONTEXT.md): the glossary

The working name was *schwarma*, German *Schwarm* (swarm) plus shawarma, so the host files and service users still
carry it. MIT licensed.
