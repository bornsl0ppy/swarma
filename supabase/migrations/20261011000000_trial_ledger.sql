-- Portable subset: the local SQLite store runs this file too.

create table if not exists campaigns (
    id text primary key,
    window_id text not null,
    kind text not null check (kind in ('exploration', 'literature', 'maintenance')),
    search_start timestamptz not null,
    search_end timestamptz not null,
    declaration jsonb not null,
    declared_at timestamptz not null,
    check (search_start < search_end)
);

create table if not exists batches (
    id text primary key,
    campaign_id text not null references campaigns (id),
    sequence integer not null check (sequence > 0),
    hypothesis jsonb not null,
    declared_at timestamptz not null,
    unique (campaign_id, sequence)
);

create table if not exists trials (
    id text primary key,
    kind text not null check (kind in ('run', 'rescore', 'legacy', 'outside')),
    batch_id text references batches (id),
    ordinal integer,
    rescore_of text references trials (id),
    spec jsonb not null,
    symbol text,
    period_start timestamptz,
    period_end timestamptz not null,
    declared_at timestamptz not null,
    check ((kind in ('legacy', 'outside')) = (batch_id is null)),
    check ((batch_id is null) = (ordinal is null)),
    check ((kind = 'rescore') = (rescore_of is not null)),
    check (period_start is null or period_start < period_end),
    unique (batch_id, ordinal)
);

create table if not exists run_summaries (
    trial_id text primary key references trials (id),
    status text not null check (status in ('completed', 'failed')),
    summary jsonb not null,
    recorded_at timestamptz not null
);

create table if not exists outside_results (
    trial_id text primary key references trials (id),
    analysis text not null,
    status text not null check (status in ('completed', 'failed')),
    record jsonb not null,
    recorded_at timestamptz not null
);

create table if not exists holdout_reads (
    trial_id text primary key references trials (id),
    venue text not null check (venue in ('binance', 'hyperliquid')),
    declared_at timestamptz not null,
    window_id text not null,
    journal_sequence integer not null check (journal_sequence > 0),
    definition_sha256 text not null,
    confirmation_manifest_sha256 text not null,
    code_version text not null
);

create table if not exists forward_slots (
    trial_id text primary key references trials (id),
    window_id text not null,
    position integer not null check (position > 0),
    admitted_at timestamptz not null,
    unique (window_id, position)
);

create index if not exists batches_by_campaign on batches (campaign_id);
create index if not exists trials_by_batch on trials (batch_id);
