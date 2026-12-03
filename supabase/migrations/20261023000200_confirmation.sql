-- Portable subset: the local SQLite store runs this file too.
-- Confirmation's records, all append-only (5.1 and 5.5 of the phase 9 brief). A read is declared in holdout_reads;
-- each attempt at it leaves a start marker, which the breaker counts; its terminal result is recorded once, with the
-- numbers its checks returned, the digest of its sealed payload and where it was routed. Recovery events and window
-- closures are written only by the owner. Confirmation writes its own outbox, numbered apart from the operator's, and
-- the bot records each delivery.

create unique index if not exists holdout_reads_by_journal_sequence on holdout_reads (window_id, journal_sequence);

create table if not exists holdout_read_starts (
    trial_id text not null references holdout_reads (trial_id),
    attempt integer not null check (attempt > 0),
    started_at timestamptz not null,
    code_version text not null,
    primary key (trial_id, attempt)
);

create table if not exists holdout_read_results (
    trial_id text primary key references holdout_reads (trial_id),
    outcome text not null check (outcome in ('passed', 'failed', 'failed_data', 'lost_in_restore', 'expired_at_roll')),
    checks jsonb not null,
    payload_sha256 text,
    routing text check (routing in ('slot', 'overflow', 'near_copy')),
    slot_position integer check (slot_position > 0),
    near_copy_of text references forward_slots (trial_id),
    recorded_at timestamptz not null,
    check ((outcome = 'passed') = (payload_sha256 is not null and routing is not null)),
    check (payload_sha256 is null or outcome in ('passed', 'failed')),
    check (routing is null or outcome = 'passed' or (outcome = 'lost_in_restore' and routing = 'slot')),
    check (coalesce(routing = 'slot', false) = (slot_position is not null)),
    check (coalesce(routing = 'near_copy', false) = (near_copy_of is not null))
);

create table if not exists holdout_read_recoveries (
    trial_id text not null references holdout_reads (trial_id),
    sequence integer not null check (sequence > 0),
    repair_code_version text not null,
    attempts_before integer not null check (attempts_before >= 0),
    recorded_at timestamptz not null,
    primary key (trial_id, sequence)
);

create table if not exists window_closures (
    window_id text primary key,
    closed_at timestamptz not null
);

create table if not exists confirmation_messages (
    id integer primary key check (id > 0),
    window_id text not null,
    kind text not null check (kind in ('journal', 'read', 'read_failures', 'stopped')),
    payload jsonb not null,
    created_at timestamptz not null
);

create table if not exists confirmation_message_deliveries (
    message_id integer primary key references confirmation_messages (id),
    delivered_at timestamptz not null
);

create index if not exists confirmation_messages_by_window on confirmation_messages (window_id, kind);
