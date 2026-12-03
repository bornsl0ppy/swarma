-- Portable subset: the local SQLite store runs this file too.
-- The seam between the loop and the operator, all append-only: the building blocks the planner proposed with the
-- operator's dispositions, the window's pause and resume events, each campaign's closing narrative, and the outbox of
-- operator messages the bot delivers. Each message is written in the transaction of the change it reports.

create table if not exists block_proposals (
    batch_id text primary key references batches (id),
    proposal jsonb not null,
    proposed_at timestamptz not null
);

create table if not exists proposal_dispositions (
    batch_id text primary key references block_proposals (batch_id),
    decision text not null check (decision in ('approved', 'declined')),
    code_version text,
    recorded_at timestamptz not null,
    check ((decision = 'approved') = (code_version is not null))
);

create table if not exists window_pauses (
    window_id text not null,
    sequence integer not null check (sequence > 0),
    kind text not null check (kind in ('operator', 'review', 'failures')),
    event text not null check (event in ('pause', 'resume')),
    detail jsonb,
    recorded_at timestamptz not null,
    primary key (window_id, sequence)
);

create table if not exists campaign_narratives (
    campaign_id text primary key references campaign_ends (campaign_id),
    attempt_id text unique references call_outcomes (attempt_id),
    narrative text,
    recorded_at timestamptz not null,
    check ((attempt_id is null) = (narrative is null))
);

create table if not exists operator_messages (
    id integer primary key check (id > 0),
    window_id text not null,
    kind text not null check (kind in ('campaign_declared', 'campaign_ended', 'candidate_queued', 'window_stopped',
                                       'paused', 'reseed', 'usage_wait', 'journal', 'call_failures', 'stopped')),
    payload jsonb not null,
    created_at timestamptz not null
);

create table if not exists operator_message_deliveries (
    message_id integer primary key references operator_messages (id),
    delivered_at timestamptz not null
);

create index if not exists candidates_by_window on candidates (window_id);
create index if not exists operator_messages_by_window on operator_messages (window_id, kind);
