-- Portable subset: the local SQLite store runs this file too.
-- The loop's records, all append-only: every model call before and after it is made, each batch's review, each
-- campaign's end with its verdict, and the candidates handed to confirmation.

create table if not exists call_attempts (
    id text primary key,
    window_id text not null,
    campaign_number integer not null check (campaign_number > 0),
    batch_sequence integer not null check (batch_sequence >= 0),
    step text not null check (step in ('drafting', 'planning', 'review', 'narrative')),
    attempt integer not null check (attempt > 0),
    role text not null,
    provider text not null,
    model text not null,
    knowledge_cutoff date not null,
    code_version text not null,
    roles_sha256 text not null,
    prompt_sha256 text not null,
    schema_sha256 text not null,
    prompt_bytes integer not null check (prompt_bytes >= 0),
    output_bound integer not null check (output_bound > 0),
    asked_at timestamptz not null,
    unique (window_id, campaign_number, batch_sequence, step, attempt)
);

create table if not exists call_outcomes (
    attempt_id text primary key references call_attempts (id),
    outcome text not null
        check (outcome in ('answered', 'invalid', 'usage_limit', 'broken_credentials', 'call_failure', 'lost')),
    response text,
    answer jsonb,
    error text,
    usage jsonb,
    tokens integer check (tokens >= 0),
    reset_at timestamptz,
    papers jsonb,
    recorded_at timestamptz not null,
    check ((outcome = 'answered') = (answer is not null)),
    check ((outcome in ('answered', 'invalid')) = (response is not null)),
    check ((outcome = 'usage_limit') = (reset_at is not null))
);

create table if not exists batch_reviews (
    batch_id text primary key references batches (id),
    attempt_id text not null unique references call_outcomes (attempt_id),
    review jsonb not null,
    recorded_at timestamptz not null
);

create table if not exists campaign_ends (
    campaign_id text primary key references campaigns (id),
    reason text not null check (reason in ('batch_limit', 'budget', 'trial_cap', 'workflow_failure', 'planner_stop')),
    trials integer not null check (trials >= 0),
    trial_count integer not null check (trial_count >= trials),
    verdict jsonb,
    ended_at timestamptz not null,
    check ((trials = 0) = (verdict is null))
);

create table if not exists candidates (
    trial_id text primary key references trials (id),
    window_id text not null,
    campaign_id text not null references campaign_ends (campaign_id),
    campaign_number integer not null check (campaign_number > 0),
    hypothesis_id text not null,
    rank integer not null check (rank > 0),
    frozen_at timestamptz not null,
    code_version text not null,
    manifest_sha256 text not null,
    roles_sha256 text not null,
    exposures jsonb not null,
    alpha jsonb not null,
    dsr double precision not null,
    pbo double precision not null check (pbo >= 0 and pbo <= 1),
    trial_count integer not null check (trial_count > 0),
    unique (campaign_id, rank),
    unique (campaign_id, hypothesis_id)
);

create index if not exists call_attempts_by_campaign on call_attempts (window_id, campaign_number);
