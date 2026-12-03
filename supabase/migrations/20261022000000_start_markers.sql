-- Portable subset: the local SQLite store runs this file too.
-- Start markers, written before work a crash could otherwise repeat on every start: each execution of a trial, and
-- each computation of a drafted campaign's reference portfolios before the campaign is declared. A start that the
-- work's own record never followed was interrupted, and after a few the loop records the work as failed (5.6 step 8).

create table if not exists trial_starts (
    trial_id text not null references trials (id),
    start integer not null check (start > 0),
    started_at timestamptz not null,
    primary key (trial_id, start)
);

create table if not exists reference_starts (
    window_id text not null,
    campaign_number integer not null check (campaign_number > 0),
    start integer not null check (start > 0),
    started_at timestamptz not null,
    primary key (window_id, campaign_number, start)
);
