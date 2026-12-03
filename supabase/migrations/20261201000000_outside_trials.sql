-- Outside trials (protocol section 7, 2026-12-01): runs made outside the campaign loop on a window's data, such as the
-- live-timing replay or a study on a window's snapshot. Each belongs to no batch and counts toward every trial count its
-- period overlaps, like a run; the owner records its result once. The first migration lists the kind and the table for
-- ledgers created from now on; this one widens the ledgers created before it.
alter table trials drop constraint if exists trials_kind_check;
alter table trials add constraint trials_kind_check check (kind in ('run', 'rescore', 'legacy', 'outside'));
alter table trials drop constraint if exists trials_check;
alter table trials add constraint trials_check check ((kind in ('legacy', 'outside')) = (batch_id is null));

create table if not exists outside_results (
    trial_id text primary key references trials (id),
    analysis text not null,
    status text not null check (status in ('completed', 'failed')),
    record jsonb not null,
    recorded_at timestamptz not null
);

-- As for the ledger's other tables: no policies, so grants alone decide what the other roles see, and none has any.
alter table outside_results enable row level security;
