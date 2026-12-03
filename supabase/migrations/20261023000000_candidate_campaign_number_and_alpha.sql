-- A candidate row carries its campaign's number, so confirmation orders its queue without reading campaigns, and its
-- dated search-period daily alpha as the verdict computed it, keyed by ISO date, which selection, slot admission and
-- the simulator compare. The loop's migration lists both columns for ledgers created from now on; this one adds them
-- to the ledgers created before it, whose candidates table is still empty.
alter table candidates add column if not exists campaign_number integer not null check (campaign_number > 0);
alter table candidates add column if not exists alpha jsonb not null;
