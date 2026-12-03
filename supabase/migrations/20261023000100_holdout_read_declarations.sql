-- A holdout read's row is its declaration (5.1 of the phase 9 brief): the window, its journal line's sequence number
-- and the execution identity it will run under. Its outcome goes to holdout_read_results, so the never-written result
-- columns go. The trial ledger's migration lists the new shape for ledgers created from now on; this one changes the
-- ledgers created before it, whose holdout_reads table is still empty. The local SQLite store never runs it.
alter table holdout_reads drop column if exists passed;
alter table holdout_reads drop column if exists checks;
alter table holdout_reads drop column if exists recorded_at;
alter table holdout_reads add column if not exists window_id text not null;
alter table holdout_reads add column if not exists journal_sequence integer not null check (journal_sequence > 0);
alter table holdout_reads add column if not exists definition_sha256 text not null;
alter table holdout_reads add column if not exists confirmation_manifest_sha256 text not null;
alter table holdout_reads add column if not exists code_version text not null;
