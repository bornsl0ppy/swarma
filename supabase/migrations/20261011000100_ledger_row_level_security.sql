-- No policies: Supabase's API roles see nothing. On our cluster the owner owns the tables and the runner and
-- confirmation roles bypass row-level security, so grants alone decide what they see.
alter table campaigns enable row level security;
alter table batches enable row level security;
alter table trials enable row level security;
alter table run_summaries enable row level security;
alter table holdout_reads enable row level security;
alter table forward_slots enable row level security;
