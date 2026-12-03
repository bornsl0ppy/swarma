-- As for the ledger's other tables: no policies, so grants alone decide what the runner, bot and confirmation
-- roles see.
alter table trial_starts enable row level security;
alter table reference_starts enable row level security;
alter table database_windows enable row level security;
