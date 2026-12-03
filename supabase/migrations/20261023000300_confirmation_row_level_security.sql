-- As for the ledger's other tables: no policies, so grants alone decide what the runner, bot and confirmation
-- roles see.
alter table holdout_read_starts enable row level security;
alter table holdout_read_results enable row level security;
alter table holdout_read_recoveries enable row level security;
alter table window_closures enable row level security;
alter table confirmation_messages enable row level security;
alter table confirmation_message_deliveries enable row level security;
