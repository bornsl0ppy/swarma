-- As for the ledger's first tables: no policies, so grants alone decide what the runner and confirmation roles see.
alter table call_attempts enable row level security;
alter table call_outcomes enable row level security;
alter table batch_reviews enable row level security;
alter table campaign_ends enable row level security;
alter table candidates enable row level security;
