-- As for the ledger's other tables: no policies, so grants alone decide what the runner and confirmation roles see.
alter table block_proposals enable row level security;
alter table proposal_dispositions enable row level security;
alter table window_pauses enable row level security;
alter table campaign_narratives enable row level security;
alter table operator_messages enable row level security;
alter table operator_message_deliveries enable row level security;
