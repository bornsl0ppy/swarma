-- Run by schwarma_owner after the ledger migrations. The runner reads and appends the ledger, the loop's records and
-- the operator seam, and learns only how many forward slot positions a window has used, through forward_slots_used; it
-- never touches a holdout read, a forward slot row or confirmation's outbox, and only reads the proposal dispositions
-- the operator records, the windows the operator binds the database to, and the deliveries of its own outbox, which
-- only the bot records. The operator bot logs in as its own role: it reads what /status, /batches, /resume and both
-- outboxes need, the trial and call counts only through window_status_counts, and appends only deliveries and pause
-- events; no trial, run summary, call record, candidate or holdout read. The confirmation role reads the candidates the
-- loop hands off with their trials and summaries, appends the holdout reads, their start markers and results, the
-- forward slots and its own outbox, and reads the recovery events and window closures only the owner writes and the
-- deliveries of its outbox.
revoke all on campaigns, batches, trials, run_summaries, holdout_reads, holdout_read_starts, holdout_read_results,
    holdout_read_recoveries, window_closures, forward_slots, call_attempts, call_outcomes, batch_reviews,
    campaign_ends, candidates, block_proposals, proposal_dispositions, window_pauses, campaign_narratives,
    operator_messages, operator_message_deliveries, confirmation_messages, confirmation_message_deliveries,
    trial_starts, reference_starts, database_windows, outside_results from schwarma_runner, schwarma_confirmation,
    schwarma_bot;
grant select, insert on campaigns, batches, trials, run_summaries, call_attempts, call_outcomes, batch_reviews,
    campaign_ends, candidates, block_proposals, window_pauses, campaign_narratives, operator_messages, trial_starts,
    reference_starts to schwarma_runner;
grant select on proposal_dispositions, database_windows, operator_message_deliveries to schwarma_runner;
grant select on campaigns, batches, batch_reviews, block_proposals, proposal_dispositions, window_pauses,
    operator_messages, operator_message_deliveries, confirmation_messages, confirmation_message_deliveries
    to schwarma_bot;
grant insert on window_pauses, operator_message_deliveries, confirmation_message_deliveries to schwarma_bot;
grant select on candidates, trials, run_summaries, database_windows, holdout_read_recoveries, window_closures,
    confirmation_message_deliveries to schwarma_confirmation;
grant select, insert on holdout_reads, holdout_read_starts, holdout_read_results, forward_slots, confirmation_messages
    to schwarma_confirmation;
revoke all on function forward_slots_used(text) from public, schwarma_runner, schwarma_confirmation, schwarma_bot;
grant execute on function forward_slots_used(text) to schwarma_runner, schwarma_bot;
revoke all on function window_status_counts(text, text) from public, schwarma_runner, schwarma_confirmation,
    schwarma_bot;
grant execute on function window_status_counts(text, text) to schwarma_runner, schwarma_bot;
