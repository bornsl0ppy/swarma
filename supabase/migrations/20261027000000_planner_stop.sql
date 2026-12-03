-- A planner may end its campaign before the batch limit (planner stop, D28). The loop migration lists the reason
-- for ledgers created from now on; this one widens the ledgers created before it.
alter table campaign_ends drop constraint if exists campaign_ends_reason_check;
alter table campaign_ends add constraint campaign_ends_reason_check
    check (reason in ('batch_limit', 'budget', 'trial_cap', 'workflow_failure', 'planner_stop'));
