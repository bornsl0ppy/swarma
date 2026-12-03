-- The numbers the operator's /status shows, for the bot's role, which reads no trial, summary or call record: the
-- window's cap trials (its exploration campaigns' but the phase 7 dry run's), a campaign's trial count (frozen at its
-- end, else its ordinary family's live count), whether it ended, and the reset of a usage limit the window's latest
-- call met. The function runs with its owner's rights; host/ledger-grants.sql lets the runner and the bot call it.
create or replace function window_status_counts(window_id text, campaign_id text)
    returns table (cap_trials bigint, trial_count bigint, ended boolean, reset_at timestamptz)
    language sql
    stable
    security definer
    set search_path = ''
as $$
    select
        (select count(*) from public.trials
         join public.batches on batches.id = trials.batch_id
         join public.campaigns on campaigns.id = batches.campaign_id
         where campaigns.window_id = window_status_counts.window_id and campaigns.kind = 'exploration'
           and (campaigns.declaration ->> 'purpose') is distinct from 'phase 7 dry run'),
        coalesce((select campaign_ends.trial_count::bigint from public.campaign_ends
                  where campaign_ends.campaign_id = window_status_counts.campaign_id),
                 (select count(*) from public.trials
                  join public.campaigns target on target.id = window_status_counts.campaign_id
                  where (trials.period_start is null or trials.period_start < target.search_end)
                    and trials.period_end > target.search_start)),
        exists (select 1 from public.campaign_ends where campaign_ends.campaign_id = window_status_counts.campaign_id),
        (select call_outcomes.reset_at from public.call_attempts
         left join public.call_outcomes on call_outcomes.attempt_id = call_attempts.id
         where call_attempts.window_id = window_status_counts.window_id
         order by call_attempts.asked_at desc limit 1)
$$;

revoke all on function window_status_counts(text, text) from public;
