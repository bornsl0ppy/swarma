-- Forward slot rows name the candidates that passed the holdout, so the runner reads only how many a window has used.
-- The function runs with its owner's rights; host/ledger-grants.sql lets the runner call it.
create or replace function forward_slots_used(window_id text) returns bigint
    language sql
    stable
    security definer
    set search_path = ''
as $$
    select count(*) from public.forward_slots where forward_slots.window_id = forward_slots_used.window_id
$$;

revoke all on function forward_slots_used(text) from public;
