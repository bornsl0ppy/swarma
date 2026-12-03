create function reject_legacy_run_writes() returns trigger
    language plpgsql
    set search_path = ''
as $$
begin
    raise exception 'runs is frozen legacy history; new research writes the trial ledger';
end;
$$;

create trigger runs_frozen
    before insert or update or delete or truncate on runs
    for each statement execute function reject_legacy_run_writes();

comment on table runs is 'Frozen legacy runs: 654 June daemon and 200 Codex campaign runs, each a legacy trial.';
