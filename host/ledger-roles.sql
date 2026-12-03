-- Run by the postgres superuser on our own cluster. Peer authentication through pg_ident.conf logs each service user
-- in as its role, so no role has a password.
do $$
declare
    role_name text;
begin
    foreach role_name in array array['schwarma_owner', 'schwarma_runner', 'schwarma_confirmation', 'schwarma_bot'] loop
        if not exists (select from pg_roles where rolname = role_name) then
            execute format('create role %I', role_name);
        end if;
    end loop;
end
$$;

alter role schwarma_owner login;
-- Row-level security without policies hides every row from roles other than the table owner, so grants alone decide
-- what these three roles see.
alter role schwarma_runner login bypassrls;
alter role schwarma_confirmation login bypassrls;
alter role schwarma_bot login bypassrls;
