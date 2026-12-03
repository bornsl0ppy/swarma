-- Portable subset: the local SQLite store runs this file too.
-- The data windows this ledger database serves, each with the hash of its frozen definition, written by the owner
-- (python -m swarms.trading.loop.owner bind). A runner claims the database only for a window it lists with that hash,
-- and once it lists any window it takes no declaration for another, so no window's trials land in another's database.

create table if not exists database_windows (
    window_id text primary key,
    definition_sha256 text not null,
    bound_at timestamptz not null
);
