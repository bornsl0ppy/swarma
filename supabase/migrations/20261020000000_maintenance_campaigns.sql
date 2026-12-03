-- A maintenance campaign re-scores a seeded sample of earlier trials to verify a new code version (D13). The first
-- migration lists the kind for ledgers created from now on; this one widens the ledgers created before it.
alter table campaigns drop constraint if exists campaigns_kind_check;
alter table campaigns add constraint campaigns_kind_check check (kind in ('exploration', 'literature', 'maintenance'));
