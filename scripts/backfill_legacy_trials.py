import argparse

from swarms.trading.store import Store


def backfill(database_url):
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        runs = connection.execute('select id::text as id, "timestamp", symbol, timeframe, strategy_spec, params '
                                  'from runs order by "timestamp", id').fetchall()
    store = Store.postgres(database_url)
    try:
        return store.backfill_legacy(runs)
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description="Write every frozen legacy run into the trial ledger once.")
    parser.add_argument("--database-url", required=True)
    print(f"Backfilled {backfill(parser.parse_args().database_url)} legacy runs into the trial ledger")


if __name__ == "__main__":
    main()
