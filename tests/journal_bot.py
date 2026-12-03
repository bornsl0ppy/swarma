"""The operator bot's part in tests that run batches.

The store hands a batch's trials out to run only once the bot has recorded the batch's journal line as delivered (D16),
so a store that runs batches in a test waits with a sleep that plays a bot whose Telegram takes every line at once.
"""
from swarms.trading.store import Store


def journal_bot(open_bot):
    """A sleep for a store's journal wait: each call records every waiting journal line as delivered, through a
    connection of the bot's own that `open_bot` opens."""
    def deliver(seconds):
        bot = open_bot()
        try:
            for message in bot.operator_messages(undelivered=True):
                if message.kind == "journal":
                    bot.record_delivery("operator", message.id)
        finally:
            bot.close()

    return deliver


def local_with_bot(path, store=Store):
    """A local ledger whose journal waits a bot answers."""
    return store.local(path, sleep=journal_bot(lambda: Store.local(path)))


def runner_with_bot(ledger, store=Store):
    """A Postgres ledger's runner role, whose journal waits the bot role answers."""
    return store.postgres(ledger.runner, sleep=journal_bot(lambda: Store.postgres(ledger.bot)))
