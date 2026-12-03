
from swarms.trading.blocks import registry
from swarms.trading.execution import MarketData
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.references import reference_returns
from swarms.trading.strategy_inputs import prepare_inputs


class CampaignData:
    """An exploration snapshot opened for one campaign's span and input sets.

    It keeps the contracts eligible anywhere in the span, delisted ones included, and the named market context
    coins. Source panels are built on first use and kept per timeframe, and so is each prepared market's validated
    replay index, built by its first run; reference portfolios are kept per span.
    """

    def __init__(self, exploration: ExplorationData, *, start, end, input_sets):
        if "P" not in input_sets or not set(input_sets) <= {"P", "F", "X"}:
            raise ValueError("A campaign reads prices and optionally funding and positioning inputs")
        self.settings = exploration.settings
        eligibility = exploration.table("eligibility", start=start, end=end)
        self.eligible_symbols = frozenset(eligibility.loc[eligibility.eligible, "symbol"])
        self.symbols = self.eligible_symbols | set(registry()["coin"].parameters["symbol"].grid)

        def read(name):
            return exploration.table(name, start=start, end=end, symbols=self.symbols)

        self.market = MarketData(klines=read("klines"), mark_prices=read("mark_prices"), funding=read("funding"),
                                 eligibility=eligibility[eligibility.symbol.isin(self.symbols)].reset_index(drop=True),
                                 metadata=exploration.manifest.definition.execution_metadata(),
                                 lifecycle_bars=read("lifecycle_bars"))
        self._premium = read("premium_index") if "F" in input_sets else None
        self._metrics = read("metrics") if "X" in input_sets else None
        self._prepared, self._references = {}, {}

    def strategy_inputs(self, timeframe_hours):
        if timeframe_hours not in self._prepared:
            self._prepared[timeframe_hours] = prepare_inputs(self.market, timeframe_hours=timeframe_hours, settings=self.settings,
                                                             premium=self._premium, metrics=self._metrics)
        return self._prepared[timeframe_hours]

    def references(self, *, start, end):
        if (start, end) not in self._references:
            self._references[start, end] = reference_returns(self.market, start=start, end=end, settings=self.settings)
        return self._references[start, end]
