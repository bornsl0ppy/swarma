import pandas as pd
import pytest

from swarms.trading.window_manifest import WindowDefinition
from tests.test_window_manifest import data_checkout, definition_data


@pytest.fixture(scope="module")
def fixture_snapshot(tmp_path_factory):
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.snapshots import write_snapshot
    from swarms.trading.universe import build_eligibility
    from tests.fixture_window import load_fixture_window

    root = data_checkout(tmp_path_factory.mktemp("campaign"))
    window = load_fixture_window()
    template = definition_data()["symbol_map"][0]
    records = [template | {"symbol": symbol, "instrument_id": symbol.lower(), "base_asset": symbol[:-4],
                           "listed_at": info["listed_at"], "delisted_at": info["delisted_at"],
                           "settlement_price": info.get("settlement_price"), "settlement_source": info.get("settlement_source")}
               for symbol, info in window.metadata["symbols"].items()]
    definition = WindowDefinition.model_validate(definition_data() | {
        "search_start": "2024-01-01T00:00:00Z", "holdout_start": "2024-04-01T00:00:00Z", "cutoff": "2025-04-01T00:00:00Z",
        "symbol_map": records, "input_starts": []})
    tables = {name: window.tables[name] for name in ("klines", "mark_prices", "funding", "premium_index", "metrics")}
    tables["eligibility"] = build_eligibility(tables["klines"], definition.symbol_map, start="2024-01-01T00:00:00Z",
                                              end="2024-03-31T00:00:00Z", settings=definition.settings)
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]
    manifest = write_snapshot(root / "search", definition, tables, stage="exploration")
    return ExplorationData(root / "search", expected_sha256=manifest.sha256, source_root=root), window


SPAN = dict(start=pd.Timestamp("2024-01-01T00:00Z"), end=pd.Timestamp("2024-03-31T00:00Z"))
SCORED = dict(start=pd.Timestamp("2024-02-05T00:00Z"), end=pd.Timestamp("2024-02-19T00:00Z"))


def momentum(timeframe, input_sets=("P",)):
    return {"timeframe_hours": timeframe, "input_sets": list(input_sets),
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": 24}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}},
                      {"id": "up", "block": "gt", "inputs": {"x": "rank"}, "params": {"threshold": .8}},
                      {"id": "down", "block": "lt", "inputs": {"x": "rank"}, "params": {"threshold": .2}}],
            "long": "up", "short": "down", "exits": [{"kind": "horizon", "hours": 48}]}


@pytest.mark.parametrize("timeframe", [1, 4, 24])
def test_campaign_runs_equal_runs_on_the_whole_snapshot(fixture_snapshot, timeframe):
    from swarms.trading.campaign_data import CampaignData
    from swarms.trading.strategy import run_strategy

    exploration, window = fixture_snapshot
    whole_market, whole_inputs, whole_eligible = exploration.prepare(timeframe_hours=timeframe)
    expected = run_strategy(whole_market, momentum(timeframe), whole_inputs, whole_eligible, settings=exploration.settings, **SCORED)
    campaign = CampaignData(exploration, input_sets=("P",), **SPAN)
    market, inputs, eligible = campaign.strategy_inputs(timeframe)
    result = run_strategy(market, momentum(timeframe), inputs, eligible, settings=exploration.settings, **SCORED)
    assert result.trades and result.to_json() == expected.to_json()
    assert campaign.strategy_inputs(timeframe)[1] is inputs


def test_campaign_references_equal_references_on_the_whole_snapshot_and_are_computed_once(fixture_snapshot):
    from swarms.trading.campaign_data import CampaignData
    from swarms.trading.references import reference_returns

    exploration, _ = fixture_snapshot
    campaign = CampaignData(exploration, input_sets=("P",), **SPAN)
    hourly = exploration.prepare(timeframe_hours=1)[0]
    pd.testing.assert_frame_equal(campaign.references(**SCORED),
                                  reference_returns(hourly, settings=exploration.settings, **SCORED), check_exact=True)
    assert campaign.references(**SCORED) is campaign.references(**SCORED)


def test_campaigns_keep_delisted_contracts_and_drop_never_eligible_ones(fixture_snapshot):
    from swarms.trading.campaign_data import CampaignData

    exploration, window = fixture_snapshot
    campaign = CampaignData(exploration, input_sets=("P",), **SPAN)
    traded = set(campaign.market.klines.symbol)
    assert window.metadata["cases"]["delisted"] in traded
    assert window.metadata["cases"]["illiquid"] not in traded
    assert traded == set(campaign.market.eligibility.loc[campaign.market.eligibility.eligible, "symbol"])


@pytest.mark.parametrize("input_sets,read", [(("P",), set()), (("P", "F"), {"premium_index"}), (("P", "X"), {"metrics"}),
                                              (("P", "F", "X"), {"premium_index", "metrics"})])
def test_campaigns_read_only_the_tables_their_input_sets_use(fixture_snapshot, monkeypatch, input_sets, read):
    from swarms.trading.campaign_data import CampaignData
    from swarms.trading.exploration_data import ExplorationData

    exploration, _ = fixture_snapshot
    tables = []
    original = ExplorationData.table
    monkeypatch.setattr(ExplorationData, "table", lambda self, name, **bounds: tables.append(name) or original(self, name, **bounds))
    campaign = CampaignData(exploration, input_sets=input_sets, **SPAN)
    assert set(tables) == {"eligibility", "klines", "mark_prices", "funding", "lifecycle_bars"} | read
    assert ("open_interest" in campaign.strategy_inputs(4)[1]) == ("X" in input_sets)


@pytest.mark.parametrize("input_sets", [(), ("F",), ("P", "Y")])
def test_campaigns_declare_prices_and_known_input_sets(fixture_snapshot, input_sets):
    from swarms.trading.campaign_data import CampaignData

    with pytest.raises(ValueError, match="campaign"):
        CampaignData(fixture_snapshot[0], input_sets=input_sets, **SPAN)


@pytest.mark.parametrize("symbols", [None, {"SYN003USDT", "SYN037USDT", "MISSINGUSDT"}, set()])
@pytest.mark.parametrize("bounds", [("2024-01-01T00:00Z", "2024-03-31T00:00Z"), ("2024-02-10T07:00Z", "2024-02-12T13:00Z"),
                                    ("2024-03-30T00:00Z", "2024-03-31T00:00Z")])
def test_filtered_snapshot_reads_equal_a_full_read(fixture_snapshot, symbols, bounds):
    from tests.reference_implementations import table_by_full_read

    exploration, _ = fixture_snapshot
    start, end = map(pd.Timestamp, bounds)
    for name in ("klines", "mark_prices", "funding", "metrics", "premium_index", "eligibility", "lifecycle_bars"):
        pd.testing.assert_frame_equal(exploration.table(name, start=start, end=end, symbols=symbols),
                                      table_by_full_read(exploration, name, start=start, end=end, symbols=symbols),
                                      check_exact=True)
