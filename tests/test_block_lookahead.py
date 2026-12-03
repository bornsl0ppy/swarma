import numpy as np
import pytest

from swarms.trading.blocks import Block, registry


def probe(name, evaluate, shape="per_coin"):
    return Block(name=name, category="transform", shape=shape, inputs={"x": "float"}, parameters={}, output_type="float",
                 input_sets=frozenset(), warmup=lambda params, timeframe: 0, evaluate=evaluate, references=(),
                 known_exposure=())


@pytest.mark.parametrize("block", registry().values(), ids=lambda block: block.name)
def test_every_registered_block_passes_the_lookahead_checks(block):
    from swarms.trading.block_lookahead import lookahead_failure

    assert lookahead_failure(block) is None


@pytest.mark.parametrize("block,reason", [
    (probe("next_bar", lambda inputs, params, eligible, hours: inputs["x"].shift(-1)), "different"),
    (probe("centered", lambda inputs, params, eligible, hours: inputs["x"].rolling(5, center=True).mean()), "different"),
    (probe("ranked_later", lambda inputs, params, eligible, hours: inputs["x"].shift(-3).rank(axis=1, pct=True),
           shape="cross_sectional"), "different"),
    (probe("demeaned_whole_sample", lambda inputs, params, eligible, hours: inputs["x"] - inputs["x"].mean()), "different"),
    (probe("never", lambda inputs, params, eligible, hours: inputs["x"] * np.nan), "no value"),
    (probe("one_coin", lambda inputs, params, eligible, hours: inputs["x"][["BTCUSDT"]].reindex(columns=inputs["x"].columns)),
     "no value"),
], ids=lambda value: value.name if isinstance(value, Block) else None)
def test_a_block_that_reads_later_bars_or_leaves_a_coin_without_values_fails(block, reason):
    from swarms.trading.block_lookahead import lookahead_failure

    assert reason in lookahead_failure(block)


def test_the_check_reports_the_registry_and_each_named_modules_blocks_as_json(capsys, monkeypatch):
    import json
    from swarms.trading import block_lookahead
    from swarms.trading.block_features import building_blocks

    monkeypatch.setattr(block_lookahead, "lookahead_failure", lambda block: "reads later bars" if block.name == "rsi" else None)
    block_lookahead.main(["swarms.trading.block_features"])
    report = json.loads(capsys.readouterr().out)
    assert report["registry"] == sorted(registry())
    assert report["modules"] == {"swarms.trading.block_features": {
        block.name: "reads later bars" if block.name == "rsi" else None for block in building_blocks()}}
