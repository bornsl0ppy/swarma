from datetime import timedelta

import pandas as pd

from swarms.trading.snapshots import _Snapshot, _public_definition


class ConfirmationData(_Snapshot):
    def __init__(self, root, *, expected_sha256, source_root, data_code_override=None):
        super().__init__(root, expected_sha256=expected_sha256, source_root=source_root, stage="confirmation",
                         data_code_override=data_code_override)

    def holdout(self, name):
        window = self.manifest.definition
        return self._table(name, start=window.holdout_start, end=window.cutoff)

    def forward(self, name, *, end):
        window = self.manifest.definition
        end = self._read_end(end)
        if end <= window.cutoff:
            raise ValueError("Forward reads must end after the window cutoff")
        return self._table(name, start=window.cutoff, end=end)

    def history(self, name, *, exploration, end):
        window = self.manifest.definition
        end = self._read_end(end)
        if end <= window.holdout_start:
            raise ValueError("Confirmation history must end after holdout starts")
        if exploration.manifest.stage != "exploration" or exploration.manifest.definition != _public_definition(window):
            raise ValueError("Warmup requires the matching frozen exploration snapshot")
        from swarms.trading.snapshots import TABLE_CLOCK
        return pd.concat([exploration.table(name), self._table(name, start=window.search_start, end=end)], ignore_index=True).sort_values(
            [TABLE_CLOCK[name], "symbol"]).reset_index(drop=True)

    def prepare(self, *, timeframe_hours, exploration, end):
        return self._prepare(lambda name: self.history(name, exploration=exploration, end=end), timeframe_hours)

    def _read_end(self, value):
        end = pd.Timestamp(value)
        if pd.isna(end) or end.tzinfo is None or end.utcoffset() != timedelta(0):
            raise ValueError("Confirmation read bounds must use explicit UTC")
        if end > self.manifest.period_end:
            raise ValueError("Requested data falls outside snapshot coverage")
        return end
