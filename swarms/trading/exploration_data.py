import pandas as pd

from swarms.trading.snapshots import _Snapshot


class ExplorationData(_Snapshot):
    def __init__(self, root, *, expected_sha256, source_root, data_code_override=None):
        super().__init__(root, expected_sha256=expected_sha256, source_root=source_root, stage="exploration",
                         data_code_override=data_code_override)

    def table(self, name, *, start=None, end=None, symbols=None):
        window = self.manifest.definition
        left = pd.Timestamp(window.search_start if start is None else start)
        right = pd.Timestamp(window.holdout_start if end is None else end)
        if left.tz is None or right.tz is None or not window.search_start <= left < right <= window.holdout_start:
            raise ValueError("Requested data falls outside the search period")
        return self._table(name, start=left, end=right, symbols=symbols)

    def prepare(self, *, timeframe_hours):
        return self._prepare(self.table, timeframe_hours)
