import hashlib
import io
from pathlib import Path
import re
import urllib.error
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts.check_metrics_labels import check, labels, parsed


HEADER = ("create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
          "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio")
FIXTURE = Path(__file__).parent / "fixtures" / "binance_archives" / "metrics-BTCUSDT-metrics-2024-01-01.zip"


def stamps(day, kind):
    midnight = pd.Timestamp(day)
    complete = list(pd.date_range(midnight + pd.Timedelta(minutes=5 if kind == "end" else 0), periods=288, freq="5min"))
    if kind == "doubled":
        return [stamp for stamp in complete for _ in range(2)]
    if kind == "gaps":
        return complete[:100] + complete[112:]
    if kind == "shuffled":
        return [complete[index] for index in np.random.default_rng(0).permutation(288)]
    if kind == "boundless":
        return complete[14:]
    if kind == "stray":
        return complete + [midnight + pd.Timedelta(days=1, minutes=5)]
    if kind == "off_grid":
        return complete[:-1] + [midnight + pd.Timedelta(hours=23, minutes=57)]
    return complete


def payload(day, kind):
    rows = [f"{stamp:%Y-%m-%d %H:%M:%S},BTCUSDT,1,1,1,1,1,1" for stamp in stamps(day, kind)]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"BTCUSDT-metrics-{day}.csv", HEADER + "\n" + "\n".join(rows) + "\n")
    return buffer.getvalue()


def site(layouts, failures=None, extra_names=()):
    """layouts maps each archived day to its label layout; failures maps a day to the error its download raises."""
    requests = []

    def get(url, timeout):
        requests.append(url)
        if "list-type=2" in url:
            keys = "".join(f"<Contents><Key>data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{day}.zip{suffix}</Key></Contents>"
                           for day in [*sorted(layouts), *extra_names] for suffix in ("", ".CHECKSUM"))
            return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{keys}<IsTruncated>false</IsTruncated></ListBucketResult>'.encode()
        day = url.split("metrics-")[-1][:10]
        if day in (failures or {}):
            raise failures[day]
        if day not in layouts:
            raise urllib.error.HTTPError(url, 404, "missing", None, None)
        content = payload(day, layouts[day])
        return (hashlib.sha256(content).hexdigest() + "  file.zip").encode() if url.endswith(".CHECKSUM") else content
    return get, requests


def days(start, kinds):
    return {f"{day:%Y-%m-%d}": kind for day, kind in zip(pd.date_range(start, periods=len(kinds)), kinds)}


def test_the_real_2024_file_labels_period_starts_from_midnight_to_2355():
    frame = labels(FIXTURE.read_bytes())
    assert frame.columns.tolist() == ["create_time", "symbol"]
    assert (frame.create_time.iloc[0], frame.create_time.iloc[-1], len(frame)) == ("2024-01-01 00:00:00", "2024-01-01 23:55:00", 288)
    read = parsed("BTCUSDT", "2024-01-01", frame)
    assert (read.convention, read.quality) == ("start", {"file_missing": False, "rows": 288, "missing_slots": 0, "duplicates": 0,
                                                         "conflicts": 0, "off_grid": 0})


def test_every_file_is_read_and_each_layout_is_counted_with_its_quality():
    layouts = days("2024-01-01", ["start", "end", "doubled", "gaps", "shuffled", "boundless", "start"])
    get, requests = site(layouts)
    report = "\n".join(check("BTCUSDT", get))
    assert all(any(f"metrics-{day}.zip" in url for url in requests) for day in layouts)
    assert re.search(r"^2024-01 +7 +0 +5 start, 1 end, 1 start from a neighbour +26 +288 +1$", report, re.MULTILINE)
    assert "Conventions by own labels: 5 start, 1 end. Without a midnight label: 1 from the nearest regular file, 0 by default" in report
    assert "Irregular days, without a midnight label: 1; 2024-01-06 read as start from a neighbour (01:10 .. 23:55, 274 rows)." in report
    assert "Files out of time order, sorted by the reader: 1: 2024-01-05." in report
    assert "Files with missing slots: 2, 26 slots in all. Files with repeated labels: 1, 288 rows dropped" in report
    assert "Files absent from the archive, each read as a day of 288 missing slots: 0." in report
    assert "Files with rows off the five-minute grid, each row dropped as a missing slot: 0." in report
    assert report.endswith("The reader handles every file: 7 of 7 read, each observation at its period end.")


def test_rows_off_the_five_minute_grid_are_counted_as_dropped_and_their_files_still_read():
    get, _ = site(days("2024-01-01", ["start", "off_grid", "start", "off_grid"]))
    report = "\n".join(check("BTCUSDT", get))
    assert re.search(r"^2024-01 +4 +0 +4 start +2 +0 +0$", report, re.MULTILINE)
    assert "Files with rows off the five-minute grid, each row dropped as a missing slot: 2: 2024-01-02 (1), 2024-01-04 (1)." in report
    assert report.endswith("The reader handles every file: 4 of 4 read, each observation at its period end.")


def test_files_the_reader_rejects_are_named_with_their_reasons():
    get, _ = site(days("2024-01-01", ["start", "stray", "start"]))
    report = "\n".join(check("BTCUSDT", get))
    assert "The reader REJECTS 1 of 3 files: 2024-01-02: Metrics labels must lie within their file's day." in report
    assert re.search(r"^2024-01 +2 +0 +2 start +0 +0 +0$", report, re.MULTILINE)


def test_days_missing_from_the_archive_read_as_missing_slots_like_the_reader_reads_a_404():
    absent = ("2024-01-31", "2024-02-02", *[f"{day:%Y-%m-%d}" for day in pd.date_range("2024-02-04", "2024-03-31")])
    layouts = {day: "start" for day in map("{:%Y-%m-%d}".format, pd.date_range("2024-01-30", "2024-04-01")) if day not in absent}
    get, requests = site(layouts)
    report = "\n".join(check("BTCUSDT", get))
    assert any("metrics-2024-02-02.zip" in url for url in requests)
    assert re.search(r"^2024-01 +1 +1 +1 start +0 +0 +0$", report, re.MULTILINE)
    assert re.search(r"^2024-02 +2 +27 +2 start +0 +0 +0$", report, re.MULTILINE)
    assert re.search(r"^2024-03 +0 +31 +0 +0 +0$", report, re.MULTILINE)
    assert ("Files absent from the archive, each read as a day of 288 missing slots: 59: 2024-01-31, 2024-02-02, "
            "2024-02-04 .. 2024-03-31 (57).") in report
    assert report.endswith("The reader handles every file: 4 of 4 read and 59 absent days read as missing slots, "
                           "each observation at its period end.")


def test_listed_names_that_are_not_dates_are_ignored_like_the_reader_never_requests_them():
    get, requests = site(days("2024-01-01", ["start", "start"]), extra_names=["1993"])
    report = "\n".join(check("BTCUSDT", get))
    assert report.startswith("BTCUSDT metrics archives: 2 daily files, 2024-01-01 .. 2024-01-02.")
    assert not any("metrics-1993" in url for url in requests)


@pytest.mark.parametrize("error", [urllib.error.HTTPError("url", 500, "error", None, None), TimeoutError("timed out")])
def test_a_failed_download_stops_the_check_instead_of_counting_a_missing_day(error):
    get, _ = site(days("2024-01-01", ["start", "start", "start"]), failures={"2024-01-02": error})
    with pytest.raises(type(error)):
        check("BTCUSDT", get)


def test_an_empty_listing_says_so():
    get, _ = site({})
    assert check("BTCUSDT", get) == ["No metrics archives listed for BTCUSDT."]
