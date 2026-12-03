import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile

import pandas as pd

from swarms.trading.binance_archives import _METRIC_COLUMNS, _metric_file, _metric_observations, _missing_metric_file


LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?"
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/metrics"
MEANING = {"start": "labels 00:00 .. 23:55, create_time is the period start",
           "end": "labels 00:05 .. next 00:00, create_time is the period end"}


def http_get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def listed_days(symbol, get):
    params = {"list-type": "2", "prefix": f"data/futures/um/daily/metrics/{symbol}/"}
    days = []
    while True:
        page = ElementTree.fromstring(get(LISTING + urllib.parse.urlencode(params), timeout=30))
        for key in page.findall("{*}Contents/{*}Key"):
            name = key.text.rsplit("/", 1)[-1]
            if re.fullmatch(rf"{re.escape(symbol)}-metrics-\d{{4}}-\d{{2}}-\d{{2}}\.zip", name):
                days.append(name[len(f"{symbol}-metrics-"):-len(".zip")])
        if page.findtext("{*}IsTruncated") != "true":
            return sorted(days)
        params["continuation-token"] = page.findtext("{*}NextContinuationToken")


def labels(content):
    """An archive file's create_time and symbol columns; metric values are never read."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        name, = archive.namelist()
        return pd.read_csv(io.BytesIO(archive.read(name)), usecols=["create_time", "symbol"], dtype=str)


def parsed(symbol, day, frame):
    """The reader's parse of a file from its labels, with zero for every metric value."""
    rows = [[time, source, *["0"] * len(_METRIC_COLUMNS)] for time, source in zip(frame.create_time, frame.symbol)]
    return _metric_file(pd.DataFrame([["create_time", "symbol", *_METRIC_COLUMNS], *rows]), symbol, day)


def spans(days):
    """Consecutive file dates as ranges, each with its count when it spans more than a day."""
    runs = []
    for day in map(pd.Timestamp, days):
        if runs and day - runs[-1][1] == pd.Timedelta(days=1):
            runs[-1][1] = day
        else:
            runs.append([day, day])
    return ", ".join(f"{first:%Y-%m-%d}" if first == last else f"{first:%Y-%m-%d} .. {last:%Y-%m-%d} ({(last - first).days + 1})"
                     for first, last in runs)


def check(symbol, get=http_get):
    days = listed_days(symbol, get)
    if not days:
        return [f"No metrics archives listed for {symbol}."]

    def fetch(day):
        """A day's labels, or None when the archive lacks its file: the reader reads only a 404 as missing."""
        url = f"{ARCHIVE}/{symbol}/{symbol}-metrics-{day}.zip"
        try:
            content = get(url, timeout=60)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
        if get(url + ".CHECKSUM", timeout=60).split()[0].decode() != hashlib.sha256(content).hexdigest():
            raise ValueError(f"Archive checksum mismatch: {url}")
        return labels(content)

    span = [f"{day:%Y-%m-%d}" for day in pd.date_range(days[0], days[-1])]
    with ThreadPoolExecutor(4) as pool:
        frames = dict(zip(span, pool.map(fetch, span)))
    files, rejected = [], {}
    for day, frame in frames.items():
        try:
            files.append(_missing_metric_file(day) if frame is None else parsed(symbol, day, frame))
        except ValueError as error:
            rejected[day] = str(error)
    qualities = _metric_observations(files)[1] if files else []
    every = pd.DataFrame([{"day": f"{file.day:%Y-%m-%d}", **quality} for file, quality in zip(files, qualities)],
                         columns=["day", "convention", "convention_from", "file_missing", "rows", "missing_slots", "duplicates",
                                  "conflicts", "off_grid"])
    absent = every.day[every.file_missing.astype(bool)]
    read = every[~every.file_missing.astype(bool)].copy()
    read["unordered"] = [not pd.to_datetime(frames[day].create_time).is_monotonic_increasing for day in read.day]
    read["state"] = read.convention + read.convention_from.map({"labels": "", "neighbour": " from a neighbour", "default": " by default"})

    lines = [f"{symbol} metrics archives: {len(days)} daily files, {days[0]} .. {days[-1]}. Labels only; no metric values are read.",
             "Conventions: " + "; ".join(f"{kind}: {meaning}" for kind, meaning in MEANING.items())
             + ". The reader sets every observation at its period end.",
             "", "month    files  absent  conventions                           missing slots  repeated labels  out of order"]
    for month in sorted(set(every.day.str[:7])):
        members = read[read.day.str.startswith(month)]
        states = members.state.value_counts()
        conventions = ", ".join(f"{count} {state}" for state, count in states.items())
        lines.append(f"{month}  {len(members):5}  {absent.str.startswith(month).sum():6}  {conventions:36}  "
                     f"{members.missing_slots.sum():13}  {(members.duplicates + members.conflicts).sum():15}  "
                     f"{members.unordered.sum():12}")
    own = read[read.convention_from == "labels"]
    irregular = read[read.convention_from != "labels"]
    repeated = read.duplicates + read.conflicts
    shifted = read[read.off_grid > 0]
    lines += ["", f"Conventions by own labels: {(own.convention == 'start').sum()} start, {(own.convention == 'end').sum()} end. "
                  f"Without a midnight label: {(irregular.convention_from == 'neighbour').sum()} from the nearest regular file, "
                  f"{(irregular.convention_from == 'default').sum()} by default (period start).",
              f"Irregular days, without a midnight label: {len(irregular)}" + "".join(
                  f"; {row.day} read as {row.state} ({min(frames[row.day].create_time)[11:16]} .. "
                  f"{max(frames[row.day].create_time)[11:16]}, {row.rows} rows)" for row in irregular.itertuples()) + ".",
              f"Files absent from the archive, each read as a day of 288 missing slots: {len(absent)}"
              + (f": {spans(absent)}." if len(absent) else "."),
              f"Files out of time order, sorted by the reader: {read.unordered.sum()}"
              + (f": {spans(read.day[read.unordered])}." if read.unordered.any() else "."),
              f"Files with missing slots: {(read.missing_slots > 0).sum()}, {read.missing_slots.sum()} slots in all. "
              f"Files with repeated labels: {(repeated > 0).sum()}, {repeated.sum()} rows dropped as duplicates or conflicts "
              "(values are not read here, so the two count together).",
              f"Files with rows off the five-minute grid, each row dropped as a missing slot: {len(shifted)}"
              + (": " + ", ".join(f"{row.day} ({row.off_grid})" for row in shifted.itertuples()) + "." if len(shifted) else ".")]
    if rejected:
        lines.append(f"The reader REJECTS {len(rejected)} of {len(days)} files: "
                     + "; ".join(f"{day}: {reason}" for day, reason in rejected.items()) + ".")
    else:
        missing = f" and {len(absent)} absent {'day' if len(absent) == 1 else 'days'} read as missing slots" if len(absent) else ""
        lines.append(f"The reader handles every file: {len(read)} of {len(read)} read{missing}, each observation at its period end.")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read every daily metrics file's create_time labels and check that the "
                                                 "archive reader handles each one, with its convention and data quality.")
    parser.add_argument("--symbol", action="append", help="repeat for several symbols; BTCUSDT by default")
    args = parser.parse_args(argv)
    for symbol in args.symbol or ["BTCUSDT"]:
        print("\n".join(check(symbol)) + "\n")


if __name__ == "__main__":
    main()
