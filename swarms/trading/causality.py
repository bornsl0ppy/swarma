import numpy as np
import pandas as pd


def align_available(observations: pd.DataFrame, decisions: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if observations.duplicated(["symbol", "available_at"]).any():
        raise ValueError("Input publications must be unique per symbol and time")
    for frame, clock in ((observations, "available_at"), (decisions, "decision_time")):
        if pd.DatetimeIndex(frame[clock]).tz is None or frame[clock].isna().any():
            raise ValueError("Availability and decision clocks must be timezone-aware")
    requests = decisions[["symbol", "decision_time"]].copy()
    requests["_request_order"] = np.arange(len(requests))
    publications = observations[["symbol", "available_at", *columns]].copy()
    requests["decision_time"] = pd.to_datetime(requests["decision_time"], utc=True).astype("datetime64[ns, UTC]")
    publications["available_at"] = pd.to_datetime(publications["available_at"], utc=True).astype("datetime64[ns, UTC]")
    aligned = pd.merge_asof(requests.sort_values("decision_time"), publications.sort_values("available_at"),
                            left_on="decision_time", right_on="available_at", by="symbol", direction="backward")
    return aligned.sort_values("_request_order").drop(columns="_request_order").reset_index(drop=True)


def assert_causal(evaluate, inputs: dict[str, pd.DataFrame], *, seed=0, checkpoints=24):
    """Rows observed or published after a cut must not change any output up to that cut."""
    baseline = evaluate({name: frame.copy() for name, frame in inputs.items()})
    if not isinstance(baseline.index, pd.DatetimeIndex) or baseline.index.tz is None:
        raise ValueError("Causal outputs must have timezone-aware timestamps")
    if len(baseline) < 3 or not baseline.index.is_unique or not baseline.index.is_monotonic_increasing:
        raise ValueError("Causal checks require at least three ordered, unique timestamps")
    random = np.random.default_rng(seed)
    observed = baseline.notna().to_numpy().reshape(len(baseline), -1).any(axis=1)
    candidates = np.arange(min(max(int(np.argmax(observed)), 1), len(baseline) - 2), len(baseline) - 1)
    cuts = set(candidates[:2]) | set(random.choice(candidates, size=min(checkpoints, len(candidates)), replace=False))
    compare = pd.testing.assert_frame_equal if isinstance(baseline, pd.DataFrame) else pd.testing.assert_series_equal
    for offset in sorted(cuts):
        cutoff = baseline.index[offset]
        truncated = {name: frame.loc[:cutoff].copy() for name, frame in inputs.items()}
        compare(baseline.loc[:cutoff], evaluate(truncated), check_freq=False,
                check_exact=False, rtol=1e-12, atol=1e-12)
        changed = {name: _perturb_unknown(frame, cutoff, random) for name, frame in inputs.items()}
        with np.errstate(divide="ignore", invalid="ignore"):
            perturbed = evaluate(changed)
        compare(baseline.loc[:cutoff], perturbed.loc[:cutoff], check_freq=False,
                check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)


def _perturb_unknown(frame, cutoff, random):
    frame = frame.copy()
    unknown = frame.index > cutoff
    if "available_at" in frame:
        unknown |= (frame["available_at"] > cutoff).to_numpy()
    count = int(unknown.sum())
    if not count:
        return frame
    for column in frame.columns:
        values = frame[column]
        if pd.api.types.is_bool_dtype(values.dtype):
            if isinstance(values.dtype, pd.BooleanDtype):
                changed = pd.array(random.random(count) < .5, dtype="boolean")
                changed[random.random(count) < .1] = pd.NA
            else:
                changed = random.random(count) < .5
            frame.loc[unknown, column] = changed
        elif pd.api.types.is_numeric_dtype(values.dtype):
            frame[column] = values.astype(float)
            current = frame.loc[unknown, column].to_numpy()
            scale = np.nanmax(np.abs(current), initial=0) or 1.
            changed = random.permutation(current) * random.uniform(.2, 3, count) * random.choice([-1., 1.], count)
            changed = np.where(changed == 0, random.uniform(-scale, scale, count), changed)
            changed[random.random(count) < .1] = np.nan
            frame.loc[unknown, column] = changed
        elif column == "available_at":
            unit = values.dt.unit
            ticks = 48 * 3600 * {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[unit]
            frame.loc[unknown, column] += pd.to_timedelta(random.integers(0, ticks, count), unit=unit)
    return frame
