from swarms.trading.protocol_settings import ProtocolSettings

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class AlphaFit:
    alpha: pd.Series
    exposures: pd.Series
    dropped_factors: tuple[str, ...] = ()


@dataclass(frozen=True)
class BacktestOverfitting:
    probability: float | None
    degenerate: tuple[str, ...] = ()


@dataclass(frozen=True)
class SharpeStatistics:
    daily_sharpe: float
    annual_sharpe: float
    effective_sample: float
    luck_sharpe: float
    dsr: float
    standard_error: float


def fit_alpha_many(returns: pd.DataFrame, factors: pd.DataFrame, *, settings: ProtocolSettings):
    _validate_observations(returns, factors)
    if not returns.columns.is_unique or not len(returns.columns):
        raise ValueError("Run identifiers must be unique and nonempty")
    factors, dropped = _independent_factors(factors, settings=settings)
    reference = factors.to_numpy()
    centered = reference - reference.mean(axis=0)
    exposures = np.linalg.lstsq(centered, returns.to_numpy(), rcond=None)[0]
    alpha = returns.to_numpy() - reference @ exposures
    tolerance = 128 * np.finfo(float).eps * np.max(np.abs(returns.to_numpy()), axis=0)
    degenerate = np.ptp(alpha, axis=0) <= tolerance
    alpha[:, degenerate] = alpha[:, degenerate].mean(axis=0)
    return (pd.DataFrame(alpha, index=returns.index, columns=returns.columns),
            pd.DataFrame(exposures, index=factors.columns, columns=returns.columns), dropped)


def sharpe_statistics_many(alpha: pd.DataFrame, trial_count: int = 1, *, settings: ProtocolSettings) -> pd.DataFrame:
    if not alpha.columns.is_unique:
        raise ValueError("Run identifiers must be unique")
    measured = _sharpe_columns(alpha.to_numpy(dtype=float), trial_count, settings=settings)
    return pd.DataFrame(measured, index=alpha.columns, columns=SharpeStatistics.__dataclass_fields__)


def sharpe_statistics(alpha: pd.Series, trial_count: int = 1, *, settings: ProtocolSettings) -> SharpeStatistics:
    values = np.asarray(alpha, dtype=float)
    if values.ndim != 1:
        raise ValueError("Alpha must be one return series")
    measured = _sharpe_columns(values[:, None], trial_count, settings=settings)[0]
    if not np.isfinite(measured).all():
        raise ValueError("Alpha has an invalid variance or effective sample size")
    return SharpeStatistics(*map(float, measured))


def _sharpe_columns(values, trial_count, *, settings):
    if isinstance(trial_count, bool) or not isinstance(trial_count, (int, np.integer)) or trial_count < 1:
        raise ValueError("Trial count must be a positive integer")
    sample_size, columns = values.shape
    measured = np.full((columns, 6), np.nan)
    measured[:, 4] = 0
    if sample_size < 3:
        return measured
    valid = np.isfinite(values).all(axis=0)
    valid &= np.ptp(values, axis=0) > 128 * np.finfo(float).eps * np.max(np.abs(values), axis=0)
    if not valid.any():
        return measured
    values = values[:, valid]
    means = values.mean(axis=0)
    centered = values - means
    squares = np.einsum("ij,ij->j", centered, centered)
    with np.errstate(divide="ignore", invalid="ignore"):
        effective_sample = squares / _prewhitened_long_run_variance(centered)
    sharpe = means / np.sqrt(squares / (sample_size - 1))
    standardized = centered / np.sqrt(squares / sample_size)
    standardized_squares = standardized * standardized
    skewness = np.mean(standardized_squares * standardized, axis=0)
    kurtosis = np.mean(standardized_squares * standardized_squares, axis=0)
    variance = (1 - skewness * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (effective_sample - 1)
    usable = np.isfinite(effective_sample) & (effective_sample > 1) & np.isfinite(variance) & (variance > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        standard_error = np.sqrt(variance)
        luck = np.zeros_like(sharpe) if trial_count == 1 else (
            (1 - 0.5772) * norm.isf(1 / trial_count)
            + 0.5772 * norm.isf(1 / (trial_count * np.e))) / np.sqrt(effective_sample)
        dsr = norm.cdf((sharpe - luck) / standard_error)
    measured[np.flatnonzero(valid)[usable]] = np.column_stack((sharpe, sharpe * np.sqrt(settings.annualization_days),
        effective_sample, luck, dsr, standard_error))[usable]
    return measured


def _prewhitened_long_run_variance(centered):
    with np.errstate(divide="ignore", invalid="ignore"):
        persistence = (np.einsum("ij,ij->j", centered[1:], centered[:-1])
                       / np.einsum("ij,ij->j", centered[:-1], centered[:-1]))
    # Andrews and Monahan (1992): the cap bounds the recoloring factor near a unit root.
    persistence = np.clip(persistence, -0.97, 0.97)
    residuals = centered[1:] - persistence * centered[:-1]
    lag_count = int(np.floor(4 * (len(centered) / 100) ** (2 / 9)))
    products = np.einsum("ij,ij->j", residuals, residuals)
    for lag in range(1, lag_count + 1):
        products = products + 2 * (1 - lag / (lag_count + 1)) * np.einsum(
            "ij,ij->j", residuals[lag:], residuals[:-lag])
    return products / len(residuals) / (1 - persistence) ** 2


def sharpe_lower_bound(alpha: pd.Series, confidence: float, *, settings: ProtocolSettings) -> float:
    if not 0.5 < confidence < 1:
        raise ValueError("Confidence must be between 0.5 and 1")
    try:
        measured = sharpe_statistics(alpha, settings=settings)
    except ValueError:
        return -np.inf
    return float((measured.daily_sharpe - norm.ppf(confidence) * measured.standard_error) * np.sqrt(settings.annualization_days))


def fit_alpha(returns: pd.Series, factors: pd.DataFrame, *, settings: ProtocolSettings) -> AlphaFit:
    alpha, exposures, dropped = fit_alpha_many(returns.to_frame(), factors, settings=settings)
    return AlphaFit(alpha.iloc[:, 0].rename(returns.name), exposures.iloc[:, 0].rename(None), dropped)


def frozen_alpha(returns: pd.Series, factors: pd.DataFrame, exposures: pd.Series) -> pd.Series:
    _validate_observations(returns, factors)
    if not exposures.index.is_unique or not np.isfinite(exposures.to_numpy()).all():
        raise ValueError("Exposures must be unique and finite")
    if not exposures.index.isin(factors.columns).all():
        raise ValueError("Missing frozen reference portfolios")
    return returns - factors.loc[:, exposures.index].dot(exposures)


def _validate_observations(returns, factors):
    if not returns.index.equals(factors.index) or not returns.index.is_unique:
        raise ValueError("Return and reference observations must align uniquely")
    if not factors.columns.is_unique:
        raise ValueError("Reference portfolio names must be unique")
    if len(returns) < 3 or not np.isfinite(returns.to_numpy()).all() or not np.isfinite(factors.to_numpy()).all():
        raise ValueError("At least three finite observations are required")


def _independent_factors(factors, *, settings):
    ranges = factors.max() - factors.min()
    tolerance = 128 * np.finfo(float).eps * factors.abs().max()
    dropped = list(ranges.index[ranges <= tolerance])
    factors = factors.drop(columns=dropped)
    if len(factors.columns) > 1:
        correlation = factors.corr().to_numpy()
        collinear = np.linalg.matrix_rank(factors.to_numpy() - factors.to_numpy().mean(axis=0)) < len(correlation)
        if collinear or np.diag(np.linalg.inv(correlation)).max() > settings.reference_vif_limit:
            if "M_LO" in factors:
                dropped.append("M_LO")
                factors = factors.drop(columns="M_LO")
    design = np.column_stack((np.ones(len(factors)), factors.to_numpy()))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Reference portfolios remain rank deficient")
    return factors, tuple(dropped)


def probability_of_backtest_overfitting(returns: pd.DataFrame, factors: pd.DataFrame, *,
                                        settings: ProtocolSettings) -> BacktestOverfitting:
    not_computable = BacktestOverfitting(None)
    if returns.shape[0] < 2 * settings.pbo_blocks or returns.shape[1] < 2 or not returns.columns.is_unique:
        return not_computable
    days = returns.index
    if not isinstance(days, pd.DatetimeIndex) or str(days.tz) != "UTC":
        return not_computable
    if not days.equals(pd.date_range(days[0], periods=len(days), freq="D")) or not days.equals(days.normalize()):
        return not_computable
    try:
        _validate_observations(returns.iloc[:, 0], factors)
        if not np.isfinite(returns.to_numpy()).all():
            return not_computable
        names = sorted(returns.columns)
        values = returns.reindex(names, axis=1).to_numpy()
        reference = factors.to_numpy()
        blocks = np.array_split(np.arange(len(returns)), settings.pbo_blocks)
        summaries = [_block_summary(values[block], reference[block]) for block in blocks]
        total = tuple(sum(summary[field] for summary in summaries) for field in range(6))
        failures = 0
        degenerate = np.zeros(len(names), dtype=bool)
        for selection in combinations(range(settings.pbo_blocks), settings.pbo_blocks // 2):
            chosen = tuple(sum(summaries[block][field] for block in selection) for field in range(6))
            other = tuple(total[field] - chosen[field] for field in range(6))
            exposures = _split_exposures(chosen, factors.columns, settings=settings)
            in_sample, flat_in_sample = _summary_sharpes(chosen, exposures)
            out_sample, flat_out_sample = _summary_sharpes(other, exposures)
            if not np.isfinite(in_sample).all() or not np.isfinite(out_sample).all():
                return not_computable
            degenerate |= flat_in_sample | flat_out_sample
            best = np.flatnonzero(np.isclose(in_sample, in_sample.max(), atol=1e-12, rtol=0))[0]
            lower = np.count_nonzero(out_sample < out_sample[best] - 1e-12)
            failures += (lower + 1) / (len(out_sample) + 1) <= 0.5
        return BacktestOverfitting(float(failures / comb(settings.pbo_blocks, settings.pbo_blocks // 2)),
                                   tuple(name for name, flat in zip(names, degenerate) if flat))
    except (ValueError, np.linalg.LinAlgError):
        return not_computable


def _block_summary(values, factors):
    return (len(values), factors.sum(axis=0), factors.T @ factors,
            values.sum(axis=0), (values**2).sum(axis=0), factors.T @ values)


def _split_exposures(summary, columns, *, settings):
    count, factor_sum, factor_cross, return_sum, _, factor_return = summary
    covariance = factor_cross - np.outer(factor_sum, factor_sum) / count
    variances = np.diag(covariance)
    retained = np.flatnonzero(variances > np.finfo(float).eps * max(1e-300, abs(variances).max(initial=0)))
    if len(retained) > 1:
        reduced = covariance[np.ix_(retained, retained)]
        correlation = reduced / np.sqrt(np.outer(variances[retained], variances[retained]))
        if np.linalg.matrix_rank(correlation) < len(retained) or np.diag(np.linalg.inv(correlation)).max() > settings.reference_vif_limit:
            retained = np.array([column for column in retained if columns[column] != "M_LO"], dtype=int)
    exposures = np.zeros_like(factor_return)
    if len(retained):
        reduced = covariance[np.ix_(retained, retained)]
        if np.linalg.matrix_rank(reduced) < len(retained):
            raise ValueError("Selection reference portfolios remain rank deficient")
        centered_cross = factor_return - np.outer(factor_sum, return_sum) / count
        exposures[retained] = np.linalg.solve(reduced, centered_cross[retained])
    return exposures


def _summary_sharpes(summary, exposures):
    count, factor_sum, factor_cross, return_sum, return_squares, factor_return = summary
    alpha_sum = return_sum - factor_sum @ exposures
    alpha_squares = return_squares - 2 * (exposures * factor_return).sum(axis=0)
    alpha_squares += (exposures * (factor_cross @ exposures)).sum(axis=0)
    deviations = alpha_squares - alpha_sum**2 / count
    flat = deviations <= 128 * np.finfo(float).eps * return_squares
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = alpha_sum / count / np.sqrt(deviations / (count - 1))
    return np.where(flat, 0., sharpes), flat
