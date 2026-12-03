"""The bar a trial count sets (D16), in terms an operator and a model can compare a result with."""
import math

from scipy.stats import norm

EULER_GAMMA = 0.5772


def sharpe_bar(trial_count, days, *, dsr_threshold, annualization_days) -> float | None:
    """The annualized Sharpe ratio an independent, normally distributed daily alpha over `days` days needs for a DSR of
    `dsr_threshold` at `trial_count` trials: G1's luck bar plus the margin the threshold asks over it. Autocorrelated
    or fat-tailed alpha needs more. None when there is no trial to count."""
    if trial_count is None or trial_count < 1:
        return None
    if days < 3:
        raise ValueError("A bar needs at least three days")
    luck = 0.0 if trial_count == 1 else ((1 - EULER_GAMMA) * norm.isf(1 / trial_count)
                                         + EULER_GAMMA * norm.isf(1 / (trial_count * math.e))) / math.sqrt(days)
    margin = norm.ppf(dsr_threshold)
    degrees = days - 1
    quadratic, linear = degrees - margin ** 2 / 2, -2 * luck * degrees
    constant = degrees * luck ** 2 - margin ** 2
    daily = (-linear + math.sqrt(linear ** 2 - 4 * quadratic * constant)) / (2 * quadratic)
    return daily * math.sqrt(annualization_days)
