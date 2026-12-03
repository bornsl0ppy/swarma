from datetime import date
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonnegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]
PositiveFraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
Confidence = Annotated[float, Field(gt=0.5, lt=1, allow_inf_nan=False)]


class ProtocolSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    listing_age_days: PositiveInt
    liquidity_lookback_days: PositiveInt
    min_daily_quote_volume: PositiveFloat
    funding_delay_minutes: Annotated[float, Field(ge=5, allow_inf_nan=False)]
    bar_delay_seconds: NonnegativeFloat
    metrics_delay_seconds: Annotated[float, Field(ge=300, allow_inf_nan=False)]
    funding_staleness_hours: NonnegativeFloat
    metrics_staleness_hours: NonnegativeFloat
    premium_staleness_bars: PositiveInt
    holdout_months: PositiveInt
    search_start: str
    base_fee_per_side: Fraction
    stress_fee_per_side: Fraction
    concurrent_notional_budget: PositiveFloat
    minimum_entry_fraction: PositiveFraction
    reference_min_coins: PositiveInt
    reference_momentum_days: PositiveInt
    reference_lag_days: PositiveInt
    reference_tail_fraction: PositiveFraction
    reference_long_short_leg: PositiveFraction
    annualization_days: PositiveInt
    reference_vif_limit: PositiveFloat
    pbo_blocks: PositiveInt
    dsr_threshold: PositiveFraction
    profitable_period_fraction: PositiveFraction
    consistency_period_months: PositiveInt
    recent_years: PositiveInt
    minimum_entries: PositiveInt
    plateau_fraction: PositiveFraction
    pbo_threshold: PositiveFraction
    campaign_candidate_limit: PositiveInt
    candidate_correlation_limit: Fraction
    candidate_correlation_min_days: PositiveInt
    concentration_days: PositiveInt
    concentration_trades: PositiveInt
    concentration_months: PositiveInt
    concentration_coins: PositiveInt
    drawdown_volatility_multiple: PositiveFloat
    forward_slots: PositiveInt
    forward_initial_days: PositiveInt
    forward_review_days: PositiveInt
    forward_trailing_days: PositiveInt
    forward_retirement_days: PositiveInt
    forward_drop_days: PositiveInt
    full_size_sharpe_bound: PositiveFloat
    forward_confidence: Confidence | None
    allocation_enabled: bool
    simulation_daily_funding_rate: FiniteFloat
    simulation_uncertainty_z: PositiveFloat
    simulation_loss_quantile: Confidence

    @model_validator(mode="after")
    def consistent(self):
        if self.pbo_blocks < 2 or self.pbo_blocks % 2:
            raise ValueError("PBO requires an even number of blocks")
        if self.reference_tail_fraction > .5 or int(self.reference_min_coins * self.reference_tail_fraction) < 1:
            raise ValueError("Reference tails must be disjoint and nonempty")
        if 12 % self.consistency_period_months:
            raise ValueError("Consistency periods must divide a calendar year")
        if self.stress_fee_per_side < self.base_fee_per_side:
            raise ValueError("Stress fees cannot be lower than base fees")
        if date.fromisoformat(self.search_start).isoformat() != self.search_start:
            raise ValueError("Search start must be an ISO date")
        if self.bar_delay_seconds:
            raise ValueError("A bar publication delay is not supported: eligibility, inputs and decisions use bars at their close")
        if self.allocation_enabled != (self.forward_confidence is not None):
            raise ValueError("Allocation is enabled exactly when a forward bound is declared")
        return self

    @classmethod
    def load(cls, path: str | Path) -> "ProtocolSettings":
        return cls.model_validate_json(Path(path).read_text())
