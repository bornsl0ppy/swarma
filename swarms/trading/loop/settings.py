from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

PositiveInt = Annotated[int, Field(gt=0)]


class LoopSettings(BaseModel):
    """The loop's protocol numbers. They are runtime code, so only a protocol change moves them (D21, D28).

    The trial cap, campaign limit and batch limit are the scope the D20a simulation verified, with the neighbourhood's
    batch sizes (D15). The timeframes and input sets are the ones a campaign may declare (D9, D11); prompts, answer
    schemas and checks all read them here. The budgets are provisional until part F measures token use on the fixture
    window; the output bound is the wrapper's. A trial, or a drafted span's reference portfolios, that the runner dies
    on at every start fails after its interruptions. A call failure is asked again after a wait that doubles from its
    first up to its cap, until so many in a row end the campaign.
    """
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    trial_cap: PositiveInt
    campaign_limit: PositiveInt
    batch_limit: PositiveInt
    timeframes: tuple[PositiveInt, ...]
    input_sets: tuple[str, ...]
    model_error_retries: Annotated[int, Field(ge=0)]
    token_budget: PositiveInt
    call_budget: PositiveInt
    call_ceiling: PositiveInt
    output_bound: PositiveInt
    failures_before_pause: PositiveInt
    campaigns_between_reviews: PositiveInt
    usage_wait_alert_hours: PositiveInt
    interruptions_before_failure: PositiveInt
    call_failures_before_end: PositiveInt
    call_failure_wait_minutes: PositiveInt
    call_failure_wait_cap_minutes: PositiveInt

    @model_validator(mode="after")
    def coherent(self):
        if not self.timeframes or not set(self.timeframes) <= {1, 4, 24} or len(set(self.timeframes)) != len(
                self.timeframes):
            raise ValueError("Campaign timeframes are distinct strategy-language timeframes: 1, 4 or 24 hours")
        if "P" not in self.input_sets or not set(self.input_sets) <= {"P", "F", "X"} or len(
                set(self.input_sets)) != len(self.input_sets):
            raise ValueError("Campaign input sets are distinct among P, F and X, with P always available")
        return self


LOOP_SETTINGS = LoopSettings(trial_cap=2000, campaign_limit=10, batch_limit=20, timeframes=(1, 4, 24),
                             input_sets=("P", "F", "X"), model_error_retries=2, token_budget=12_000_000, call_budget=60,
                             call_ceiling=80, output_bound=65_536, failures_before_pause=2, campaigns_between_reviews=2,
                             usage_wait_alert_hours=3, interruptions_before_failure=3, call_failures_before_end=8,
                             call_failure_wait_minutes=2, call_failure_wait_cap_minutes=60)
