"""Admission limits for one batch invocation."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class BatchBudget:
    """Reserve capacity for the initial request and every configured retry."""

    max_attempts: int | None = None
    max_cost: Decimal | None = None
    reserve_per_attempt: Decimal | None = None

    def __post_init__(self) -> None:
        if self.max_attempts is not None and (
            type(self.max_attempts) is not int or self.max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer.")
        for name in ("max_cost", "reserve_per_attempt"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, Decimal) or not value.is_finite() or value <= 0):
                raise ValueError(f"{name} must be a positive finite decimal.")
        if self.max_cost is not None and self.reserve_per_attempt is None:
            raise ValueError("A cost limit requires a per-attempt cost reservation.")

    def blocking_limit(
        self, *, attempts: int, accounted_cost: Decimal, reserved_attempts: int
    ) -> str | None:
        if self.max_attempts is not None and attempts + reserved_attempts > self.max_attempts:
            return "attempt limit"
        if self.max_cost is not None and (
            accounted_cost + reserved_attempts * self.reserve_per_attempt > self.max_cost
        ):
            return "estimated spending limit"
        return None

    def account(self, attempts: list[dict]) -> Decimal:
        """Use reported charges and keep the reservation for unreported charges."""
        accounted = Decimal(0)
        for attempt in attempts:
            usage = (attempt["response"] or {}).get("usage") or {}
            cost = usage.get("cost")
            accounted += Decimal(str(cost)) if cost is not None else (self.reserve_per_attempt or Decimal(0))
        return accounted
