"""Shared typed records used by the benchmark pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ActionObservation:
    """One opponent action observed at a fully identified information state."""

    information_state: str
    action: int


@dataclass(frozen=True, slots=True)
class PolicyMetrics:
    """Exact game-tree metrics for one player policy."""

    expected_value: float
    worst_case_value: float
    security_gap: float


@dataclass(frozen=True, slots=True)
class ExperimentRow:
    """A normalized, serialization-friendly benchmark result."""

    game: str
    opponent: str
    seat: int
    seed: int
    observations: int
    method: str
    risk_budget: float
    response_weight: float
    expected_value: float
    worst_case_value: float
    security_gap: float
    baseline_value: float
    oracle_value: float

    @property
    def gain_over_equilibrium(self) -> float:
        return self.expected_value - self.baseline_value

    @property
    def oracle_gain_capture(self) -> float:
        denominator = self.oracle_value - self.baseline_value
        if abs(denominator) < 1e-12:
            return 0.0
        return self.gain_over_equilibrium / denominator

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gain_over_equilibrium"] = self.gain_over_equilibrium
        payload["oracle_gain_capture"] = self.oracle_gain_capture
        return payload

