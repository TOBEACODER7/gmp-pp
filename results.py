
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ThetaResult:

    method: str
    query_type: str
    secret_type: str
    epsilon: float
    theta: float | None
    valid: bool = True
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "query_type": self.query_type,
            "secret_type": self.secret_type,
            "epsilon": self.epsilon,
            "theta": self.theta,
            "valid": self.valid,
            "reason": self.reason,
            "metadata": self.metadata,
        }


def invalid_result(
    *,
    method: str,
    query_type: str,
    secret_type: str,
    epsilon: float,
    reason: str,
    metadata: dict[str, Any] | None = None,
) -> ThetaResult:
    return ThetaResult(
        method=method,
        query_type=query_type,
        secret_type=secret_type,
        epsilon=epsilon,
        theta=None,
        valid=False,
        reason=reason,
        metadata=metadata or {},
    )
