from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


QueryType = Literal["sum", "count", "average"]


@dataclass(frozen=True)
class QuerySpec:
    query_type: QueryType
    n: int | None = None
    active_without_secret: int | None = None

    def combine(self, t: float, value: float) -> float:
        if self.query_type in ("sum", "count"):
            return t + value
        if self.query_type == "average":
            if self.n is None:
                raise ValueError("average query requires n")
            others = self.active_without_secret
            if others is None:
                others = self.n - 1
            return (others * t + value) / self.n
        raise ValueError(f"unknown query type: {self.query_type}")

    def jacobian(self, value: float) -> float:
        if self.query_type in ("sum", "count"):
            return 1.0
        if self.query_type == "average":
            if self.n is None:
                raise ValueError("average query requires n")
            others = self.active_without_secret
            if others is None:
                others = self.n - 1
            return others / self.n
        raise ValueError(f"unknown query type: {self.query_type}")
