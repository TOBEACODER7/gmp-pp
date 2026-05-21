
from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Iterable


MassPair = tuple[float, float]
CouplingEntry = tuple[float, float, float]


@dataclass(frozen=True)
class Distribution:

    support: tuple[float, ...]
    probabilities: tuple[float, ...]
    name: str | None = None

    def __init__(
        self,
        support: Iterable[float],
        probabilities: Iterable[float],
        name: str | None = None,
        *,
        normalize: bool = False,
        tolerance: float = 1e-9,
    ) -> None:
        support_tuple = tuple(float(x) for x in support)
        prob_tuple = tuple(float(p) for p in probabilities)
        if len(support_tuple) != len(prob_tuple):
            raise ValueError("support and probabilities must have the same length")
        if not support_tuple:
            raise ValueError("distribution support cannot be empty")
        if any(p < -tolerance for p in prob_tuple):
            raise ValueError("probabilities must be nonnegative")

        merged: dict[float, float] = {}
        for x, p in zip(support_tuple, prob_tuple):
            merged[x] = merged.get(x, 0.0) + p

        total = sum(merged.values())
        if normalize:
            merged = {x: p / total for x, p in merged.items()}
            total = 1.0
        if not isclose(total, 1.0, rel_tol=tolerance, abs_tol=tolerance):
            raise ValueError(f"probabilities must sum to 1, got {total}")

        items = sorted(merged.items())
        object.__setattr__(self, "support", tuple(x for x, _ in items))
        object.__setattr__(self, "probabilities", tuple(p for _, p in items))
        object.__setattr__(self, "name", name)

    @classmethod
    def from_pairs(
        cls,
        pairs: Iterable[MassPair],
        name: str | None = None,
        *,
        normalize: bool = False,
    ) -> "Distribution":
        pairs_tuple = tuple(pairs)
        return cls(
            [x for x, _ in pairs_tuple],
            [p for _, p in pairs_tuple],
            name=name,
            normalize=normalize,
        )

    @classmethod
    def point_mass(cls, value: float, name: str | None = None) -> "Distribution":
        return cls([value], [1.0], name=name)

    def pairs(self) -> list[MassPair]:
        return list(zip(self.support, self.probabilities))

    @property
    def min_support(self) -> float:
        return min(self.support)

    @property
    def max_support(self) -> float:
        return max(self.support)

    @property
    def max_abs_support(self) -> float:
        return max(abs(x) for x in self.support)

    def cdf(self) -> list[MassPair]:
        total = 0.0
        values: list[MassPair] = []
        for x, p in self.pairs():
            total += p
            values.append((x, total))
        return values

    def shift(self, amount: float, name: str | None = None) -> "Distribution":
        return Distribution(
            [x + amount for x in self.support],
            self.probabilities,
            name=name or self.name,
        )

    def scale(self, factor: float, name: str | None = None) -> "Distribution":
        return Distribution(
            [factor * x for x in self.support],
            self.probabilities,
            name=name or self.name,
        )

    def convolve_sum(
        self, other: "Distribution", name: str | None = None
    ) -> "Distribution":
        masses: dict[float, float] = {}
        for x, px in self.pairs():
            for y, py in other.pairs():
                masses[x + y] = masses.get(x + y, 0.0) + px * py
        return Distribution.from_pairs(masses.items(), name=name)

    def multiply(
        self, other: "Distribution", name: str | None = None
    ) -> "Distribution":
        masses: dict[float, float] = {}
        for x, px in self.pairs():
            for y, py in other.pairs():
                masses[x * y] = masses.get(x * y, 0.0) + px * py
        return Distribution.from_pairs(masses.items(), name=name)

    def map_values(self, fn, name: str | None = None) -> "Distribution":
        masses: dict[float, float] = {}
        for x, p in self.pairs():
            y = float(fn(x))
            masses[y] = masses.get(y, 0.0) + p
        return Distribution.from_pairs(masses.items(), name=name)

    def monotone_coupling(self, other: "Distribution") -> list[CouplingEntry]:

        i = 0
        j = 0
        left_remaining = list(self.probabilities)
        right_remaining = list(other.probabilities)
        coupling: list[CouplingEntry] = []
        tol = 1e-12

        while i < len(self.support) and j < len(other.support):
            mass = min(left_remaining[i], right_remaining[j])
            if mass > tol:
                coupling.append((self.support[i], other.support[j], mass))
            left_remaining[i] -= mass
            right_remaining[j] -= mass
            if left_remaining[i] <= tol:
                i += 1
            if right_remaining[j] <= tol:
                j += 1

        return coupling

    def max_coupling_displacement(self, other: "Distribution") -> float:
        coupling = self.monotone_coupling(other)
        if not coupling:
            return 0.0
        return max(abs(x - y) for x, y, mass in coupling if mass > 0)


def convolve_many(distributions: Iterable[Distribution]) -> Distribution:
    iterator = iter(distributions)
    try:
        result = next(iterator)
    except StopIteration as exc:
        raise ValueError("at least one distribution is required") from exc
    for distribution in iterator:
        result = result.convolve_sum(distribution)
    return result
