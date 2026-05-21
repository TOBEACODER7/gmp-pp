from __future__ import annotations

from math import log
from typing import Iterable

from ..results import ThetaResult, invalid_result


class DeterministicMechanism:
    method_name = "ours_deterministic"

    @staticmethod
    def single_change(query_type: str, epsilon: float, a: float, a_prime: float, *, n: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs(a - a_prime) / epsilon
        elif query_type == "average":
            if n is None:
                return _missing_n("single_change", query_type, epsilon)
            theta = abs(a - a_prime) / (n * epsilon)
        else:
            return _unknown_query("single_change", query_type, epsilon)
        return _result("single_change", query_type, epsilon, theta, {"a": a, "a_prime": a_prime, "n": n})

    @staticmethod
    def single_removal(query_type: str, epsilon: float, a: float, *, n: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs(a) / epsilon
        elif query_type == "average":
            if n is None:
                return _missing_n("single_removal", query_type, epsilon)
            sup = _sup_abs_difference(a, t_values)
            if sup is None:
                return _missing_t("single_removal", query_type, epsilon)
            theta = sup / (n * (epsilon + log(n / (n - 1))))
        else:
            return _unknown_query("single_removal", query_type, epsilon)
        return _result("single_removal", query_type, epsilon, theta, {"a": a, "n": n})

    @staticmethod
    def group_change(query_type: str, epsilon: float, A: float, A_prime: float, *, n: int | None = None, v: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs(A - A_prime) / epsilon
        elif query_type == "average":
            if n is None or v is None:
                return _invalid("group_change", query_type, epsilon, "average query requires n and v")
            theta = v * abs(A - A_prime) / (n * epsilon)
        else:
            return _unknown_query("group_change", query_type, epsilon)
        return _result("group_change", query_type, epsilon, theta, {"A": A, "A_prime": A_prime, "n": n, "v": v})

    @staticmethod
    def group_removal(query_type: str, epsilon: float, A: float, *, n: int | None = None, v: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs(A) / epsilon
        elif query_type == "average":
            if n is None or v is None:
                return _invalid("group_removal", query_type, epsilon, "average query requires n and v")
            if n <= v:
                return _invalid("group_removal", query_type, epsilon, "group removal average requires n > v")
            sup = _sup_abs_difference(A, t_values)
            if sup is None:
                return _missing_t("group_removal", query_type, epsilon)
            theta = v * sup / (n * (epsilon + log(n / (n - v))))
        else:
            return _unknown_query("group_removal", query_type, epsilon)
        return _result("group_removal", query_type, epsilon, theta, {"A": A, "n": n, "v": v})

    @staticmethod
    def couple_change(query_type: str, epsilon: float, a: float, b: float, a_prime: float, b_prime: float, *, n: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs((a - a_prime) + (b - b_prime)) / epsilon
        elif query_type == "average":
            if n is None:
                return _missing_n("couple_change", query_type, epsilon)
            theta = abs((a - a_prime) + (b - b_prime)) / (n * epsilon)
        else:
            return _unknown_query("couple_change", query_type, epsilon)
        return _result("couple_change", query_type, epsilon, theta, {"a": a, "b": b, "a_prime": a_prime, "b_prime": b_prime, "n": n})

    @staticmethod
    def couple_swap(query_type: str, epsilon: float, a: float, b: float, *, n: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs(b - a) / epsilon
        elif query_type == "average":
            if n is None:
                return _missing_n("couple_swap", query_type, epsilon)
            theta = abs(b - a) / ((n - 1) * epsilon)
        else:
            return _unknown_query("couple_swap", query_type, epsilon)
        return _result("couple_swap", query_type, epsilon, theta, {"a": a, "b": b, "n": n})

    @staticmethod
    def couple_change_removal(query_type: str, epsilon: float, a: float, b: float, a_prime: float, *, n: int | None = None, t_values: Iterable[float] | None = None) -> ThetaResult:
        if query_type in ("sum", "count"):
            theta = abs(a - a_prime + b) / epsilon
        elif query_type == "average":
            if n is None:
                return _missing_n("couple_change_removal", query_type, epsilon)
            if t_values is None:
                return _missing_t("couple_change_removal", query_type, epsilon)
            numerator = max(abs(-(n - 2) * t + (n - 1) * (a + b) - n * a_prime) for t in t_values)
            theta = numerator / (n * (n - 1) * (epsilon + log(n / (n - 1))))
        else:
            return _unknown_query("couple_change_removal", query_type, epsilon)
        return _result("couple_change_removal", query_type, epsilon, theta, {"a": a, "b": b, "a_prime": a_prime, "n": n})


def _result(secret_type: str, query_type: str, epsilon: float, theta: float, metadata: dict) -> ThetaResult:
    return ThetaResult(
        method=DeterministicMechanism.method_name,
        query_type=query_type,
        secret_type=secret_type,
        epsilon=epsilon,
        theta=float(theta),
        metadata=metadata,
    )


def _invalid(secret_type: str, query_type: str, epsilon: float, reason: str) -> ThetaResult:
    return invalid_result(
        method=DeterministicMechanism.method_name,
        query_type=query_type,
        secret_type=secret_type,
        epsilon=epsilon,
        reason=reason,
    )


def _sup_abs_difference(value: float, t_values: Iterable[float] | None) -> float | None:
    if t_values is None:
        return None
    return max(abs(value - t) for t in t_values)


def _missing_t(secret_type: str, query_type: str, epsilon: float) -> ThetaResult:
    return _invalid(secret_type, query_type, epsilon, "this formula requires finite t_values for the supremum over t")


def _missing_n(secret_type: str, query_type: str, epsilon: float) -> ThetaResult:
    return _invalid(secret_type, query_type, epsilon, "average query requires n")


def _unknown_query(secret_type: str, query_type: str, epsilon: float) -> ThetaResult:
    return _invalid(secret_type, query_type, epsilon, f"unknown query type: {query_type}")
