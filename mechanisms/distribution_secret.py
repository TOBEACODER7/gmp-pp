from __future__ import annotations

from math import exp, log
from typing import Iterable

from ..distributions import Distribution
from ..results import ThetaResult, invalid_result


class DistributionSecretMechanism:
    method_name = "ours_distribution_secret"

    @staticmethod
    def removal_pointwise(
        query_type: str,
        P: Distribution,
        epsilon: float,
        *,
        n: int | None = None,
        t_values: Iterable[float] | None = None,
    ) -> ThetaResult:

        if query_type in ("sum", "count"):
            theta = P.max_abs_support / epsilon
        elif query_type == "average":
            if n is None:
                return _invalid(query_type, "distribution_removal", epsilon, "average query requires n")
            if t_values is None:
                return _missing_t(query_type, "distribution_removal", epsilon)
            numerator = max(abs(u - t) for u in P.support for t in t_values)
            theta = numerator / (n * (epsilon + log(n / (n - 1))))
        else:
            return _invalid(query_type, "distribution_removal", epsilon, f"unknown query type: {query_type}")

        return ThetaResult(
            method="ours_distribution_removal_pointwise",
            query_type=query_type,
            secret_type="distribution_removal",
            epsilon=epsilon,
            theta=float(theta),
            metadata={"P": P.name, "n": n},
        )

    @staticmethod
    def removal_moment_sum(
        P: Distribution,
        epsilon: float,
        *,
        query_type: str = "sum",
        n: int | None = None,
        t_values: Iterable[float] | None = None,
    ) -> ThetaResult:

        if query_type in ("sum", "count"):
            max_displacement = P.max_abs_support
            if max_displacement == 0:
                theta = 0.0
            else:
                theta = _solve_theta_for_expectation(
                    lambda candidate: sum(
                        prob * exp(abs(value) / candidate)
                        for value, prob in P.pairs()
                    ),
                    exp(epsilon),
                    lower=1e-12,
                    upper=max(max_displacement / epsilon, 1.0),
                )
        elif query_type == "average":
            if n is None:
                return _invalid(query_type, "distribution_removal", epsilon, "average query requires n")
            if t_values is None:
                return _missing_t(query_type, "distribution_removal", epsilon)
            t_tuple = tuple(t_values)
            max_displacement = max(abs(u - t) / n for u in P.support for t in t_tuple)
            if max_displacement == 0:
                theta = 0.0
            else:
                jacobian = (n - 1) / n
                theta = _solve_theta_for_expectation(
                    lambda candidate: max(
                        sum(
                            prob * jacobian * exp(abs(u - t) / (n * candidate))
                            for u, prob in P.pairs()
                        )
                        for t in t_tuple
                    ),
                    exp(epsilon),
                    lower=1e-12,
                    upper=max(max_displacement / (epsilon + log(n / (n - 1))), 1.0),
                )
        else:
            return _invalid(query_type, "distribution_removal", epsilon, f"unknown query type: {query_type}")

        return ThetaResult(
            method="ours_distribution_removal_moment",
            query_type=query_type,
            secret_type="distribution_removal",
            epsilon=epsilon,
            theta=float(theta),
            metadata={"P": P.name},
        )

    @staticmethod
    def change_coupling(
        query_type: str,
        P: Distribution,
        Q: Distribution,
        epsilon: float,
        *,
        n: int | None = None,
        t_values: Iterable[float] | None = None,
    ) -> ThetaResult:

        coupling = P.monotone_coupling(Q)
        if query_type in ("sum", "count"):
            displacement = max((abs(u - v) for u, v, mass in coupling if mass > 0), default=0.0)
            theta = displacement / epsilon
        elif query_type == "average":
            if n is None:
                return _invalid(query_type, "distribution_change", epsilon, "average query requires n")
            displacement = max((abs(u - v) for u, v, mass in coupling if mass > 0), default=0.0)
            theta = displacement / (n * epsilon)
        else:
            return _invalid(query_type, "distribution_change", epsilon, f"unknown query type: {query_type}")

        return ThetaResult(
            method="ours_distribution_change_coupling",
            query_type=query_type,
            secret_type="distribution_change",
            epsilon=epsilon,
            theta=float(theta),
            metadata={
                "P": P.name,
                "Q": Q.name,
                "n": n,
                "coupling_size": len(coupling),
            },
        )

    @staticmethod
    def change_relaxed_sum(
        P: Distribution,
        Q: Distribution,
        epsilon: float,
        *,
        query_type: str = "sum",
        n: int | None = None,
    ) -> ThetaResult:

        if query_type == "average" and n is None:
            return _invalid(query_type, "distribution_change", epsilon, "average query requires n")
        if query_type not in ("sum", "count", "average"):
            return _invalid(query_type, "distribution_change", epsilon, f"unknown query type: {query_type}")

        coupling = P.monotone_coupling(Q)
        conditional: dict[float, list[tuple[float, float]]] = {}
        q_mass: dict[float, float] = {}
        for _, q_prob in Q.pairs():
            pass
        for value, prob in Q.pairs():
            q_mass[value] = prob
        for u, v, mass in coupling:
            conditional.setdefault(v, []).append((u, mass / q_mass[v]))

        max_displacement = max((abs(u - v) for u, v, mass in coupling if mass > 0), default=0.0)
        if max_displacement == 0:
            theta = 0.0
        else:
            scale = 1 / n if query_type == "average" else 1.0
            theta = _solve_theta_for_expectation(
                lambda candidate: max(
                    sum(prob * exp(scale * abs(u - v) / candidate) for u, prob in entries)
                    for v, entries in conditional.items()
                ),
                exp(epsilon),
                lower=1e-12,
                upper=max(scale * max_displacement / epsilon, 1.0),
            )

        return ThetaResult(
            method="ours_distribution_change_relaxed_sum",
            query_type=query_type,
            secret_type="distribution_change",
            epsilon=epsilon,
            theta=float(theta),
            metadata={"P": P.name, "Q": Q.name, "coupling_size": len(coupling)},
        )

    @staticmethod
    def group_removal_pointwise(
        query_type: str,
        Gamma: Distribution,
        epsilon: float,
        *,
        n: int | None = None,
        group_size: int = 1,
        t_values: Iterable[float] | None = None,
    ) -> ThetaResult:

        v = group_size
        if query_type in ("sum", "count"):
            theta = Gamma.max_abs_support / epsilon
        elif query_type == "average":
            if n is None:
                return _invalid(query_type, "group_distribution_removal", epsilon, "average query requires n")
            if not 0 < v < n:
                return _invalid(query_type, "group_distribution_removal", epsilon, "average query requires 0 < group_size < n")
            if t_values is None:
                return _missing_t(query_type, "group_distribution_removal", epsilon)
            numerator = max(v * abs(u - t) for u in Gamma.support for t in t_values)
            theta = numerator / (n * (epsilon + log(n / (n - v))))
        else:
            return _invalid(query_type, "group_distribution_removal", epsilon, f"unknown query type: {query_type}")

        return ThetaResult(
            method="ours_group_distribution_removal_pointwise",
            query_type=query_type,
            secret_type="group_distribution_removal",
            epsilon=epsilon,
            theta=float(theta),
            metadata={"Gamma": Gamma.name, "n": n, "group_size": v},
        )

    @staticmethod
    def group_removal_relaxed(
        query_type: str,
        Gamma: Distribution,
        epsilon: float,
        *,
        n: int | None = None,
        group_size: int = 1,
        t_values: Iterable[float] | None = None,
    ) -> ThetaResult:

        v = group_size
        if query_type in ("sum", "count"):
            max_displacement = Gamma.max_abs_support
            if max_displacement == 0:
                theta = 0.0
            else:
                theta = _solve_theta_for_expectation(
                    lambda candidate: sum(
                        prob * exp(abs(value) / candidate)
                        for value, prob in Gamma.pairs()
                    ),
                    exp(epsilon),
                    lower=1e-12,
                    upper=max(max_displacement / epsilon, 1.0),
                )
        elif query_type == "average":
            if n is None:
                return _invalid(query_type, "group_distribution_removal", epsilon, "average query requires n")
            if not 0 < v < n:
                return _invalid(query_type, "group_distribution_removal", epsilon, "average query requires 0 < group_size < n")
            if t_values is None:
                return _missing_t(query_type, "group_distribution_removal", epsilon)
            t_tuple = tuple(t_values)
            max_displacement = max(v * abs(u - t) / n for u in Gamma.support for t in t_tuple)
            if max_displacement == 0:
                theta = 0.0
            else:
                jacobian = (n - v) / n
                theta = _solve_theta_for_expectation(
                    lambda candidate: max(
                        sum(
                            prob * jacobian * exp(v * abs(u - t) / (n * candidate))
                            for u, prob in Gamma.pairs()
                        )
                        for t in t_tuple
                    ),
                    exp(epsilon),
                    lower=1e-12,
                    upper=max(max_displacement / (epsilon + log(n / (n - v))), 1.0),
                )
        else:
            return _invalid(query_type, "group_distribution_removal", epsilon, f"unknown query type: {query_type}")

        return ThetaResult(
            method="ours_group_distribution_removal_relaxed",
            query_type=query_type,
            secret_type="group_distribution_removal",
            epsilon=epsilon,
            theta=float(theta),
            metadata={"Gamma": Gamma.name, "n": n, "group_size": v},
        )

    @staticmethod
    def group_change_coupling(
        query_type: str,
        Gamma: Distribution,
        Psi: Distribution,
        epsilon: float,
        *,
        n: int | None = None,
        group_size: int = 1,
    ) -> ThetaResult:

        coupling = Gamma.monotone_coupling(Psi)
        displacement = max((abs(u - w) for u, w, mass in coupling if mass > 0), default=0.0)
        if query_type in ("sum", "count"):
            theta = displacement / epsilon
        elif query_type == "average":
            if n is None:
                return _invalid(query_type, "group_distribution_change", epsilon, "average query requires n")
            theta = group_size * displacement / (n * epsilon)
        else:
            return _invalid(query_type, "group_distribution_change", epsilon, f"unknown query type: {query_type}")

        return ThetaResult(
            method="ours_group_distribution_change_coupling",
            query_type=query_type,
            secret_type="group_distribution_change",
            epsilon=epsilon,
            theta=float(theta),
            metadata={
                "Gamma": Gamma.name,
                "Psi": Psi.name,
                "n": n,
                "group_size": group_size,
                "coupling_size": len(coupling),
            },
        )

    @staticmethod
    def group_change_relaxed(
        query_type: str,
        Gamma: Distribution,
        Psi: Distribution,
        epsilon: float,
        *,
        n: int | None = None,
        group_size: int = 1,
    ) -> ThetaResult:

        if query_type == "average" and n is None:
            return _invalid(query_type, "group_distribution_change", epsilon, "average query requires n")
        if query_type not in ("sum", "count", "average"):
            return _invalid(query_type, "group_distribution_change", epsilon, f"unknown query type: {query_type}")

        coupling = Gamma.monotone_coupling(Psi)
        psi_mass = {value: prob for value, prob in Psi.pairs()}
        conditional: dict[float, list[tuple[float, float]]] = {}
        for u, w, mass in coupling:
            if mass <= 0:
                continue
            conditional.setdefault(w, []).append((u, mass / psi_mass[w]))

        max_displacement = max((abs(u - w) for u, w, mass in coupling if mass > 0), default=0.0)
        if max_displacement == 0:
            theta = 0.0
        else:
            if query_type in ("sum", "count"):
                scale = 1.0
            else:
                scale = group_size / n
            theta = _solve_theta_for_expectation(
                lambda candidate: max(
                    sum(prob * exp(scale * abs(u - w) / candidate) for u, prob in entries)
                    for w, entries in conditional.items()
                ),
                exp(epsilon),
                lower=1e-12,
                upper=max(scale * max_displacement / epsilon, 1.0),
            )

        return ThetaResult(
            method="ours_group_distribution_change_relaxed",
            query_type=query_type,
            secret_type="group_distribution_change",
            epsilon=epsilon,
            theta=float(theta),
            metadata={
                "Gamma": Gamma.name,
                "Psi": Psi.name,
                "n": n,
                "group_size": group_size,
                "coupling_size": len(coupling),
            },
        )

    @staticmethod
    def group_attendance_average_removal_relaxed(
        Gamma_components: Iterable[tuple[int, float, Distribution]],
        epsilon: float,
        *,
        n: int,
        group_size: int,
        t_values: Iterable[float],
    ) -> ThetaResult:

        components = tuple(Gamma_components)
        t_tuple = tuple(t_values)
        outside_count = n - group_size
        max_displacement = max(
            (
                0.0
                if present_count == 0
                else present_count * abs(u - t) / (outside_count + present_count)
            )
            for present_count, component_weight, distribution in components
            if component_weight > 0
            for u in distribution.support
            for t in t_tuple
        )
        if max_displacement == 0:
            theta = 0.0
        else:
            theta = _solve_theta_for_expectation(
                lambda candidate: max(
                    sum(
                        component_weight
                        * prob
                        * (
                            1.0
                            if present_count == 0
                            else outside_count / (outside_count + present_count)
                        )
                        * exp(
                            (
                                0.0
                                if present_count == 0
                                else present_count * abs(u - t) / ((outside_count + present_count) * candidate)
                            )
                        )
                        for present_count, component_weight, distribution in components
                        for u, prob in distribution.pairs()
                    )
                    for t in t_tuple
                ),
                exp(epsilon),
                lower=1e-12,
                upper=max(max_displacement / epsilon, 1.0),
            )

        return ThetaResult(
            method="ours_group_distribution_removal_relaxed",
            query_type="average",
            secret_type="group_distribution_removal",
            epsilon=epsilon,
            theta=float(theta),
            metadata={
                "n": n,
                "group_size": group_size,
                "attendance_components": len(components),
                "attendance_average_scale": "present_count",
                "attendance_average_denominator": "outside_count_plus_present_count",
            },
        )

    @staticmethod
    def group_attendance_average_change_relaxed(
        Gamma_components: Iterable[tuple[int, float, Distribution]],
        Psi_components: Iterable[tuple[int, float, Distribution]],
        epsilon: float,
        *,
        n: int,
        group_size: int,
    ) -> ThetaResult:

        outside_count = n - group_size
        gamma_by_count = {present_count: (weight, distribution) for present_count, weight, distribution in Gamma_components}
        psi_by_count = {present_count: (weight, distribution) for present_count, weight, distribution in Psi_components}
        coupling: list[tuple[float, float, float, float]] = []
        psi_mass: dict[float, float] = {}
        for present_count, (gamma_weight, Gamma) in gamma_by_count.items():
            if present_count not in psi_by_count:
                continue
            psi_weight, Psi = psi_by_count[present_count]
            component_weight = min(gamma_weight, psi_weight)
            if component_weight <= 0:
                continue
            scale = 0.0 if present_count == 0 else present_count / (outside_count + present_count)
            for u, w, mass in Gamma.monotone_coupling(Psi):
                weighted_mass = component_weight * mass
                if weighted_mass <= 0:
                    continue
                coupling.append((u, w, weighted_mass, scale))
                psi_mass[w] = psi_mass.get(w, 0.0) + weighted_mass

        conditional: dict[float, list[tuple[float, float, float]]] = {}
        for u, w, mass, scale in coupling:
            conditional.setdefault(w, []).append((u, mass / psi_mass[w], scale))

        max_displacement = max((scale * abs(u - w) for u, w, mass, scale in coupling if mass > 0), default=0.0)
        if max_displacement == 0:
            theta = 0.0
        else:
            theta = _solve_theta_for_expectation(
                lambda candidate: max(
                    sum(prob * exp(scale * abs(u - w) / candidate) for u, prob, scale in entries)
                    for w, entries in conditional.items()
                ),
                exp(epsilon),
                lower=1e-12,
                upper=max(max_displacement / epsilon, 1.0),
            )

        return ThetaResult(
            method="ours_group_distribution_change_relaxed",
            query_type="average",
            secret_type="group_distribution_change",
            epsilon=epsilon,
            theta=float(theta),
            metadata={
                "n": n,
                "group_size": group_size,
                "attendance_components": len(gamma_by_count),
                "coupling_size": len(coupling),
                "attendance_average_scale": "present_count",
                "attendance_average_denominator": "outside_count_plus_present_count",
            },
        )

def _solve_theta_for_expectation(fn, target: float, *, lower: float, upper: float) -> float:
    while fn(upper) > target:
        upper *= 2
    lo = lower
    hi = upper
    for _ in range(100):
        mid = (lo + hi) / 2
        if fn(mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def _invalid(query_type: str, secret_type: str, epsilon: float, reason: str) -> ThetaResult:
    return invalid_result(
        method=DistributionSecretMechanism.method_name,
        query_type=query_type,
        secret_type=secret_type,
        epsilon=epsilon,
        reason=reason,
    )


def _missing_t(query_type: str, secret_type: str, epsilon: float) -> ThetaResult:
    return _invalid(query_type, secret_type, epsilon, "this formula requires finite t_values for the supremum over t")
