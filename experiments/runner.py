from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import load_uci_experiment_data
from ..distributions import Distribution, convolve_many
from ..mechanisms import DeterministicMechanism, DistributionSecretMechanism


def run(args: argparse.Namespace) -> list[dict]:
    data = load_uci_experiment_data(args.dataset, args.mode)
    epsilons = np.linspace(args.eps_start, args.eps_end, args.eps_count)
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    queries = [item.strip() for item in args.queries.split(",") if item.strip()]
    rows: list[dict] = []

    count_semantics = getattr(args, "count_semantics", "value")
    count_target = getattr(args, "count_target", None)
    for epsilon in epsilons:
        if "distribution_relaxation" in methods:
            for query in queries:
                rows.extend(
                    _distribution_relaxation_rows(
                        query=query,
                        epsilon=float(epsilon),
                        data=data,
                        n=args.usernum,
                        count_semantics=count_semantics,
                        count_target=count_target,
                    )
                )

        if "group_distribution" in methods:
            for query in queries:
                rows.extend(
                    _group_distribution_rows(
                        query=query,
                        epsilon=float(epsilon),
                        data=data,
                        n=args.usernum,
                        group_size=args.group_size,
                        count_semantics=count_semantics,
                        count_target=count_target,
                    )
                )

        if "group_distribution_attendance" in methods:
            probability_sets = _parse_attendance_probability_sets(
                getattr(args, "attendance_prob_sets", ""),
                _effective_group_size(args.usernum, args.group_size),
            )
            for query in queries:
                rows.extend(
                    _group_distribution_attendance_rows(
                        query=query,
                        epsilon=float(epsilon),
                        data=data,
                        n=args.usernum,
                        group_size=args.group_size,
                        probability_sets=probability_sets,
                        count_semantics=count_semantics,
                        count_target=count_target,
                    )
                )

        if "deterministic" in methods:
            for query in queries:
                rows.extend(
                    _deterministic_rows(
                        query=query,
                        epsilon=float(epsilon),
                        data=data,
                        n=args.usernum,
                        v=args.group_size,
                        count_semantics=count_semantics,
                        count_target=count_target,
                    )
                )

    for row in rows:
        row.setdefault("metadata", {})
        row["metadata"] = {
            **row["metadata"],
            "dataset": data.dataset_name,
            "mode": args.mode,
            "labels": data.labels,
            "count_semantics": count_semantics,
        }

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return rows


def _group_distribution_attendance_rows(
    *,
    query: str,
    epsilon: float,
    data,
    n: int,
    group_size: int,
    probability_sets: list[tuple[float, ...]],
    count_semantics: str,
    count_target: float | None,
) -> list[dict]:
    group_size = _effective_group_size(n, group_size)
    P, Q, others, query_metadata = _query_context(
        query=query,
        data=data,
        count_semantics=count_semantics,
        count_target=count_target,
    )
    other_sum = convolve_many(others) if others else None
    aggregate = "average" if query == "average" else "sum"
    t_support = (
        other_sum.support
        if other_sum is not None
        else tuple(sorted(set(P.support) | set(Q.support)))
    )

    rows: list[dict] = []
    for probabilities in probability_sets:
        label = _attendance_probability_label(probabilities)
        Gamma_components = _group_attendance_aggregate_components(
            P,
            probabilities,
            aggregate=aggregate,
            name_prefix=f"Gamma_{P.name}_{label}",
        )
        Psi_components = _group_attendance_aggregate_components(
            Q,
            probabilities,
            aggregate=aggregate,
            name_prefix=f"Psi_{Q.name}_{label}",
        )
        Gamma = _mix_attendance_components(Gamma_components, name=f"Gamma_{P.name}_{label}")
        Psi = _mix_attendance_components(Psi_components, name=f"Psi_{Q.name}_{label}")
        if query == "average":
            results = [
                DistributionSecretMechanism.group_attendance_average_change_relaxed(
                    Gamma_components,
                    Psi_components,
                    epsilon,
                    n=n,
                    group_size=group_size,
                ),
                DistributionSecretMechanism.group_attendance_average_removal_relaxed(
                    Gamma_components,
                    epsilon,
                    n=n,
                    group_size=group_size,
                    t_values=t_support,
                ),
            ]
        else:
            results = [
                DistributionSecretMechanism.group_change_relaxed(
                    query,
                    Gamma,
                    Psi,
                    epsilon,
                    n=n,
                    group_size=group_size,
                ),
                DistributionSecretMechanism.group_removal_relaxed(
                    query,
                    Gamma,
                    epsilon,
                    n=n,
                    group_size=group_size,
                    t_values=t_support,
                ),
            ]
        for result in results:
            row = result.to_dict()
            row.setdefault("metadata", {})
            row["metadata"] = {
                **row["metadata"],
                **query_metadata,
                "experiment": "group_distribution_attendance",
                "comparison": "attendance_probability_relaxation",
                "attendance_probability_set": list(probabilities),
                "attendance_probability_label": label,
                "group_distribution_mixture": "attendance_subset_mixture",
                "group_distribution_aggregate": aggregate,
                "group_gamma_support_size": len(Gamma.support),
                "group_psi_support_size": len(Psi.support),
                "attendance_component_count": len(Gamma_components),
            }
            if query == "average":
                row["metadata"]["group_average_attendance_semantics"] = "present_users_define_average"
            rows.append(row)
    return rows


def _group_distribution_rows(
    *,
    query: str,
    epsilon: float,
    data,
    n: int,
    group_size: int,
    count_semantics: str,
    count_target: float | None,
) -> list[dict]:
    group_size = _effective_group_size(n, group_size)
    Gamma, Psi, other_sum, query_metadata = _group_distribution_context(
        query=query,
        data=data,
        n=n,
        group_size=group_size,
        count_semantics=count_semantics,
        count_target=count_target,
    )
    t_support = (
        other_sum.support
        if other_sum is not None
        else tuple(sorted(set(Gamma.support) | set(Psi.support)))
    )

    results = [
        DistributionSecretMechanism.group_change_coupling(
            query,
            Gamma,
            Psi,
            epsilon,
            n=n,
            group_size=group_size,
        ),
        DistributionSecretMechanism.group_change_relaxed(
            query,
            Gamma,
            Psi,
            epsilon,
            n=n,
            group_size=group_size,
        ),
        DistributionSecretMechanism.group_removal_pointwise(
            query,
            Gamma,
            epsilon,
            n=n,
            group_size=group_size,
            t_values=t_support,
        ),
        DistributionSecretMechanism.group_removal_relaxed(
            query,
            Gamma,
            epsilon,
            n=n,
            group_size=group_size,
            t_values=t_support,
        ),
    ]
    rows: list[dict] = []
    for result in results:
        row = result.to_dict()
        row.setdefault("metadata", {})
        row["metadata"] = {
            **row["metadata"],
            **query_metadata,
            "experiment": "group_distribution",
        }
        rows.append(row)
    return rows


def _distribution_relaxation_rows(
    *,
    query: str,
    epsilon: float,
    data,
    n: int,
    count_semantics: str,
    count_target: float | None,
) -> list[dict]:
    P, Q, others, query_metadata = _query_context(
        query=query,
        data=data,
        count_semantics=count_semantics,
        count_target=count_target,
    )
    other_sum = convolve_many(others) if others else None
    t_support = (
        other_sum.support
        if other_sum is not None
        else tuple(sorted(set(P.support) | set(Q.support)))
    )

    results = [
        DistributionSecretMechanism.change_coupling(
            query,
            P,
            Q,
            epsilon,
            n=n,
            t_values=t_support,
        ),
        DistributionSecretMechanism.change_relaxed_sum(
            P,
            Q,
            epsilon,
            query_type=query,
            n=n,
        ),
        DistributionSecretMechanism.removal_pointwise(
            query,
            P,
            epsilon,
            n=n,
            t_values=t_support,
        ),
        DistributionSecretMechanism.removal_moment_sum(
            P,
            epsilon,
            query_type=query,
            n=n,
            t_values=t_support,
        ),
    ]

    rows: list[dict] = []
    for result in results:
        row = result.to_dict()
        row.setdefault("metadata", {})
        row["metadata"] = {
            **row["metadata"],
            **query_metadata,
            "experiment": "distribution_relaxation",
            "comparison": "closed_form_vs_mean_relaxation",
        }
        rows.append(row)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adult", choices=["adult", "student_performance", "heart_disease"])
    parser.add_argument("--mode", default="Original", choices=["Original"])
    parser.add_argument("--methods", default="deterministic,distribution_relaxation,group_distribution,group_distribution_attendance")
    parser.add_argument("--queries", default="sum,count,average")
    parser.add_argument("--eps-start", type=float, default=0.1)
    parser.add_argument("--eps-end", type=float, default=1.0)
    parser.add_argument("--eps-count", type=int, default=50)
    parser.add_argument("--usernum", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument(
        "--attendance-prob-sets",
        default="1,1,1;0.8,0.8,0.8;0.5,0.5,0.5;0.1,0.1,0.1;0.9,0.5,0.1",
        help="Semicolon-separated attendance probability sets, e.g. '1,1,1;0.5,0.5,0.5;0.9,0.5,0.1'. A single value is repeated to group-size.",
    )
    parser.add_argument("--count-semantics", choices=["value", "match"], default="value")
    parser.add_argument("--count-target", type=float, default=None, help="Attribute value to count as a match; defaults to the marginal mode")
    parser.add_argument("--output", default="")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    rows = run(args)
    if not args.output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))


def _deterministic_rows(*, query: str, epsilon: float, data, n: int, v: int, count_semantics: str = "value", count_target: float | None = None) -> list[dict]:
    if query == "count" and count_semantics == "match":
        target = count_target if count_target is not None else _default_count_target(data)
        return _deterministic_match_count_rows(epsilon=epsilon, data=data, n=n, v=v, target=target)

    support = _positive_support(data)
    low = min(support)
    high = max(support)
    if len(support) == 1:
        mid = low
    else:
        mid = support[1]
    t_values = support
    v = min(max(v, 1), max(n - 1, 1))

    results = [
        DeterministicMechanism.single_change(
            query, epsilon, low, high, n=n, t_values=t_values
        ),
        DeterministicMechanism.single_removal(
            query, epsilon, low, n=n, t_values=t_values
        ),
        DeterministicMechanism.group_change(
            query, epsilon, low, high, n=n, v=v, t_values=t_values
        ),
        DeterministicMechanism.group_removal(
            query, epsilon, low, n=n, v=v, t_values=t_values
        ),
        DeterministicMechanism.couple_change(
            query, epsilon, low, low, high, high, n=n, t_values=t_values
        ),
        DeterministicMechanism.couple_swap(
            query, epsilon, high, low, n=n, t_values=t_values
        ),
        DeterministicMechanism.couple_change_removal(
            query, epsilon, low, mid, high, n=n, t_values=t_values
        ),
    ]

    rows: list[dict] = []
    for result in results:
        row = result.to_dict()
        row.setdefault("metadata", {})
        row["metadata"] = {
            **row["metadata"],
            "deterministic_support": support,
            "support_encoding": "positive_category_index",
            "group_size": v,
        }
        rows.append(row)
    return rows


def _deterministic_match_count_rows(*, epsilon: float, data, n: int, v: int, target: float) -> list[dict]:
    support = [0.0, 1.0]
    t_values = support
    v = min(max(v, 1), max(n - 1, 1))
    query = "count"
    results = [
        DeterministicMechanism.single_change(query, epsilon, 1.0, 0.0, n=n, t_values=t_values),
        DeterministicMechanism.single_removal(query, epsilon, 1.0, n=n, t_values=t_values),
        DeterministicMechanism.group_change(query, epsilon, 1.0, 0.0, n=n, v=v, t_values=t_values),
        DeterministicMechanism.group_removal(query, epsilon, 1.0, n=n, v=v, t_values=t_values),
        DeterministicMechanism.couple_change(query, epsilon, 1.0, 1.0, 0.0, 0.0, n=n, t_values=t_values),
        DeterministicMechanism.couple_swap(query, epsilon, 1.0, 0.0, n=n, t_values=t_values),
        DeterministicMechanism.couple_change_removal(query, epsilon, 1.0, 1.0, 0.0, n=n, t_values=t_values),
    ]

    rows: list[dict] = []
    for result in results:
        row = result.to_dict()
        row.setdefault("metadata", {})
        row["metadata"] = {
            **row["metadata"],
            "deterministic_support": support,
            "support_encoding": "match_indicator",
            "group_size": v,
            "count_semantics": "match",
            "count_target": target,
            "count_target_label": _target_label(data, target),
        }
        rows.append(row)
    return rows


def _positive_support(data) -> list[float]:
    raw_support = sorted(set(data.P.support) | set(data.Q.support))
    shift = 1 - min(raw_support) if min(raw_support) <= 0 else 0
    return [float(value + shift) for value in raw_support]


def _query_context(*, query: str, data, count_semantics: str, count_target: float | None):
    if query != "count" or count_semantics != "match":
        return data.P, data.Q, data.others, {}

    target = count_target if count_target is not None else _default_count_target(data)
    P = _match_distribution(data.P, target, name=f"{data.P.name}_match")
    Q = _match_distribution(data.Q, target, name=f"{data.Q.name}_match")
    others = [
        _match_distribution(other, target, name=f"{other.name}_match")
        for other in data.others
    ]
    label = _target_label(data, target)
    metadata = {
        "count_semantics": "match",
        "count_target": target,
        "count_target_label": label,
    }
    return P, Q, others, metadata


def _group_distribution_context(
    *,
    query: str,
    data,
    n: int,
    group_size: int,
    count_semantics: str,
    count_target: float | None,
):
    P, Q, others, query_metadata = _query_context(
        query=query,
        data=data,
        count_semantics=count_semantics,
        count_target=count_target,
    )
    aggregate = "average" if query == "average" else "sum"
    Gamma = _group_aggregate_distribution(P, group_size, aggregate=aggregate, name=f"Gamma_{P.name}_v{group_size}")
    Psi = _group_aggregate_distribution(Q, group_size, aggregate=aggregate, name=f"Psi_{Q.name}_v{group_size}")
    other_sum = convolve_many(others) if others else None

    metadata = {
        **query_metadata,
        "group_size": group_size,
        "group_distribution_aggregate": aggregate,
        "group_gamma_support_size": len(Gamma.support),
        "group_psi_support_size": len(Psi.support),
    }
    if group_size != n:
        metadata["outside_group_size"] = n - group_size
    return Gamma, Psi, other_sum, metadata


def _group_aggregate_distribution(
    distribution: Distribution,
    group_size: int,
    *,
    aggregate: str,
    name: str,
) -> Distribution:
    group_sum = convolve_many([distribution] * group_size)
    if aggregate == "sum":
        return Distribution.from_pairs(group_sum.pairs(), name=name)
    if aggregate == "average":
        return group_sum.scale(1 / group_size, name=name)
    raise ValueError(f"unknown group aggregate: {aggregate}")


def _group_attendance_aggregate_components(
    distribution: Distribution,
    probabilities: tuple[float, ...],
    *,
    aggregate: str,
    name_prefix: str,
) -> list[tuple[int, float, Distribution]]:
    group_size = len(probabilities)
    weights_by_count: dict[int, float] = {}
    for mask in range(1 << group_size):
        subset_weight = 1.0
        present_count = 0
        for index, probability in enumerate(probabilities):
            if mask & (1 << index):
                subset_weight *= probability
                present_count += 1
            else:
                subset_weight *= 1 - probability
        if subset_weight <= 0:
            continue
        weights_by_count[present_count] = weights_by_count.get(present_count, 0.0) + subset_weight

    components: list[tuple[int, float, Distribution]] = []
    for present_count, subset_weight in sorted(weights_by_count.items()):
        if present_count == 0:
            subset_distribution = Distribution.point_mass(0.0, name=f"{name_prefix}_b0")
        else:
            subset_distribution = convolve_many([distribution] * present_count)
        if aggregate == "average" and present_count > 0:
            subset_distribution = subset_distribution.scale(1 / present_count, name=f"{name_prefix}_b{present_count}")
        elif aggregate == "average":
            subset_distribution = Distribution.point_mass(0.0, name=f"{name_prefix}_b0")
        elif aggregate == "sum" and present_count > 0:
            subset_distribution = Distribution.from_pairs(subset_distribution.pairs(), name=f"{name_prefix}_b{present_count}")
        elif aggregate != "sum":
            raise ValueError(f"unknown group aggregate: {aggregate}")

        components.append((present_count, subset_weight, subset_distribution))
    return components


def _mix_attendance_components(
    components: list[tuple[int, float, Distribution]],
    *,
    name: str,
) -> Distribution:
    masses: dict[float, float] = {}
    for _, component_weight, distribution in components:
        for value, probability in distribution.pairs():
            masses[value] = masses.get(value, 0.0) + component_weight * probability
    return Distribution.from_pairs(masses.items(), name=name, normalize=True)


def _parse_attendance_probability_sets(raw: str, group_size: int) -> list[tuple[float, ...]]:
    text = raw.strip() or "1,1,1;0.8,0.8,0.8;0.5,0.5,0.5;0.1,0.1,0.1;0.9,0.5,0.1"
    probability_sets: list[tuple[float, ...]] = []
    for chunk in text.split(";"):
        values = tuple(float(item.strip()) for item in chunk.split(",") if item.strip())
        if not values:
            continue
        if len(values) == 1:
            values = values * group_size
        if len(values) != group_size:
            raise ValueError(f"attendance probability set {values} does not match group_size={group_size}")
        if any(value < 0 or value > 1 for value in values):
            raise ValueError("attendance probabilities must be in [0, 1]")
        probability_sets.append(values)
    if not probability_sets:
        raise ValueError("at least one attendance probability set is required")
    return probability_sets


def _attendance_probability_label(probabilities: tuple[float, ...]) -> str:
    return "xi=(" + ",".join(f"{value:g}" for value in probabilities) + ")"


def _effective_group_size(n: int, group_size: int) -> int:
    return min(max(group_size, 1), max(n - 1, 1))


def _default_count_target(data) -> float:
    reference = data.others[0] if data.others else data.P
    return max(reference.pairs(), key=lambda pair: pair[1])[0]


def _match_distribution(distribution: Distribution, target: float, *, name: str | None = None) -> Distribution:
    match_prob = sum(prob for value, prob in distribution.pairs() if abs(value - target) <= 1e-12)
    return Distribution([0.0, 1.0], [1 - match_prob, match_prob], name=name or distribution.name)


def _target_label(data, target: float) -> str:
    if float(target).is_integer():
        index = int(target)
        if 0 <= index < len(data.labels):
            return data.labels[index]
    return str(target)


if __name__ == "__main__":
    main()
