from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..distributions import Distribution


@dataclass(frozen=True)
class ExperimentData:
    dataset_name: str
    P: Distribution
    Q: Distribution
    others: list[Distribution] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def load_uci_experiment_data(dataset_name: str, mode: str = "Original") -> ExperimentData:
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError("ucimlrepo is required to load UCI datasets") from exc

    normalized_mode = mode.lower()
    if normalized_mode == "original":
        return _load_original(fetch_ucirepo, dataset_name)
    raise ValueError("mode must be 'Original'")


def _load_original(fetch_ucirepo, dataset_name: str) -> ExperimentData:
    if dataset_name == "adult":
        X = fetch_ucirepo(id=2).data.features
        frame = X[["race", "education"]]
        frame = frame[frame["race"].isin(["White", "Asian-Pac-Islander"])]
        return _conditional_pair(
            frame,
            dataset_name=dataset_name,
            condition_col="race",
            value_col="education",
            p_condition="White",
            q_condition="Asian-Pac-Islander",
            metadata={"uci_id": 2, "mode": "Original"},
        )

    if dataset_name == "student_performance":
        X = fetch_ucirepo(id=320).data.features
        frame = X[["higher", "age"]]
        return _conditional_pair(
            frame,
            dataset_name=dataset_name,
            condition_col="higher",
            value_col="age",
            p_condition="yes",
            q_condition="no",
            metadata={"uci_id": 320, "mode": "Original"},
        )

    if dataset_name == "heart_disease":
        X = fetch_ucirepo(id=45).data.features
        frame = X[["sex", "cp"]]
        return _conditional_pair(
            frame,
            dataset_name=dataset_name,
            condition_col="sex",
            value_col="cp",
            p_condition=1,
            q_condition=0,
            metadata={"uci_id": 45, "mode": "Original"},
        )

    raise ValueError(f"unsupported dataset: {dataset_name}")


def _conditional_pair(
    frame,
    *,
    dataset_name: str,
    condition_col: str,
    value_col: str,
    p_condition,
    q_condition,
    metadata: dict[str, Any],
) -> ExperimentData:
    labels = list(frame[value_col].dropna().unique())
    p_probs = _probabilities_for_labels(frame[frame[condition_col] == p_condition], value_col, labels)
    q_probs = _probabilities_for_labels(frame[frame[condition_col] == q_condition], value_col, labels)
    support = list(range(len(labels)))
    marginal_probs = _probabilities_for_labels(frame, value_col, labels)
    return ExperimentData(
        dataset_name=dataset_name,
        P=Distribution(support, p_probs, name=f"{p_condition}"),
        Q=Distribution(support, q_probs, name=f"{q_condition}"),
        others=[Distribution(support, marginal_probs, name="marginal_other")],
        labels=[str(label) for label in labels],
        metadata={
            **metadata,
            "condition_col": condition_col,
            "value_col": value_col,
            "P_condition": p_condition,
            "Q_condition": q_condition,
        },
    )


def _probabilities_for_labels(frame, value_col: str, labels: list) -> list[float]:
    total = len(frame)
    if total == 0:
        raise ValueError("cannot build distribution from an empty subset")
    return [(frame[value_col] == label).sum() / total for label in labels]
