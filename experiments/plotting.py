from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


LINE_STYLES = {
    "sum": {"color": "#000000", "linestyle": "-", "alpha": 0.42},
    "count": {"color": "#0072B2", "linestyle": "--", "alpha": 0.68},
    "average": {"color": "#D55E00", "linestyle": "-.", "alpha": 0.72},
    "Closed-form": {"color": "#000000", "linestyle": "-", "alpha": 0.78},
    "Mean relaxation": {"color": "#D55E00", "linestyle": "--", "alpha": 0.78},
}
QUERY_DRAW_ORDER = {"sum": 0, "count": 1, "average": 2}
SERIES_DRAW_ORDER = {
    **QUERY_DRAW_ORDER,
    "Closed-form": 10,
    "Mean relaxation": 11,
}

METHOD_LABELS = {
    "ours_distribution_change_coupling": "Closed-form",
    "ours_distribution_removal_pointwise": "Closed-form",
    "ours_distribution_change_relaxed_sum": "Mean relaxation",
    "ours_distribution_removal_moment": "Mean relaxation",
    "ours_group_distribution_change_coupling": "Closed-form",
    "ours_group_distribution_removal_pointwise": "Closed-form",
    "ours_group_distribution_change_relaxed": "Mean relaxation",
    "ours_group_distribution_removal_relaxed": "Mean relaxation",
}


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def plot_theta(
    path: str | Path,
    output: str | Path,
    *,
    query_type: str | None = None,
    query_types: list[str] | None = None,
    secret_type: str | None = None,
    method: str | None = None,
    methods: list[str] | None = None,
    series_metadata_key: str | None = None,
    dataset: str | None = None,
    mode: str | None = None,
    tex_output: str | Path | None = None,
) -> None:
    rows = [row for row in read_jsonl(path) if row.get("valid") and row.get("theta") is not None]
    if query_type is not None:
        rows = [row for row in rows if row.get("query_type") == query_type]
    if query_types is not None:
        wanted_queries = set(query_types)
        rows = [row for row in rows if row.get("query_type") in wanted_queries]
    if secret_type is not None:
        rows = [row for row in rows if row.get("secret_type") == secret_type]
    if method is not None:
        rows = [row for row in rows if row.get("method") == method]
    if methods is not None:
        wanted_methods = set(methods)
        rows = [row for row in rows if row.get("method") in wanted_methods]
    if dataset is not None:
        rows = [row for row in rows if row.get("metadata", {}).get("dataset") == dataset]
    if mode is not None:
        rows = [row for row in rows if row.get("metadata", {}).get("mode") == mode]

    if not rows:
        raise ValueError("no valid rows matched the requested plot filters")

    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        label = _label_for_row(
            row,
            method=method,
            secret_type=secret_type,
            query_type=query_type,
            series_metadata_key=series_metadata_key,
        )
        series[label].append((float(row["epsilon"]), float(row["theta"])))

    _apply_conference_style()
    plt.figure(figsize=(6.2, 4.2))
    for label, points in sorted(series.items(), key=lambda item: SERIES_DRAW_ORDER.get(item[0], 99)):
        points.sort()
        style = LINE_STYLES.get(label, {})
        plt.plot(
            [x for x, _ in points],
            [y for _, y in points],
            label=label,
            linewidth=3.2,
            marker=None,
            solid_capstyle="round",
            dash_capstyle="round",
            **style,
        )
    plt.xlabel(r"Privacy budget $\epsilon$")
    plt.ylabel(r"Noise parameter $\theta$")
    plt.legend(frameon=False, ncol=2)
    plt.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.35)
    plt.tick_params(direction="in", top=True, right=True)
    plt.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output)
    tex_path = _tex_output_path(output, tex_output)
    if tex_path is not None:
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import tikzplotlib

            tikzplotlib.save(str(tex_path))
        except ImportError as exc:
            raise RuntimeError("tikzplotlib is required to save .tex plots") from exc
    plt.close()


def _label_for_row(
    row: dict,
    *,
    method: str | None,
    secret_type: str | None,
    query_type: str | None,
    series_metadata_key: str | None,
) -> str:
    if series_metadata_key is not None:
        metadata = row.get("metadata", {})
        if series_metadata_key in metadata:
            return str(metadata[series_metadata_key])
    query = row["query_type"]
    row_method = row["method"]
    row_secret = row["secret_type"]
    if method is not None and secret_type is not None:
        return query
    if query_type is not None and secret_type is not None:
        return _method_label(row_method)
    if secret_type is not None:
        return f"{_method_label(row_method)}:{query}"
    if method is not None:
        return f"{query}:{row_secret}"
    return f"{_method_label(row_method)}:{query}:{row_secret}"


def _method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _apply_conference_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--query-type", default=None)
    parser.add_argument("--queries", default=None, help="Comma-separated query types to plot together")
    parser.add_argument("--secret-type", default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--methods", default=None, help="Comma-separated methods to keep")
    parser.add_argument("--series-metadata-key", default=None, help="Use this metadata field as the plotted series label")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--mode", default=None)
    parser.add_argument("--tex-output", default=None, help="Optional TikZ/PGFPlots .tex output path. Defaults to output stem when output is .pdf")
    args = parser.parse_args()
    query_types = None
    if args.queries:
        query_types = [item.strip() for item in args.queries.split(",") if item.strip()]
    methods = None
    if args.methods:
        methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    plot_theta(
        args.input,
        args.output,
        query_type=args.query_type,
        query_types=query_types,
        secret_type=args.secret_type,
        method=args.method,
        methods=methods,
        series_metadata_key=args.series_metadata_key,
        dataset=args.dataset,
        mode=args.mode,
        tex_output=args.tex_output,
    )


def _tex_output_path(output: str | Path, tex_output: str | Path | None) -> Path | None:
    if tex_output:
        return Path(tex_output)
    output_path = Path(output)
    if output_path.suffix.lower() == ".pdf":
        return output_path.with_suffix(".tex")
    return None


if __name__ == "__main__":
    main()
