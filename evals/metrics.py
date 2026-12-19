"""Pure-Python evaluation metrics, cost calculation, and CI gate checks."""

import math
from typing import Any, Mapping, Optional, Sequence

SENTIMENT_LABELS: tuple[str, ...] = ("bullish", "bearish", "neutral")


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[Optional[str]],
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> dict[str, Any]:
    """Compute per-class, macro, weighted Precision/Recall/F1, accuracy, and 3x3 confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    total = len(y_true)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    n_labels = len(labels)
    matrix = [[0 for _ in range(n_labels)] for _ in range(n_labels)]
    unmatched_predictions = 0
    correct = 0

    for truth, pred in zip(y_true, y_pred):
        if truth not in label_to_idx:
            raise ValueError(f"Unknown ground-truth label: {truth!r}")
        if pred == truth:
            correct += 1
        if pred in label_to_idx:
            matrix[label_to_idx[truth]][label_to_idx[pred]] += 1
        else:
            unmatched_predictions += 1

    per_class: dict[str, dict[str, float | int]] = {}
    supports: list[int] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for idx, label in enumerate(labels):
        tp = matrix[idx][idx]
        fp = sum(matrix[row][idx] for row in range(n_labels) if row != idx)
        # False negatives include predictions that matched another label OR failed schema/classification
        support = sum(1 for truth in y_true if truth == label)
        fn = support - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        supports.append(support)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    macro_precision = sum(precisions) / n_labels if n_labels else 0.0
    macro_recall = sum(recalls) / n_labels if n_labels else 0.0
    macro_f1 = sum(f1s) / n_labels if n_labels else 0.0

    total_support = sum(supports)
    if total_support > 0:
        weighted_precision = sum(p * s for p, s in zip(precisions, supports)) / total_support
        weighted_recall = sum(r * s for r, s in zip(recalls, supports)) / total_support
        weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / total_support
    else:
        weighted_precision = weighted_recall = weighted_f1 = 0.0

    accuracy = (correct / total) if total > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_precision, 4),
        "weighted_recall": round(weighted_recall, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "matrix": matrix,
            "unmatched_predictions": unmatched_predictions,
        },
    }


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already sorted non-empty sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def compute_latency_stats(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compute mean, p50, and p95 latency in milliseconds."""
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(float(v) for v in latencies_ms)
    mean_val = sum(ordered) / len(ordered)
    return {
        "mean_ms": round(mean_val, 2),
        "p50_ms": round(_percentile(ordered, 50.0), 2),
        "p95_ms": round(_percentile(ordered, 95.0), 2),
    }


def compute_cost_metrics(
    input_tokens: int,
    output_tokens: int,
    num_items: int,
    model: str,
    pricing_map: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Estimate token usage and USD cost per 1,000 classifications."""
    rates = pricing_map.get(model)
    pricing_found = rates is not None
    input_rate = float(rates.get("input_per_1m_usd", 0.0)) if rates else 0.0
    output_rate = float(rates.get("output_per_1m_usd", 0.0)) if rates else 0.0

    total_tokens = int(input_tokens) + int(output_tokens)
    total_cost_usd = (
        (int(input_tokens) / 1_000_000.0) * input_rate
        + (int(output_tokens) / 1_000_000.0) * output_rate
    )
    cost_per_1k_usd = (total_cost_usd / num_items * 1000.0) if num_items > 0 else 0.0

    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost_usd, 6),
        "cost_per_1k_usd": round(cost_per_1k_usd, 6),
        "pricing_known": pricing_found,
    }


def compute_baseline_diff(
    latest_metrics: Mapping[str, Any],
    baseline_metrics: Optional[Mapping[str, Any]],
) -> Optional[dict[str, float]]:
    """Compute metric deltas (latest - baseline) if a baseline exists."""
    if not baseline_metrics:
        return None
    latest_cls = latest_metrics["classification"]
    base_cls = baseline_metrics["classification"]
    latest_lat = latest_metrics["latency"]
    base_lat = baseline_metrics["latency"]
    latest_cost = latest_metrics["cost"]
    base_cost = baseline_metrics["cost"]

    return {
        "accuracy_delta": round(latest_cls["accuracy"] - base_cls["accuracy"], 4),
        "macro_f1_delta": round(latest_cls["macro_f1"] - base_cls["macro_f1"], 4),
        "weighted_f1_delta": round(latest_cls["weighted_f1"] - base_cls["weighted_f1"], 4),
        "schema_adherence_delta": round(
            latest_metrics["schema_adherence_rate"] - baseline_metrics["schema_adherence_rate"],
            4,
        ),
        "p95_latency_ms_delta": round(latest_lat["p95_ms"] - base_lat["p95_ms"], 2),
        "cost_per_1k_usd_delta": round(
            latest_cost["cost_per_1k_usd"] - base_cost["cost_per_1k_usd"],
            6,
        ),
    }


def evaluate_regression_gate(
    latest_metrics: Mapping[str, Any],
    baseline_metrics: Optional[Mapping[str, Any]],
    thresholds: Mapping[str, float],
) -> tuple[bool, list[str]]:
    """Verify CI gate thresholds and return (passed, failure_reasons)."""
    failures: list[str] = []
    macro_f1 = float(latest_metrics["classification"]["macro_f1"])
    schema_adherence = float(latest_metrics["schema_adherence_rate"])
    p95_latency = float(latest_metrics["latency"]["p95_ms"])

    min_macro_f1 = float(thresholds.get("min_macro_f1", 0.80))
    max_macro_f1_drop = float(thresholds.get("max_macro_f1_drop", 0.02))
    min_schema_adherence = float(thresholds.get("min_schema_adherence", 1.0))
    max_p95_latency_ms = float(thresholds.get("max_p95_latency_ms", 5000.0))

    if macro_f1 < min_macro_f1:
        failures.append(f"Macro F1 {macro_f1:.4f} is below floor {min_macro_f1:.4f}.")

    if baseline_metrics:
        base_f1 = float(baseline_metrics["classification"]["macro_f1"])
        drop = base_f1 - macro_f1
        if drop > max_macro_f1_drop:
            failures.append(
                f"Macro F1 dropped by {drop:.4f} ({base_f1:.4f} -> {macro_f1:.4f}), exceeding max drop {max_macro_f1_drop:.4f}."
            )

    if schema_adherence < min_schema_adherence:
        failures.append(
            f"Schema adherence {schema_adherence:.4f} is below required {min_schema_adherence:.4f}."
        )

    if p95_latency > max_p95_latency_ms:
        failures.append(
            f"p95 latency {p95_latency:.2f} ms exceeds threshold {max_p95_latency_ms:.2f} ms."
        )

    return (len(failures) == 0), failures


def format_markdown_summary(
    latest_metrics: Mapping[str, Any],
    baseline_metrics: Optional[Mapping[str, Any]] = None,
    diff: Optional[Mapping[str, float]] = None,
    failures: Optional[Sequence[str]] = None,
) -> str:
    """Format a Markdown comparison report suitable for $GITHUB_STEP_SUMMARY."""
    cls = latest_metrics["classification"]
    lat = latest_metrics["latency"]
    cost = latest_metrics["cost"]
    base_cls = baseline_metrics["classification"] if baseline_metrics else None
    base_lat = baseline_metrics["latency"] if baseline_metrics else None
    base_cost = baseline_metrics["cost"] if baseline_metrics else None

    def _fmt_row(
        name: str,
        latest_val: str,
        base_val: str = "N/A",
        delta_val: str = "N/A",
    ) -> str:
        return f"| {name} | {latest_val} | {base_val} | {delta_val} |"

    rows = [
        f"### Financial Sentiment Eval Report (`{latest_metrics['model']}`)",
        "",
        f"- **Dataset:** `{latest_metrics['dataset']}` ({latest_metrics['num_samples']} samples, dry_run={latest_metrics['dry_run']})",
        f"- **Gate Status:** {'FAILED' if failures else 'PASSED'}",
        "",
        "| Metric | Latest | Baseline | Delta |",
        "| --- | ---: | ---: | ---: |",
        _fmt_row(
            "Macro F1",
            f"{cls['macro_f1']:.4f}",
            f"{base_cls['macro_f1']:.4f}" if base_cls else "N/A",
            f"{diff['macro_f1_delta']:+.4f}" if diff else "N/A",
        ),
        _fmt_row(
            "Weighted F1",
            f"{cls['weighted_f1']:.4f}",
            f"{base_cls['weighted_f1']:.4f}" if base_cls else "N/A",
            f"{diff['weighted_f1_delta']:+.4f}" if diff else "N/A",
        ),
        _fmt_row(
            "Accuracy",
            f"{cls['accuracy']:.4f}",
            f"{base_cls['accuracy']:.4f}" if base_cls else "N/A",
            f"{diff['accuracy_delta']:+.4f}" if diff else "N/A",
        ),
        _fmt_row(
            "Schema Adherence",
            f"{latest_metrics['schema_adherence_rate']:.4f}",
            f"{baseline_metrics['schema_adherence_rate']:.4f}" if baseline_metrics else "N/A",
            f"{diff['schema_adherence_delta']:+.4f}" if diff else "N/A",
        ),
        _fmt_row(
            "Latency p50 (ms)",
            f"{lat['p50_ms']:.2f}",
            f"{base_lat['p50_ms']:.2f}" if base_lat else "N/A",
            "—",
        ),
        _fmt_row(
            "Latency p95 (ms)",
            f"{lat['p95_ms']:.2f}",
            f"{base_lat['p95_ms']:.2f}" if base_lat else "N/A",
            f"{diff['p95_latency_ms_delta']:+.2f}" if diff else "N/A",
        ),
        _fmt_row(
            "Cost / 1k (USD)",
            f"${cost['cost_per_1k_usd']:.6f}",
            f"${base_cost['cost_per_1k_usd']:.6f}" if base_cost else "N/A",
            f"{diff['cost_per_1k_usd_delta']:+.6f}" if diff else "N/A",
        ),
    ]

    if failures:
        rows.extend(["", "#### Gate Failures"])
        for reason in failures:
            rows.append(f"- {reason}")

    return "\n".join(rows) + "\n"
