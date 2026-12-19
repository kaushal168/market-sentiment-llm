"""Unit tests for evaluation metrics, golden dataset integrity, and dry-run harness."""

import asyncio
from collections import Counter
import json
from pathlib import Path

import pytest

from evals.metrics import (
    compute_baseline_diff,
    compute_classification_metrics,
    compute_cost_metrics,
    compute_latency_stats,
    evaluate_regression_gate,
    format_markdown_summary,
)
from evals.run_eval import load_jsonl, run_evaluation

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_classification_metrics_precision_recall_f1_and_confusion_matrix() -> None:
    y_true = ["bullish", "bullish", "bearish", "bearish", "neutral", "neutral"]
    y_pred = ["bullish", "neutral", "bearish", "bearish", "neutral", None]

    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert metrics["per_class"]["bullish"]["precision"] == pytest.approx(1.0)
    assert metrics["per_class"]["bullish"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["bearish"]["f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["neutral"]["precision"] == pytest.approx(0.5)
    assert metrics["per_class"]["neutral"]["recall"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"]["matrix"] == [
        [1, 0, 1],
        [0, 2, 0],
        [0, 0, 1],
    ]
    assert metrics["confusion_matrix"]["unmatched_predictions"] == 1


def test_latency_and_cost_calculations() -> None:
    lat = compute_latency_stats([100.0, 200.0, 300.0, 400.0, 1000.0])
    assert lat["mean_ms"] == pytest.approx(400.0)
    assert lat["p50_ms"] == pytest.approx(300.0)
    assert lat["p95_ms"] == pytest.approx(880.0)

    pricing = {
        "gemini-3.5-flash-lite": {"input_per_1m_usd": 0.30, "output_per_1m_usd": 2.50}
    }
    cost = compute_cost_metrics(
        input_tokens=100_000,
        output_tokens=20_000,
        num_items=60,
        model="gemini-3.5-flash-lite",
        pricing_map=pricing,
    )
    # 0.1 * 0.30 + 0.02 * 2.50 = 0.03 + 0.05 = 0.08 USD total
    assert cost["total_cost_usd"] == pytest.approx(0.08, abs=1e-6)
    assert cost["cost_per_1k_usd"] == pytest.approx(0.08 / 60 * 1000, abs=1e-6)
    assert cost["pricing_known"] is True


def test_regression_gate_checks_and_markdown_summary() -> None:
    baseline = {
        "model": "gemini-3.5-flash-lite",
        "dataset": "evals/golden_financial_news.jsonl",
        "num_samples": 60,
        "dry_run": False,
        "schema_adherence_rate": 1.0,
        "classification": {"accuracy": 0.90, "macro_f1": 0.90, "weighted_f1": 0.90},
        "latency": {"mean_ms": 400.0, "p50_ms": 380.0, "p95_ms": 700.0},
        "cost": {"cost_per_1k_usd": 0.50},
    }
    passing_latest = {
        "model": "gemini-3.5-flash-lite",
        "dataset": "evals/golden_financial_news.jsonl",
        "num_samples": 60,
        "dry_run": False,
        "schema_adherence_rate": 1.0,
        "classification": {"accuracy": 0.89, "macro_f1": 0.89, "weighted_f1": 0.89},
        "latency": {"mean_ms": 420.0, "p50_ms": 390.0, "p95_ms": 850.0},
        "cost": {"cost_per_1k_usd": 0.48},
    }
    thresholds = {
        "min_macro_f1": 0.80,
        "max_macro_f1_drop": 0.02,
        "min_schema_adherence": 1.0,
        "max_p95_latency_ms": 5000.0,
    }
    diff = compute_baseline_diff(passing_latest, baseline)
    assert diff is not None
    assert diff["macro_f1_delta"] == pytest.approx(-0.01)

    passed, failures = evaluate_regression_gate(passing_latest, baseline, thresholds)
    assert passed is True
    assert failures == []

    failing_latest = {
        "model": "gemini-3.5-flash-lite",
        "dataset": "evals/golden_financial_news.jsonl",
        "num_samples": 60,
        "dry_run": False,
        "schema_adherence_rate": 0.95,
        "classification": {"accuracy": 0.78, "macro_f1": 0.78, "weighted_f1": 0.78},
        "latency": {"mean_ms": 2000.0, "p50_ms": 1800.0, "p95_ms": 6200.0},
        "cost": {"cost_per_1k_usd": 0.52},
    }
    passed_bad, failures_bad = evaluate_regression_gate(failing_latest, baseline, thresholds)
    assert passed_bad is False
    assert len(failures_bad) == 4

    summary = format_markdown_summary(failing_latest, baseline, diff, failures_bad)
    assert "FAILED" in summary
    assert "Macro F1" in summary


def test_golden_dataset_balance_and_edge_cases() -> None:
    dataset_path = REPO_ROOT / "evals" / "golden_financial_news.jsonl"
    records = load_jsonl(dataset_path)
    assert len(records) == 60

    label_counts = Counter(row["label"] for row in records)
    assert label_counts == {"bullish": 20, "bearish": 20, "neutral": 20}

    ids = [row["id"] for row in records]
    assert len(set(ids)) == 60

    categories = {row["category"] for row in records}
    for required_edge_case in (
        "beat_and_lower_guidance",
        "priced_in_macro",
        "ma_acquirer_vs_target",
        "hedged_analyst_commentary",
    ):
        assert required_edge_case in categories


def test_eval_runner_dry_run_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "latest_metrics.json"
    latest, _, _, passed, failures = asyncio.run(
        run_evaluation(
            limit=12,
            dry_run=True,
            baseline_path=tmp_path / "missing_baseline.json",
            output_path=out_file,
        )
    )
    assert out_file.exists()
    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    assert persisted["num_samples"] == 12
    assert latest["schema_adherence_rate"] == 1.0
    assert latest["classification"]["macro_f1"] == 1.0
    assert passed is True
    assert failures == []
