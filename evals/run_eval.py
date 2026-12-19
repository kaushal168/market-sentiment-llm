"""Reproducible evaluation harness for the Google ADK financial sentiment agent."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

from evals.metrics import (
    compute_baseline_diff,
    compute_classification_metrics,
    compute_cost_metrics,
    compute_latency_stats,
    evaluate_regression_gate,
    format_markdown_summary,
)
from schemas import FinancialAnalysisResponse

DEFAULT_DATASET = REPO_ROOT / "evals" / "golden_financial_news.jsonl"
DEFAULT_PRICING = REPO_ROOT / "evals" / "pricing.json"
DEFAULT_THRESHOLDS = REPO_ROOT / "evals" / "thresholds.json"
DEFAULT_BASELINE = REPO_ROOT / "evals" / "baseline_metrics.json"
DEFAULT_OUTPUT = REPO_ROOT / "evals" / "results" / "latest_metrics.json"


def load_jsonl(path: Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    """Load JSONL evaluation examples from disk."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if "text" not in item or "label" not in item:
                raise ValueError(f"Missing 'text' or 'label' in {path} line {line_no}")
            records.append(item)
            if limit is not None and len(records) >= limit:
                break
    return records


def load_json_optional(path: Path) -> Optional[dict[str, Any]]:
    """Load a JSON file if it exists, otherwise return None."""
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _mock_predict_item(item: dict[str, Any], model: str) -> dict[str, Any]:
    """Deterministic local dry-run simulation that exercises FinancialAnalysisResponse validation."""
    start = time.perf_counter()
    payload = {
        "sentiment": item["label"],
        "confidence": 0.91,
        "rationale": f"Simulated dry-run classification for {item.get('category', 'general')} snippet.",
        "entities": item.get("expected_tickers") or [item.get("market", "GLOBAL")],
        "tickers": item.get("expected_tickers") or [],
        "exchange": "NSE" if item.get("market") == "IN" else ("NASDAQ" if item.get("market") == "US" else "GLOBAL"),
        "sector": item.get("category", "Macro"),
    }
    validated = FinancialAnalysisResponse.model_validate_json(json.dumps(payload))
    latency_ms = max((time.perf_counter() - start) * 1000.0, 1.0)
    prompt_tokens = max(220, len(item["text"].split()) * 2 + 180)
    output_tokens = 68
    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "expected": item["label"],
        "predicted": validated.sentiment,
        "schema_valid": True,
        "latency_ms": round(latency_ms, 2),
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "model": model,
        "error": None,
    }


class _RpmPacer:
    """Simple async pacer spacing request starts to stay under an RPM cap."""

    def __init__(self, rpm: float) -> None:
        self._interval_s = (60.0 / rpm) if rpm > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def wait_turn(self) -> None:
        if self._interval_s <= 0.0:
            return
        async with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self._interval_s


async def _evaluate_live(
    records: list[dict[str, Any]],
    model: str,
    concurrency: int,
    rpm: float = 0.0,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run the actual ADK Runner pipeline over all evaluation records."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService

    from agent import APP_NAME, build_agent, classify_news

    session_service = InMemorySessionService()
    adk_agent = build_agent(model=model)
    runner = Runner(agent=adk_agent, app_name=APP_NAME, session_service=session_service)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    pacer = _RpmPacer(rpm)
    total = len(records)
    completed = 0
    progress_lock = asyncio.Lock()

    if verbose:
        print(
            f"Starting live ADK eval: model={model}, samples={total}, concurrency={concurrency}, rpm={rpm or 'unlimited'}",
            flush=True,
        )

    async def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal completed
        async with semaphore:
            await pacer.wait_turn()
            start = time.perf_counter()
            try:
                res = await classify_news(
                    text=item["text"],
                    model=model,
                    runner=runner,
                    session_service=session_service,
                )
                row = {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "expected": item["label"],
                    "predicted": res.response.sentiment,
                    "schema_valid": True,
                    "latency_ms": round(res.latency_ms, 2),
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                    "model": res.model,
                    "error": None,
                }
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                row = {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "expected": item["label"],
                    "predicted": None,
                    "schema_valid": False,
                    "latency_ms": round(elapsed_ms, 2),
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "model": model,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            if verbose:
                async with progress_lock:
                    completed += 1
                    status = "OK" if row["predicted"] == row["expected"] else ("ERR" if row["error"] else "MISS")
                    print(
                        f"[{completed:>2}/{total}] {row['id']} | pred={row['predicted']} expected={row['expected']} | {row['latency_ms']:.0f} ms | {status}",
                        flush=True,
                    )
            return row

    return await asyncio.gather(*[_run_one(item) for item in records])


async def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET,
    model: Optional[str] = None,
    limit: Optional[int] = None,
    concurrency: int = 5,
    rpm: float = 0.0,
    dry_run: bool = False,
    verbose: bool = True,
    pricing_path: Path = DEFAULT_PRICING,
    thresholds_path: Path = DEFAULT_THRESHOLDS,
    baseline_path: Path = DEFAULT_BASELINE,
    output_path: Path = DEFAULT_OUTPUT,
    update_baseline: bool = False,
) -> tuple[dict[str, Any], Optional[dict[str, Any]], Optional[dict[str, float]], bool, list[str]]:
    """Execute evaluation, persist metrics, and check regression thresholds."""
    resolved_model = (model or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    records = load_jsonl(dataset_path, limit=limit)
    if not records:
        raise ValueError(f"No evaluation samples found in {dataset_path}")

    pricing_map = load_json_optional(pricing_path) or {}
    thresholds = load_json_optional(thresholds_path) or {}
    baseline_metrics = load_json_optional(baseline_path)

    if dry_run:
        item_results = [_mock_predict_item(item, resolved_model) for item in records]
    else:
        item_results = await _evaluate_live(records, resolved_model, concurrency, rpm=rpm, verbose=verbose)

    y_true = [row["expected"] for row in item_results]
    y_pred = [row["predicted"] for row in item_results]
    latencies_ms = [float(row["latency_ms"]) for row in item_results]
    schema_valid_count = sum(1 for row in item_results if row["schema_valid"])
    total_input_tokens = sum(int(row["input_tokens"]) for row in item_results)
    total_output_tokens = sum(int(row["output_tokens"]) for row in item_results)

    classification = compute_classification_metrics(y_true, y_pred)
    latency = compute_latency_stats(latencies_ms)
    cost = compute_cost_metrics(
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        num_items=len(item_results),
        model=resolved_model,
        pricing_map=pricing_map,
    )

    try:
        dataset_display = str(dataset_path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        dataset_display = str(dataset_path)

    latest_metrics: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": resolved_model,
        "dataset": dataset_display,
        "num_samples": len(item_results),
        "dry_run": dry_run,
        "schema_valid_count": schema_valid_count,
        "schema_adherence_rate": round(schema_valid_count / len(item_results), 4),
        "classification": classification,
        "latency": latency,
        "cost": cost,
        "errors": [
            {"id": row["id"], "error": row["error"]}
            for row in item_results
            if row["error"] is not None
        ],
    }

    diff = compute_baseline_diff(latest_metrics, baseline_metrics)
    passed, failures = evaluate_regression_gate(latest_metrics, baseline_metrics, thresholds)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(latest_metrics, handle, indent=2)
        handle.write("\n")

    if update_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        if passed:
            with baseline_path.open("w", encoding="utf-8") as handle:
                json.dump(latest_metrics, handle, indent=2)
                handle.write("\n")

    return latest_metrics, baseline_metrics, diff, passed, failures


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the evaluation harness."""
    parser = argparse.ArgumentParser(description="Run ADK financial sentiment evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to golden JSONL file.")
    parser.add_argument("--model", type=str, default=None, help="Gemini model name (overrides GEMINI_MODEL).")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples.")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent ADK requests.")
    parser.add_argument("--rpm", type=float, default=0.0, help="Optional requests-per-minute pacer (0 = unlimited).")
    parser.add_argument(
        "--dry-run",
        "--mock",
        dest="dry_run",
        action="store_true",
        help="Run with deterministic mocked responses (no external API calls).",
    )
    parser.add_argument("--pricing", type=Path, default=DEFAULT_PRICING, help="Path to pricing.json.")
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS, help="Path to thresholds.json.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="Path to baseline_metrics.json.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to write latest_metrics.json.")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Overwrite baseline_metrics.json with this run's metrics.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-sample live progress logs.",
    )
    parser.add_argument(
        "--check-thresholds",
        action="store_true",
        help="Exit non-zero if eval regression gate fails.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for running the evaluation suite."""
    args = parse_args(argv)
    latest, baseline, diff, passed, failures = asyncio.run(
        run_evaluation(
            dataset_path=args.dataset,
            model=args.model,
            limit=args.limit,
            concurrency=args.concurrency,
            rpm=args.rpm,
            dry_run=args.dry_run,
            verbose=not args.quiet,
            pricing_path=args.pricing,
            thresholds_path=args.thresholds,
            baseline_path=args.baseline,
            output_path=args.output,
            update_baseline=args.update_baseline,
        )
    )

    summary_md = format_markdown_summary(latest, baseline, diff, failures if args.check_thresholds else None)
    print(summary_md)
    print(f"Confusion Matrix (rows=true, cols=pred, labels={latest['classification']['confusion_matrix']['labels']}):")
    for label, row in zip(
        latest["classification"]["confusion_matrix"]["labels"],
        latest["classification"]["confusion_matrix"]["matrix"],
    ):
        print(f"  {label:>8}: {row}")

    if diff is not None:
        print("\nBaseline Diff:", json.dumps(diff, indent=2))
    else:
        print(f"\nNo baseline found at {args.baseline}. Run with --update-baseline after a live API run to establish one.")

    step_summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary_path:
        with Path(step_summary_path).open("a", encoding="utf-8") as handle:
            handle.write(summary_md)

    if args.check_thresholds and not passed:
        print("\nRegression gate FAILED:", file=sys.stderr)
        for reason in failures:
            print(f"  - {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
