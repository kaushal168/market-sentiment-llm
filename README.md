# Financial Stock Analyst AI Microservice

[![Eval Gate](https://github.com/kaushal168/market-sentiment-llm/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/kaushal168/market-sentiment-llm/actions/workflows/eval-gate.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?logo=render&logoColor=white)](https://market-sentiment-llm.onrender.com)

A production-grade, eval-driven financial news classification microservice built with the **Google Agent Development Kit (ADK)**, **Gemini 3.x Flash** models, strict **Pydantic** structured outputs, automated CI regression gating, and a portable FastAPI + Docker runtime deployed live at **[market-sentiment-llm.onrender.com](https://market-sentiment-llm.onrender.com)**.

## Architecture & Model Migration

This service performs entity/ticker extraction, exchange disambiguation (`NSE`, `BSE`, `NASDAQ`, `NYSE`, `GLOBAL`), and market sentiment classification (`bullish`, `bearish`, `neutral`) in a single structured ADK inference call.

### Model Migration (`gemini-2.5-flash` -> `gemini-3.5-flash-lite` / `gemini-3.8-flash`)
- **Configurable model selection:** Hardcoded `gemini-2.5-flash` has been replaced by the `GEMINI_MODEL` environment variable, defaulting to `gemini-3.5-flash-lite` for high-volume, low-latency classification.
- **A/B quality/cost switching:** Set `GEMINI_MODEL=gemini-3.8-flash` (or pass `--model gemini-3.8-flash` to `evals/run_eval.py`) to benchmark higher-reasoning Flash capacity against the baseline.
- **Gemini 3.x compatibility:** All deprecated sampling parameters (`temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`) have been removed.
- **Resilience & strict contract:**
  - `schemas.py` enforces `FinancialAnalysisResponse` (`sentiment` in `{"bullish", "bearish", "neutral"}`, `confidence` float in `[0.0, 1.0]`, concise `rationale`, `entities`, `tickers`, `exchange`, `sector`).
  - `retry_policy.py` and `google.genai.types.HttpRetryOptions` on the ADK `Gemini` adapter handle transient `429 RESOURCE_EXHAUSTED` and `5xx` errors with capped exponential backoff and jitter.

**Tech Stack:**
- **Framework:** Google Agent Development Kit (`google-adk>=2.16.1`, Python 3.11+)
- **SDK:** Google GenAI (`google-genai>=3.8.0`)
- **Models:** `gemini-3.5-flash-lite` (default) / `gemini-3.8-flash`
- **Validation:** Pydantic v2 (`pydantic>=2.10.0`)
- **API & UI:** FastAPI + Uvicorn (`server.py`) & ADK CLI (`adk web`)
- **Hosting:** Render / Docker (`render.yaml`, `Dockerfile`) or Google Cloud Run (`adk deploy cloud_run`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client / UI
    participant API as FastAPI / ADK Server
    participant ADK as Google ADK Runner + Agent
    participant LLM as Gemini 3.5 Flash-Lite (GEMINI_MODEL)

    C->>API: POST /analyze (Raw Financial News)
    API->>ADK: Invoke classify_news() / financial_analyst_agent
    ADK->>LLM: Prompt + Output Schema (HttpRetryOptions 429/5xx)
    LLM-->>ADK: Structured JSON Payload
    ADK->>ADK: Validate FinancialAnalysisResponse (Pydantic v2)
    ADK-->>API: Validated JSON + Token/Latency Telemetry
    API-->>C: 200 OK
```

## Repository Structure

```text
financial-analyst-agent/
├── __init__.py                        # ADK package entrypoint (exposes agent.root_agent)
├── agent.py                           # ADK Agent, Gemini retry config, Runner classify_news()
├── schemas.py                         # Strict Pydantic v2 FinancialAnalysisResponse
├── retry_policy.py                    # Exponential backoff retry utilities (429 / 5xx)
├── server.py                          # Portable FastAPI HTTP API + interactive web UI
├── Dockerfile                         # Container image for Render / HF Spaces / Koyeb
├── render.yaml                        # Render Blueprint (free Docker web service + /health)
├── requirements.txt                   # Runtime dependencies
├── requirements-dev.txt               # Local & CI test dependencies (pytest)
├── .dockerignore                      # Excludes evals, tests, CI, and local artifacts
├── .env.example                       # Vertex AI, Gemini API, and GEMINI_MODEL config template
├── evals/
│   ├── golden_financial_news.jsonl    # 60 balanced samples (20 bullish, 20 bearish, 20 neutral)
│   ├── pricing.json                   # Per-1M token pricing for cost/1k estimation
│   ├── thresholds.json                # CI regression gate thresholds
│   ├── metrics.py                     # Precision/Recall/F1, confusion matrix, latency, cost
│   └── run_eval.py                    # ADK evaluation runner (--model, --limit, --dry-run)
├── tests/                             # Unit tests (schemas, retries, metrics, mocked ADK pipeline)
└── .github/workflows/eval-gate.yml    # PR/push pytest + live eval regression gate
```

## Local Setup & Testing

> **Note:** `google-adk>=2.16.1` requires **Python 3.11+**.

```bash
# Install runtime + test dependencies
pip install -r requirements-dev.txt

# Run unit tests (schema validation, backoff retries, eval metrics, mocked ADK pipeline)
pytest -v

# Start local ADK web UI (from parent directory or via ADK CLI)
adk web
```

## Golden Evaluation Suite (`evals/`)

`evals/golden_financial_news.jsonl` contains **60 balanced financial news snippets** (20 `bullish`, 20 `bearish`, 20 `neutral`) across US and Indian markets, including hard edge cases:
- Beat-and-lower guidance (`beat_and_lower_guidance`)
- Priced-in macro announcements (`priced_in_macro`)
- M&A acquirer vs. target dynamics (`ma_acquirer_vs_target`)
- Hedged analyst commentary (`hedged_analyst_commentary`)

### Running Evaluations Locally

```bash
# 1. Dry-run verification (no external API calls)
python evals/run_eval.py --dry-run

# 2. Live ADK evaluation & baseline creation (requires GEMINI_API_KEY and Python 3.11+)
#    Use --rpm 12 on Gemini API Free Tier (15 RPM cap) to measure true model latency without 429 backoff wait
export GOOGLE_GENAI_USE_VERTEXAI=0
export GEMINI_API_KEY="your-api-key"
python evals/run_eval.py --model gemini-3.5-flash-lite --concurrency 2 --rpm 12 --update-baseline --check-thresholds

# 3. A/B comparison against baseline using gemini-3.8-flash
python evals/run_eval.py --model gemini-3.8-flash --concurrency 2 --rpm 12 --check-thresholds
```

Outputs are written to `evals/results/latest_metrics.json` and diffed against `evals/baseline_metrics.json`.

## Evaluation Results

> Baseline metrics populated from a live 60-sample ADK run (`evals/baseline_metrics.json`, `--rpm 12`); re-run `python evals/run_eval.py --model <model>` to refresh or compare A/B models.

| Model | Macro F1 | Weighted F1 | Accuracy | Schema Adherence | Latency p50 (ms) | Latency p95 (ms) | Est. Cost / 1k (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 787.00 | 1047.48 | $0.365523 |
| `gemini-3.8-flash` | [Run evals/run_eval.py to populate] | [Run evals/run_eval.py to populate] | [Run evals/run_eval.py to populate] | [Run evals/run_eval.py to populate] | [Run evals/run_eval.py to populate] | [Run evals/run_eval.py to populate] | [Run evals/run_eval.py to populate] |

## CI Regression Gate (`.github/workflows/eval-gate.yml`)

- **`unit-tests` (every PR and push to `main`):** Installs `requirements-dev.txt` on Python 3.11, executes `pytest -v`, and verifies `python evals/run_eval.py --dry-run --limit 12`.
- **`eval-regression-gate` (same-repo PRs and `workflow_dispatch` when `secrets.GEMINI_API_KEY` is configured):** Runs `evals/run_eval.py --check-thresholds`, writes a Markdown comparison table to `$GITHUB_STEP_SUMMARY`, uploads `evals/results/latest_metrics.json`, and fails the build if:
  - **Macro F1** falls below `0.80` or drops by more than `0.02` vs. `evals/baseline_metrics.json`
  - **Schema adherence rate** is `< 1.0`
  - **p95 latency** exceeds `max_p95_latency_ms` in `evals/thresholds.json` (`5000.0` ms)

## Deployment Options

### Option 1: Render (Live Production Deployment, Free Tier)
`server.py` + `Dockerfile` + `render.yaml` expose a standalone FastAPI HTTP API (`POST /analyze`, `GET /health`) and interactive web UI (`GET /`) powered by `agent.classify_news(...)` and the Gemini Developer API (`GOOGLE_GENAI_USE_VERTEXAI=0` + `GEMINI_API_KEY`).

- **Live Web UI:** [https://market-sentiment-llm.onrender.com](https://market-sentiment-llm.onrender.com) *(free tier sleeps after 15m idle; allow ~30–60s on cold wake)*
- **Health Probe:** `curl https://market-sentiment-llm.onrender.com/health`
- **Live Inference:**
  ```bash
  curl -X POST https://market-sentiment-llm.onrender.com/analyze \
    -H "Content-Type: application/json" \
    -d '{"text":"Reliance Industries posted record quarterly Jio ARPU growth and retail EBITDA expansion on NSE."}'
  ```

To fork/redeploy via Blueprint:
1. In the [Render Dashboard](https://dashboard.render.com/), click **New → Blueprint**, connect `kaushal168/market-sentiment-llm`, and paste your `GEMINI_API_KEY` when prompted (`render.yaml` configures `plan: free`, `runtime: docker`, `healthCheckPath: /health`, and `GEMINI_MODEL=gemini-3.5-flash-lite`).
2. *(Also compatible with Hugging Face Spaces Docker SDK on port `7860` and Koyeb.)*

Run the portable server locally:
```bash
export GOOGLE_GENAI_USE_VERTEXAI=0
uvicorn server:app --host 127.0.0.1 --port 7860
```

### Option 2: Google Cloud Run (Vertex AI)

Root-level `__init__.py`, `agent.py`, and `requirements.txt` preserve full compatibility with `adk deploy cloud_run` (which generates its own ADK container and ignores the root `Dockerfile`), while `.dockerignore` keeps `evals/`, `tests/`, and `.github/` out of the container image:

```bash
adk deploy cloud_run \
  --project=PROJECT_ID \
  --region=europe-west1 \
  --service_name=sentiment-ticker-ui \
  --with_ui \
  . \
  -- \
  --set-env-vars=GEMINI_MODEL=gemini-3.5-flash-lite \
  --service-account=SERVICE_ACCOUNT \
  --allow-unauthenticated
```

## Example Output

```json
{
  "sentiment": "neutral",
  "confidence": 0.93,
  "rationale": "The announcement only schedules a board meeting to review quarterly results and discuss a potential demerger without disclosing financial terms.",
  "entities": ["Reliance Industries Limited", "SEBI"],
  "tickers": ["RELIANCE"],
  "exchange": "NSE",
  "sector": "Conglomerate"
}
```
