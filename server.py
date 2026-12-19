"""Portable FastAPI HTTP & UI wrapper around the Google ADK financial sentiment pipeline."""

import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from agent import classify_news, get_model_name
from retry_policy import is_transient_error
from schemas import FinancialAnalysisResponse

app = FastAPI(
    title="Financial Sentiment & Ticker ADK Service",
    version="2.0.0",
    description="Eval-driven Google ADK microservice for financial news entity extraction and sentiment classification.",
)


class AnalyzeRequest(BaseModel):
    """Input payload for financial news sentiment analysis."""

    text: str = Field(..., min_length=5, max_length=4000, description="Financial news headline or short snippet.")
    model: Optional[str] = Field(default=None, description="Optional Gemini model override (e.g., gemini-3.5-flash-lite, gemini-3.8-flash).")


class AnalyzeResponse(BaseModel):
    """Structured analysis response with inference telemetry."""

    analysis: FinancialAnalysisResponse
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int


_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Financial Sentiment ADK Microservice</title>
  <style>
    :root { color-scheme: dark; --bg: #0b1020; --card: #131a2e; --border: #253052; --text: #e8edf7; --muted: #93a1c2; --accent: #5b8cff; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 2rem 1rem; }
    .wrap { max-width: 820px; margin: 0 auto; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; margin-bottom: 1rem; }
    h1 { margin: 0 0 .4rem; font-size: 1.45rem; }
    p { margin: 0 0 1rem; color: var(--muted); font-size: .95rem; }
    textarea { width: 100%; box-sizing: border-box; min-height: 110px; background: #0d1324; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: .75rem; font: inherit; }
    .row { display: flex; gap: .6rem; flex-wrap: wrap; margin-top: .75rem; align-items: center; }
    button { background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: .6rem 1.1rem; font-weight: 600; cursor: pointer; }
    button.preset { background: #1d2745; font-weight: 500; font-size: .85rem; }
    button:disabled { opacity: .6; cursor: wait; }
    select { background: #0d1324; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: .55rem .75rem; }
    pre { background: #090e1b; border: 1px solid var(--border); border-radius: 8px; padding: 1rem; overflow-x: auto; font-size: .88rem; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Financial Sentiment &amp; Ticker ADK Microservice</h1>
      <p>Google ADK + Gemini 3.x structured classification with strict Pydantic validation.</p>
      <div class="row">
        <button class="preset" onclick="setPreset('NVDA')">US Beat &amp; Raise</button>
        <button class="preset" onclick="setPreset('CRM')">Beat-and-Lower Trap</button>
        <button class="preset" onclick="setPreset('RELIANCE')">Indian Market (NSE)</button>
        <button class="preset" onclick="setPreset('MACRO')">Priced-In Macro</button>
      </div>
      <div style="margin-top:.75rem;">
        <textarea id="newsInput" placeholder="Paste a financial news headline or snippet..."></textarea>
      </div>
      <div class="row">
        <select id="modelSelect">
          <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
          <option value="gemini-3.8-flash">gemini-3.8-flash</option>
        </select>
        <button id="runBtn" onclick="analyze()">Analyze Sentiment</button>
      </div>
    </div>
    <div class="card">
      <strong>Structured Response</strong>
      <pre id="output">Click "Analyze Sentiment" to run the ADK pipeline.</pre>
    </div>
  </div>
  <script>
    const PRESETS = {
      NVDA: "Nvidia ($NVDA) surged 6% in after-hours trading after crushing Q4 revenue estimates and raising next-quarter data center guidance.",
      CRM: "Salesforce beat Q3 EPS estimates by $0.08, but shares sank 9% after management cut full-year subscription revenue guidance.",
      RELIANCE: "Reliance Industries Limited informed SEBI and NSE that its Board of Directors will meet next Thursday to consider standalone quarterly results.",
      MACRO: "The Federal Reserve held the federal funds rate steady as universally expected, with language already priced into Treasury futures."
    };
    function setPreset(k) { document.getElementById("newsInput").value = PRESETS[k]; }
    setPreset("NVDA");
    async function analyze() {
      const btn = document.getElementById("runBtn");
      const out = document.getElementById("output");
      btn.disabled = true;
      out.textContent = "Running ADK agent...";
      try {
        const res = await fetch("/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: document.getElementById("newsInput").value,
            model: document.getElementById("modelSelect").value
          })
        });
        const data = await res.json();
        out.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        out.textContent = "Request failed: " + err;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """Serve interactive test UI."""
    return _UI_HTML


@app.get("/health")
async def health() -> dict[str, Any]:
    """Readiness probe reporting configured model and GenAI backend mode."""
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "0").strip().lower() in ("1", "true", "yes")
    return {
        "status": "ok",
        "model": get_model_name(),
        "backend": "vertexai" if use_vertex else "gemini_api",
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Run one financial news snippet through the ADK pipeline."""
    try:
        result = await classify_news(text=payload.text.strip(), model=payload.model)
    except Exception as exc:
        status = 503 if is_transient_error(exc) else 500
        raise HTTPException(status_code=status, detail=f"{type(exc).__name__}: {exc}") from exc

    return AnalyzeResponse(
        analysis=result.response,
        model=result.model,
        latency_ms=round(result.latency_ms, 2),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.total_tokens,
    )
