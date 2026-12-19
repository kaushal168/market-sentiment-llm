"""Unit tests for the FastAPI HTTP wrapper (server.py)."""

import sys
import types as py_types

from fastapi.testclient import TestClient

from tests.test_agent_pipeline import _install_adk_stubs_if_missing

_install_adk_stubs_if_missing()

import server  # noqa: E402
from agent import ClassificationResult  # noqa: E402
from schemas import FinancialAnalysisResponse  # noqa: E402


def test_health_and_ui_endpoints(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "0")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    client = TestClient(server.app)
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {
        "status": "ok",
        "model": "gemini-3.5-flash-lite",
        "backend": "gemini_api",
    }

    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "Financial Sentiment" in ui_res.text


def test_analyze_endpoint_returns_structured_json(monkeypatch) -> None:
    async def fake_classify_news(text: str, model=None):
        return ClassificationResult(
            response=FinancialAnalysisResponse(
                sentiment="bearish",
                confidence=0.91,
                rationale="Guidance cut outweighed the quarterly EPS beat.",
                entities=["Salesforce"],
                tickers=["CRM"],
                exchange="NYSE",
                sector="Enterprise Software",
            ),
            model=model or "gemini-3.5-flash-lite",
            latency_ms=412.5,
            input_tokens=210,
            output_tokens=58,
            total_tokens=268,
            raw_text="{}",
        )

    monkeypatch.setattr(server, "classify_news", fake_classify_news)
    client = TestClient(server.app)
    res = client.post("/analyze", json={"text": "Salesforce beat EPS but cut full-year guidance."})
    assert res.status_code == 200
    body = res.json()
    assert body["analysis"]["sentiment"] == "bearish"
    assert body["analysis"]["tickers"] == ["CRM"]
    assert body["total_tokens"] == 268


def test_analyze_rejects_short_input() -> None:
    client = TestClient(server.app)
    res = client.post("/analyze", json={"text": "hi"})
    assert res.status_code == 422
