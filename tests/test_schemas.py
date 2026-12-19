"""Unit tests for strict Pydantic output schemas."""

import json
import pytest
from pydantic import ValidationError

from schemas import FinancialAnalysisResponse


def test_valid_financial_analysis_response() -> None:
    payload = {
        "sentiment": "bullish",
        "confidence": 0.92,
        "rationale": "Strong revenue beat and raised data-center guidance.",
        "entities": ["Nvidia"],
        "tickers": ["NVDA"],
        "exchange": "NASDAQ",
        "sector": "Semiconductors",
    }
    parsed = FinancialAnalysisResponse.model_validate_json(json.dumps(payload))
    assert parsed.sentiment == "bullish"
    assert parsed.confidence == pytest.approx(0.92)
    assert parsed.entities == ["Nvidia"]
    assert parsed.tickers == ["NVDA"]


@pytest.mark.parametrize("bad_sentiment", ["Bullish", "POSITIVE", "mixed", ""])
def test_rejects_invalid_sentiment_values(bad_sentiment: str) -> None:
    with pytest.raises(ValidationError):
        FinancialAnalysisResponse(
            sentiment=bad_sentiment,  # type: ignore[arg-type]
            confidence=0.8,
            rationale="Valid rationale.",
            entities=["Apple"],
            tickers=["AAPL"],
            exchange="NASDAQ",
            sector="Technology",
        )


@pytest.mark.parametrize("bad_confidence", [-0.01, 1.01, 2.5, -1.0])
def test_rejects_out_of_range_confidence(bad_confidence: float) -> None:
    with pytest.raises(ValidationError):
        FinancialAnalysisResponse(
            sentiment="neutral",
            confidence=bad_confidence,
            rationale="Valid rationale.",
            entities=[],
            tickers=[],
            exchange="UNKNOWN",
            sector="Macro",
        )


@pytest.mark.parametrize("edge_confidence", [0.0, 1.0])
def test_accepts_boundary_confidence(edge_confidence: float) -> None:
    res = FinancialAnalysisResponse(
        sentiment="bearish",
        confidence=edge_confidence,
        rationale="Guidance cut outweighs EPS beat.",
        entities=["Salesforce"],
        tickers=["CRM"],
        exchange="NYSE",
        sector="Enterprise Software",
    )
    assert res.confidence == edge_confidence


def test_rejects_empty_rationale_and_normalizes_lists() -> None:
    with pytest.raises(ValidationError):
        FinancialAnalysisResponse(
            sentiment="neutral",
            confidence=0.5,
            rationale="   ",
            entities=[],
            tickers=[],
            exchange="UNKNOWN",
            sector="Macro",
        )

    res = FinancialAnalysisResponse(
        sentiment="neutral",
        confidence=0.65,
        rationale="  Routine board meeting notice.  ",
        entities=[" Reliance Industries ", "", "  "],
        tickers=None,  # type: ignore[arg-type]
        exchange="NSE",
        sector="Conglomerate",
    )
    assert res.rationale == "Routine board meeting notice."
    assert res.entities == ["Reliance Industries"]
    assert res.tickers == []
