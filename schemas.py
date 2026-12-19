"""Pydantic output schemas for the financial news sentiment agent."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

SentimentLabel = Literal["bullish", "bearish", "neutral"]
ExchangeCode = Literal["NSE", "BSE", "NASDAQ", "NYSE", "GLOBAL", "UNKNOWN"]


class FinancialAnalysisResponse(BaseModel):
    """Strict structured output returned for each financial news snippet."""

    sentiment: SentimentLabel = Field(
        description="Market sentiment classification: 'bullish', 'bearish', or 'neutral'."
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0 inclusive."
    )
    rationale: str = Field(
        description="Concise one-sentence explanation grounded strictly in the provided snippet."
    )
    entities: list[str] = Field(
        description="Companies, organizations, or macro institutions mentioned in the snippet."
    )
    tickers: list[str] = Field(
        description="Stock ticker symbols identified from context (e.g., ['NVDA'], ['RELIANCE']). Empty list if none."
    )
    exchange: ExchangeCode = Field(
        description="Primary stock exchange inferred from currency, regulator, or geography (NSE, BSE, NASDAQ, NYSE, GLOBAL, or UNKNOWN)."
    )
    sector: str = Field(
        description="Primary market sector (e.g., Semiconductors, Banking, Energy, Macro)."
    )

    @field_validator("confidence")
    @classmethod
    def validate_confidence_range(cls, value: float) -> float:
        """Ensure confidence falls strictly within [0.0, 1.0]."""
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {value}")
        return float(value)

    @field_validator("rationale")
    @classmethod
    def validate_rationale_non_empty(cls, value: str) -> str:
        """Strip whitespace and reject empty rationales."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("rationale must be a non-empty concise string")
        return cleaned

    @field_validator("entities", "tickers", mode="before")
    @classmethod
    def normalize_string_lists(cls, value: object) -> list[str]:
        """Strip whitespace and drop empty strings from entity/ticker lists."""
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("entities and tickers must be lists of strings")
        return [str(item).strip() for item in value if str(item).strip()]
