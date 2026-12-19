"""Google ADK financial news classification agent with strict structured output."""

from dataclasses import dataclass
import inspect
import os
import time
from typing import Any, Optional
import uuid

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from google.adk.agents import Agent
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

try:
    from .retry_policy import RETRYABLE_STATUS_CODES, RetryConfig, retry_async
    from .schemas import FinancialAnalysisResponse
except ImportError:
    from retry_policy import RETRYABLE_STATUS_CODES, RetryConfig, retry_async
    from schemas import FinancialAnalysisResponse

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
SUPPORTED_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")
APP_NAME = "financial_analyst_service"

SYSTEM_INSTRUCTION = """
You are a production Financial Analyst classification service.
Given a financial news headline or short snippet, return a strict JSON response with:
1. sentiment: "bullish", "bearish", or "neutral" reflecting the net expected market impact on the primary subject.
   - Guidance cuts or margin warnings paired with an earnings beat ("beat-and-lower") are typically bearish unless explicitly offset.
   - Widely anticipated or already priced-in macro moves with neutral forward commentary are neutral.
   - In M&A news, distinguish acquirer vs. target impact based on who is the primary subject or whether dilution/overpayment hurts the acquirer while premium lifts the target.
   - Hedged or balanced analyst commentary with offsetting positives and negatives is neutral.
2. confidence: float in [0.0, 1.0] reflecting classification certainty.
3. rationale: concise one-sentence explanation citing the decisive financial signal in the text.
4. entities: list of companies, institutions, or macro bodies named in the snippet.
5. tickers: list of resolved stock ticker symbols (e.g., ["NVDA"], ["RELIANCE"]); empty list if macro-only or unlisted.
6. exchange: primary exchange inferred from currency, regulator, or geography (NSE, BSE, NASDAQ, NYSE, GLOBAL, or UNKNOWN).
7. sector: primary market sector (e.g., Semiconductors, Banking, Energy, Macro).
""".strip()


def get_model_name(model: Optional[str] = None) -> str:
    """Resolve the Gemini model from explicit argument, GEMINI_MODEL env var, or default."""
    resolved = (model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    return resolved or DEFAULT_GEMINI_MODEL


def build_http_retry_options(config: Optional[RetryConfig] = None) -> types.HttpRetryOptions:
    """Create GenAI SDK HTTP retry options for 429 and 5xx transient errors."""
    cfg = config or RetryConfig()
    return types.HttpRetryOptions(
        attempts=cfg.max_attempts,
        initial_delay=cfg.initial_delay_s,
        max_delay=cfg.max_delay_s,
        exp_base=cfg.backoff_multiplier,
        jitter=cfg.jitter_ratio,
        http_status_codes=list(RETRYABLE_STATUS_CODES),
    )


def build_agent(
    model: Optional[str] = None,
    retry_config: Optional[RetryConfig] = None,
) -> Agent:
    """Construct the ADK Agent with strict Pydantic output and no deprecated sampling params."""
    model_name = get_model_name(model)
    gemini_model = Gemini(
        model=model_name,
        retry_options=build_http_retry_options(retry_config),
    )
    return Agent(
        model=gemini_model,
        name="financial_analyst_agent",
        description="Extracts financial entities/tickers and classifies market sentiment.",
        instruction=SYSTEM_INSTRUCTION,
        output_schema=FinancialAnalysisResponse,
    )


root_agent = build_agent()


@dataclass(frozen=True)
class ClassificationResult:
    """Result returned by running a single news snippet through the ADK pipeline."""

    response: FinancialAnalysisResponse
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    raw_text: str


def _extract_usage_tokens(event: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, output_tokens, total_tokens) from an ADK event."""
    usage = getattr(event, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    prompt = getattr(usage, "prompt_token_count", None)
    if prompt is None:
        prompt = getattr(usage, "input_tokens", 0) or 0
    output = getattr(usage, "candidates_token_count", None)
    if output is None:
        output = getattr(usage, "output_tokens", 0) or 0
    total = getattr(usage, "total_token_count", None)
    if total is None:
        total = getattr(usage, "total_tokens", None)
    if total is None:
        total = int(prompt) + int(output)
    return int(prompt), int(output), int(total)


def _extract_event_text(event: Any) -> str:
    """Extract concatenated text parts from an ADK event's content."""
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    chunks = [getattr(part, "text", "") for part in parts if getattr(part, "text", None)]
    return "".join(chunks).strip()


def parse_structured_response(raw_text: str) -> FinancialAnalysisResponse:
    """Validate raw JSON text against FinancialAnalysisResponse."""
    return FinancialAnalysisResponse.model_validate_json(raw_text)


async def classify_news(
    text: str,
    model: Optional[str] = None,
    retry_config: Optional[RetryConfig] = None,
    runner: Optional[Runner] = None,
    session_service: Optional[InMemorySessionService] = None,
) -> ClassificationResult:
    """Run one financial news snippet through the ADK Runner with retry & timing."""
    model_name = get_model_name(model)
    cfg = retry_config or RetryConfig()
    active_session_service = session_service or InMemorySessionService()
    active_runner = runner or Runner(
        agent=build_agent(model=model_name, retry_config=cfg),
        app_name=APP_NAME,
        session_service=active_session_service,
    )

    async def _invoke_once() -> ClassificationResult:
        user_id = "eval_runner"
        session_id = f"sess_{uuid.uuid4().hex}"
        created = active_session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )
        if inspect.isawaitable(created):
            await created

        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=text)],
        )

        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        final_text = ""
        start = time.perf_counter()

        async for event in active_runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=message,
        ):
            in_tok, out_tok, tot_tok = _extract_usage_tokens(event)
            input_tokens += in_tok
            output_tokens += out_tok
            total_tokens += tot_tok
            if callable(getattr(event, "is_final_response", None)) and event.is_final_response():
                candidate = _extract_event_text(event)
                if candidate:
                    final_text = candidate

        latency_ms = (time.perf_counter() - start) * 1000.0
        if not final_text:
            raise ValueError("ADK runner completed without a final text response.")

        parsed = parse_structured_response(final_text)
        return ClassificationResult(
            response=parsed,
            model=model_name,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens or (input_tokens + output_tokens),
            raw_text=final_text,
        )

    return await retry_async(_invoke_once, config=cfg)


def serialize_response(response: BaseModel) -> dict[str, Any]:
    """Serialize response model into a JSON-compatible dictionary."""
    return response.model_dump()
