"""Unit tests for the ADK agent configuration and mocked Runner pipeline."""

import asyncio
import importlib
import importlib.util
import json
import sys
import types as py_types

import pytest

DEPRECATED_SAMPLING_PARAMS = (
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
)


def _install_adk_stubs_if_missing() -> None:
    """Provide minimal ADK/GenAI stubs only when google-adk is absent (e.g., Python <3.11)."""
    if importlib.util.find_spec("google.adk") is not None:
        return

    google_pkg = sys.modules.setdefault("google", py_types.ModuleType("google"))
    adk_pkg = py_types.ModuleType("google.adk")
    adk_agents = py_types.ModuleType("google.adk.agents")
    adk_models = py_types.ModuleType("google.adk.models")
    adk_google_llm = py_types.ModuleType("google.adk.models.google_llm")
    adk_runners = py_types.ModuleType("google.adk.runners")
    adk_sessions = py_types.ModuleType("google.adk.sessions")
    genai_pkg = py_types.ModuleType("google.genai")
    genai_types = py_types.ModuleType("google.genai.types")

    class _StubGemini:
        def __init__(self, model: str, retry_options=None) -> None:
            self.model = model
            self.retry_options = retry_options

    class _StubAgent:
        def __init__(self, **kwargs) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)
            self.kwargs = kwargs

    class _StubRunner:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class _StubInMemorySessionService:
        async def create_session(self, **kwargs):
            return kwargs

    class _StubHttpRetryOptions:
        def __init__(self, **kwargs) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _StubPart:
        def __init__(self, text: str = "") -> None:
            self.text = text

        @classmethod
        def from_text(cls, *, text: str):
            return cls(text=text)

    class _StubContent:
        def __init__(self, role: str, parts: list) -> None:
            self.role = role
            self.parts = parts

    adk_agents.Agent = _StubAgent
    adk_google_llm.Gemini = _StubGemini
    adk_runners.Runner = _StubRunner
    adk_sessions.InMemorySessionService = _StubInMemorySessionService
    genai_types.HttpRetryOptions = _StubHttpRetryOptions
    genai_types.Part = _StubPart
    genai_types.Content = _StubContent
    genai_pkg.types = genai_types
    google_pkg.adk = adk_pkg
    google_pkg.genai = genai_pkg

    sys.modules["google.adk"] = adk_pkg
    sys.modules["google.adk.agents"] = adk_agents
    sys.modules["google.adk.models"] = adk_models
    sys.modules["google.adk.models.google_llm"] = adk_google_llm
    sys.modules["google.adk.runners"] = adk_runners
    sys.modules["google.adk.sessions"] = adk_sessions
    sys.modules["google.genai"] = genai_pkg
    sys.modules["google.genai.types"] = genai_types


_install_adk_stubs_if_missing()
agent = importlib.import_module("agent")


def test_model_resolution_default_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert agent.get_model_name() == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    assert agent.get_model_name() == "gemini-3.8-flash"

    built = agent.build_agent()
    assert built.model.model == "gemini-3.8-flash"
    assert built.output_schema is agent.FinancialAnalysisResponse


def test_no_deprecated_sampling_parameters_present() -> None:
    built = agent.build_agent()
    gen_cfg = getattr(built, "generate_content_config", None)
    assert gen_cfg is None
    for param in DEPRECATED_SAMPLING_PARAMS:
        assert not hasattr(built.model, param)


def test_classify_news_with_mocked_runner_and_transient_retry() -> None:
    class _Usage:
        prompt_token_count = 240
        candidates_token_count = 64
        total_token_count = 304

    class _Part:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Content:
        def __init__(self, text: str) -> None:
            self.parts = [_Part(text)]

    class _Event:
        def __init__(self, text: str) -> None:
            self.usage_metadata = _Usage()
            self.content = _Content(text)

        def is_final_response(self) -> bool:
            return True

    class _MockSessionService:
        async def create_session(self, **kwargs):
            return kwargs

    class _MockRunner:
        def __init__(self) -> None:
            self.calls = 0

        async def run_async(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            yield _Event(
                json.dumps(
                    {
                        "sentiment": "bearish",
                        "confidence": 0.88,
                        "rationale": "Full-year guidance cut overshadowed the quarterly EPS beat.",
                        "entities": ["Salesforce"],
                        "tickers": ["CRM"],
                        "exchange": "NYSE",
                        "sector": "Enterprise Software",
                    }
                )
            )

    runner = _MockRunner()
    cfg = agent.RetryConfig(max_attempts=3, initial_delay_s=0.0, jitter_ratio=0.0)
    res = asyncio.run(
        agent.classify_news(
            text="Salesforce beat Q3 EPS estimates, but shares sank after management cut full-year guidance.",
            model="gemini-3.5-flash-lite",
            retry_config=cfg,
            runner=runner,
            session_service=_MockSessionService(),
        )
    )
    assert runner.calls == 2
    assert res.response.sentiment == "bearish"
    assert res.response.tickers == ["CRM"]
    assert res.input_tokens == 240
    assert res.output_tokens == 64
    assert res.total_tokens == 304


def test_package_init_exports_agent_and_root_agent() -> None:
    from pathlib import Path
    import importlib.util

    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "financial_analyst_pkg",
        repo_root / "__init__.py",
        submodule_search_locations=[str(repo_root)],
    )
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["financial_analyst_pkg"] = pkg
    spec.loader.exec_module(pkg)
    assert hasattr(pkg, "agent")
    assert hasattr(pkg.agent, "root_agent")
    assert pkg.agent.root_agent.name == "financial_analyst_agent"

