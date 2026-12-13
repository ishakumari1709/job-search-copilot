"""LLM provider setup, fallback chain, rate-limit retries, and dev/eval cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, TypeVar

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.observability import (
    create_langfuse_handler,
    get_langfuse_client,
    langfuse_run_metadata,
)

load_dotenv()

T = TypeVar("T", bound=BaseModel)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
DEFAULT_TIMEOUT_SECONDS = 30.0


class HTTPStatusError(Exception):
    """Lightweight HTTP error carrying status_code for retry/fallback logic."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class OpenAICompatChatModel(BaseChatModel):
    """Pure-httpx OpenAI-compatible chat model (avoids blocked native DLLs)."""

    api_key: str = Field(repr=False)
    base_url: str
    model: str
    temperature: float = 0.0
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    @property
    def _llm_type(self) -> str:
        return "openai-compat-httpx"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model, "base_url": self.base_url}

    @staticmethod
    def _to_api_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        out: list[dict[str, str]] = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                role = "system"
            elif isinstance(msg, HumanMessage):
                role = "user"
            elif isinstance(msg, AIMessage):
                role = "assistant"
            else:
                role = role_map.get(msg.type, "user")
            out.append({"role": role, "content": str(msg.content)})
        return out

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_api_messages(messages),
            "temperature": self.temperature,
        }
        if stop:
            payload["stop"] = stop
        if "response_format" in kwargs:
            payload["response_format"] = kwargs["response_format"]

        resp = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise HTTPStatusError(resp.status_code, resp.text[:400])

        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        usage_metadata = {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
        ai_msg = AIMessage(
            content=content,
            response_metadata={
                "model_name": data.get("model", self.model),
                "token_usage": usage,
            },
            usage_metadata=usage_metadata,
        )
        return ChatResult(
            generations=[ChatGeneration(message=ai_msg)],
            llm_output={"model_name": data.get("model", self.model), "token_usage": usage},
        )

    def with_structured_output(  # type: ignore[override]
        self,
        schema: type[T],
        **kwargs: Any,
    ) -> Runnable[Any, T]:
        """Return a runnable that requests JSON and validates against schema."""
        schema_json = json.dumps(schema.model_json_schema())

        def _invoke_structured(prompt_input: Any, config: dict[str, Any] | None = None) -> T:
            instruction = (
                "Respond ONLY with valid JSON matching this JSON schema:\n"
                f"{schema_json}"
            )
            if isinstance(prompt_input, str):
                msgs: list[BaseMessage] = [
                    SystemMessage(content=instruction),
                    HumanMessage(content=prompt_input),
                ]
            elif isinstance(prompt_input, list):
                msgs = [SystemMessage(content=instruction), *prompt_input]
            else:
                msgs = [
                    SystemMessage(content=instruction),
                    HumanMessage(content=str(prompt_input)),
                ]

            ai_msg = self.invoke(
                msgs,
                config=config,
                response_format={"type": "json_object"},
            )
            raw = str(ai_msg.content).strip()
            if raw.startswith("```"):
                raw = raw.strip("`")
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            return schema.model_validate_json(raw)

        return RunnableLambda(_invoke_structured)


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception looks like an HTTP 429 / rate-limit error."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 429:
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(
        token in name or token in msg
        for token in ("ratelimit", "rate_limit", "rate limit", "resourceexhausted", "429")
    )


def build_single_model(
    provider: str,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Any:
    """Build a single LangChain chat model for the given provider name."""
    provider = provider.lower().strip()

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        return ChatGroq(
            api_key=api_key,
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=0,
        )

    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is not set")
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        return OpenAICompatChatModel(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model=model,
            temperature=temperature,
            timeout=timeout,
        )

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        model = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free").strip()
        return OpenAICompatChatModel(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            model=model,
            temperature=temperature,
            timeout=timeout,
        )

    raise ValueError(f"Unknown provider: {provider}")


def build_models(
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[tuple[str, Any]]:
    """Build configured chat models in priority order: Groq -> Gemini -> OpenRouter."""
    models: list[tuple[str, Any]] = []
    for provider in ("groq", "gemini", "openrouter"):
        try:
            models.append((provider, build_single_model(provider, temperature, timeout)))
        except ValueError:
            continue

    if not models:
        raise RuntimeError(
            "No LLM providers configured. Set GROQ_API_KEY, GOOGLE_API_KEY, or OPENROUTER_API_KEY."
        )
    return models


def _prepare_model(
    model: Any,
    schema: type[BaseModel] | None = None,
    tools: list[Any] | None = None,
) -> Runnable:
    """Apply structured output or tool binding to a chat model."""
    if schema is not None:
        return model.with_structured_output(schema)
    if tools:
        return model.bind_tools(tools)
    return model


def build_fallback_chain(
    schema: type[BaseModel] | None = None,
    tools: list[Any] | None = None,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    models: list[tuple[str, Any]] | None = None,
) -> Runnable:
    """Chain configured providers with fallbacks after applying schema or tools."""
    provider_models = models if models is not None else build_models(temperature, timeout)
    prepared = [_prepare_model(m, schema=schema, tools=tools) for _, m in provider_models]
    primary = prepared[0]
    if len(prepared) == 1:
        return primary
    return primary.with_fallbacks(prepared[1:])


def _cache_enabled() -> bool:
    """Enable response caching only in dev and eval environments."""
    return os.getenv("APP_ENV", "dev").strip().lower() in {"dev", "eval"}


def _cache_key(prompt_text: str, model_signature: str) -> str:
    """Return a deterministic SHA-256 hex digest for prompt + model."""
    payload = json.dumps(
        {"prompt": prompt_text, "model": model_signature},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_cache(key: str, schema: type[T] | None = None) -> Any | None:
    """Read cached LLM output if present."""
    path = CACHE_DIR / f"llm_{key}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if schema is not None:
        return schema.model_validate(data["value"])
    return data["value"]


def _write_cache(key: str, value: Any) -> None:
    """Persist LLM output to dev/eval cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    serialized = value.model_dump() if isinstance(value, BaseModel) else getattr(
        value, "content", value
    )
    path = CACHE_DIR / f"llm_{key}.json"
    path.write_text(
        json.dumps({"value": serialized}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@retry(
    retry=retry_if_exception(_is_rate_limit_error),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def invoke_with_retry(
    runnable: Runnable,
    prompt_input: Any,
    config: dict[str, Any] | None = None,
) -> Any:
    """Invoke a LangChain runnable with exponential backoff on rate-limit errors."""
    return runnable.invoke(prompt_input, config=config or {})


def invoke_llm(
    prompt_input: Any,
    schema: type[T] | None = None,
    tools: list[Any] | None = None,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    use_cache: bool = True,
    attach_langfuse: bool = True,
    session_id: str | None = None,
    trace_name: str = "llm_call",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Invoke the fallback LLM chain with optional dev caching and Langfuse tracing."""
    models = build_models(temperature=temperature, timeout=timeout)
    model_sig = ",".join(name for name, _ in models) + (
        f":{schema.__name__}" if schema else ""
    )
    prompt_str = (
        prompt_input
        if isinstance(prompt_input, str)
        else json.dumps(prompt_input, default=str, sort_keys=True)
    )
    key = _cache_key(prompt_str, model_sig)

    if use_cache and _cache_enabled():
        cached = _read_cache(key, schema=schema)
        if cached is not None:
            return cached

    chain = build_fallback_chain(
        schema=schema,
        tools=tools,
        temperature=temperature,
        timeout=timeout,
        models=models,
    )

    config: dict[str, Any] = {}
    if attach_langfuse and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        handler = create_langfuse_handler(
            session_id=session_id,
            trace_name=trace_name,
            tags=tags,
            metadata=metadata,
        )
        config["callbacks"] = [handler]
        config["metadata"] = langfuse_run_metadata(
            session_id=session_id,
            tags=tags,
            metadata=metadata,
        )

    result = invoke_with_retry(chain, prompt_input, config=config)
    if config.get("callbacks"):
        try:
            get_langfuse_client().flush()
        except Exception:
            pass

    if use_cache and _cache_enabled():
        _write_cache(key, result)

    return result
