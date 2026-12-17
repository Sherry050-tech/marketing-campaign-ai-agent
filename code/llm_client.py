"""Provider-agnostic LLM client interface with Gemini adapter, retries, and budget tracking."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Type


REPO_ROOT = Path(__file__).resolve().parent.parent

# Approximate USD per 1M tokens for budget guardrails (verified per-model in usage_report)
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
}


class MissingAPIKeyError(RuntimeError):
    """Raised when required API credentials are not configured."""


class BudgetExceededError(RuntimeError):
    """Raised when the configured API call or USD cost budget is reached."""


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from .env into os.environ without overriding existing vars."""
    path = env_path or (REPO_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def get_api_key(env_vars: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")) -> str:
    """Retrieve API key securely from environment or .env; never logs or prints the value."""
    load_env_file()
    for name in env_vars:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise MissingAPIKeyError(
        f"No API key found in {env_vars} or {REPO_ROOT / '.env'}. "
        "Set GEMINI_API_KEY in your environment or gitignored .env file."
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


@dataclass
class LLMResponse:
    provider: str
    model: str
    text: str
    parsed_json: Optional[Any]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float


@dataclass
class UsageRecord:
    case_id: str
    purpose: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    success: bool
    error: Optional[str] = None


@dataclass
class UsageTracker:
    """Enforces call/cost caps and accumulates telemetry records."""

    max_calls: int = 50
    max_cost_usd: float = 2.0
    records: List[UsageRecord] = field(default_factory=list)

    @property
    def total_calls(self) -> int:
        return len(self.records)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.estimated_cost_usd for r in self.records), 6)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    def check_budget(self) -> None:
        if self.total_calls >= self.max_calls:
            raise BudgetExceededError(f"API call budget reached: {self.total_calls} >= {self.max_calls}")
        if self.total_cost_usd >= self.max_cost_usd:
            raise BudgetExceededError(
                f"API cost budget reached: ${self.total_cost_usd:.4f} >= ${self.max_cost_usd:.4f}"
            )

    def record(self, rec: UsageRecord) -> None:
        self.records.append(rec)


class BaseLLMClient(ABC):
    """Provider-agnostic interface for structured JSON reasoning and multimodal inspection."""

    provider_name: str

    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Any] = None,
        case_id: str = "unknown",
        purpose: str = "reasoning",
    ) -> LLMResponse:
        ...

    @abstractmethod
    def inspect_media(
        self,
        media_path: Path,
        prompt: str,
        response_schema: Optional[Any] = None,
        case_id: str = "creative_cache",
    ) -> LLMResponse:
        ...


class GeminiClient(BaseLLMClient):
    """Google GenAI (google-genai) adapter for structured JSON and image/video inspection."""

    provider_name = "google-genai"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        vision_model: Optional[str] = None,
        tracker: Optional[UsageTracker] = None,
        max_retries: int = 4,
        min_interval_sec: float = 4.2,
        api_key: Optional[str] = None,
    ) -> None:
        import httpx
        import ssl
        import truststore
        from google import genai
        from google.genai import types

        self.model = model
        self.vision_model = vision_model or model
        self.tracker = tracker or UsageTracker()
        self.max_retries = max_retries
        self.min_interval_sec = min_interval_sec
        self._last_call_ts: float = 0.0
        key = api_key or get_api_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
        # Use the Windows certificate store (including Avast's trusted inspection root)
        # while retaining normal certificate and hostname verification.
        self._ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self._http_client = httpx.Client(verify=self._ssl_context)
        http_options = types.HttpOptions(
            httpx_client=self._http_client,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._client = genai.Client(api_key=key, http_options=http_options)

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Any] = None,
        case_id: str = "unknown",
        purpose: str = "reasoning",
    ) -> LLMResponse:
        from google.genai import types

        cfg_kwargs: Dict[str, Any] = {
            "temperature": 0.0,
            "response_mime_type": "application/json",
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if response_schema is not None:
            cfg_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**cfg_kwargs)
        return self._call_with_retry(
            model=self.model,
            contents=prompt,
            config=config,
            case_id=case_id,
            purpose=purpose,
        )

    def inspect_media(
        self,
        media_path: Path,
        prompt: str,
        response_schema: Optional[Any] = None,
        case_id: str = "creative_cache",
    ) -> LLMResponse:
        from google.genai import types

        ext = media_path.suffix.lower()
        cfg_kwargs: Dict[str, Any] = {
            "temperature": 0.0,
            "response_mime_type": "application/json",
        }
        if response_schema is not None:
            cfg_kwargs["response_schema"] = response_schema
        config = types.GenerateContentConfig(**cfg_kwargs)

        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
            part = types.Part.from_bytes(data=media_path.read_bytes(), mime_type=mime)
            return self._call_with_retry(
                model=self.vision_model,
                contents=[part, prompt],
                config=config,
                case_id=case_id,
                purpose="inspect_image",
            )

        if ext == ".mp4":
            uploaded = None
            try:
                uploaded = self._client.files.upload(file=str(media_path))
                # Poll until ACTIVE (bounded wait)
                deadline = time.time() + 60.0
                while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
                    if time.time() > deadline:
                        raise TimeoutError(f"Timed out waiting for Gemini file processing: {media_path.name}")
                    time.sleep(2.0)
                    uploaded = self._client.files.get(name=uploaded.name)
                state_name = getattr(uploaded.state, "name", str(uploaded.state))
                if state_name != "ACTIVE":
                    raise RuntimeError(f"Uploaded video state={state_name} for {media_path.name}")
                return self._call_with_retry(
                    model=self.vision_model,
                    contents=[uploaded, prompt],
                    config=config,
                    case_id=case_id,
                    purpose="inspect_video",
                )
            finally:
                if uploaded is not None:
                    try:
                        self._client.files.delete(name=uploaded.name)
                    except Exception:
                        pass

        raise ValueError(f"Unsupported media extension: {ext}")

    def _call_with_retry(
        self,
        model: str,
        contents: Any,
        config: Any,
        case_id: str,
        purpose: str,
    ) -> LLMResponse:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self.tracker.check_budget()
            if self.min_interval_sec > 0 and self._last_call_ts > 0:
                elapsed = time.perf_counter() - self._last_call_ts
                if elapsed < self.min_interval_sec:
                    time.sleep(self.min_interval_sec - elapsed)
            self._last_call_ts = time.perf_counter()
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                cost = estimate_cost_usd(model, in_tok, out_tok)
                text = resp.text or ""
                parsed = None
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    pass

                self.tracker.record(UsageRecord(
                    case_id=case_id,
                    purpose=purpose,
                    provider=self.provider_name,
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    estimated_cost_usd=cost,
                    success=True,
                ))
                return LLMResponse(
                    provider=self.provider_name,
                    model=model,
                    text=text,
                    parsed_json=parsed,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    estimated_cost_usd=cost,
                )
            except Exception as e:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                last_err = e
                self.tracker.record(UsageRecord(
                    case_id=case_id,
                    purpose=purpose,
                    provider=self.provider_name,
                    model=model,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=latency_ms,
                    estimated_cost_usd=0.0,
                    success=False,
                    error=type(e).__name__,
                ))
                if attempt < self.max_retries:
                    msg = str(e)
                    if "404" in msg or "400" in msg or "API_KEY_INVALID" in msg:
                        break
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        m_delay = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
                        wait_s = min(65.0, float(m_delay.group(1)) + 2.0) if m_delay else 52.0
                        time.sleep(wait_s)
                    else:
                        time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after {self.max_retries + 1} attempts: {last_err}") from last_err
