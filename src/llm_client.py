"""Groq LLM API client for SmartSheet.

Handles secure credential loading (environment variables, .env via
python-dotenv, and Streamlit st.secrets), configurable model selection,
bounded retries with exponential backoff, and safe error sanitization so
API keys are never logged, exposed, or included in exception messages.
"""

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
import groq


DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_SECONDS = 0.5
_PLACEHOLDER_API_KEY = "your_groq_api_key_here"


def _load_local_env() -> None:
    """Load variables from a local .env file without overriding existing env vars."""
    load_dotenv(override=False)


def _read_streamlit_secret(key: str) -> str | None:
    """Safely read a secret from st.secrets if Streamlit secrets are configured."""
    try:
        import streamlit as st

        if key in st.secrets:
            value = st.secrets[key]
            return str(value).strip() if value is not None else None
    except Exception:
        return None
    return None


def _get_config_value(key: str, default: str | None = None) -> str | None:
    """Resolve configuration from environment variables, .env, or st.secrets."""
    _load_local_env()
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    secret_val = _read_streamlit_secret(key)
    if secret_val:
        return secret_val

    return default


def get_groq_model() -> str:
    """Return the configured Groq model name, defaulting to openai/gpt-oss-20b."""
    model = _get_config_value("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    return model or DEFAULT_GROQ_MODEL


def _get_groq_api_key() -> str | None:
    """Return the configured GROQ_API_KEY or None if missing/placeholder."""
    api_key = _get_config_value("GROQ_API_KEY")
    if not api_key or api_key == _PLACEHOLDER_API_KEY:
        return None
    return api_key


def is_groq_configured() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is available."""
    return _get_groq_api_key() is not None


def _sanitize_error_text(message: str, api_key: str | None = None) -> str:
    """Remove any accidental API key or token occurrences from error strings."""
    sanitized = str(message)
    if api_key:
        sanitized = sanitized.replace(api_key, "[REDACTED]")
    sanitized = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED]", sanitized)
    return sanitized


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, handling optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object.")
    return parsed


class GroqLLMClient:
    """Wrapper around the official Groq Python SDK with bounded retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    ) -> None:
        self._api_key = api_key if api_key is not None else _get_groq_api_key()
        if self._api_key == _PLACEHOLDER_API_KEY:
            self._api_key = None
        self.model = (model or get_groq_model()).strip() or DEFAULT_GROQ_MODEL
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_seconds = max(0.0, float(backoff_seconds))

    def is_configured(self) -> bool:
        """Return True when a valid-looking API key is present."""
        return bool(self._api_key)

    def _create_sdk_client(self) -> groq.Groq:
        """Instantiate the official Groq SDK client (disabling SDK auto-retries)."""
        return groq.Groq(
            api_key=self._api_key,
            timeout=self.timeout,
            max_retries=0,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Request a structured JSON completion from Groq with bounded retries.

        Returns a structured dictionary with keys:
        ok, content, parsed_json, model, error_type, error_message.
        """
        if not self._api_key:
            return {
                "ok": False,
                "content": None,
                "parsed_json": None,
                "model": self.model,
                "error_type": "missing_api_key",
                "error_message": (
                    "GROQ_API_KEY is not configured. Set it in a local .env file, "
                    "environment variable, or Streamlit secrets."
                ),
            }

        client = self._create_sdk_client()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_error_type = "unknown_error"
        last_error_message = "An unexpected error occurred while contacting Groq."

        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )

                choices = getattr(response, "choices", None)
                if not choices:
                    return {
                        "ok": False,
                        "content": None,
                        "parsed_json": None,
                        "model": self.model,
                        "error_type": "malformed_response",
                        "error_message": "Groq returned an empty response with no choices.",
                    }

                message_obj = getattr(choices[0], "message", None)
                content = getattr(message_obj, "content", None)
                if not isinstance(content, str) or not content.strip():
                    return {
                        "ok": False,
                        "content": None,
                        "parsed_json": None,
                        "model": self.model,
                        "error_type": "malformed_response",
                        "error_message": "Groq returned an empty message payload.",
                    }

                try:
                    parsed_json = _extract_json_object(content)
                except Exception:
                    return {
                        "ok": False,
                        "content": content,
                        "parsed_json": None,
                        "model": self.model,
                        "error_type": "malformed_response",
                        "error_message": "Groq response was not valid JSON.",
                    }

                return {
                    "ok": True,
                    "content": content,
                    "parsed_json": parsed_json,
                    "model": self.model,
                    "error_type": None,
                    "error_message": None,
                }

            except (groq.AuthenticationError, groq.PermissionDeniedError):
                return {
                    "ok": False,
                    "content": None,
                    "parsed_json": None,
                    "model": self.model,
                    "error_type": "invalid_api_key",
                    "error_message": "Groq authentication failed. Please check your GROQ_API_KEY.",
                }

            except groq.NotFoundError:
                return {
                    "ok": False,
                    "content": None,
                    "parsed_json": None,
                    "model": self.model,
                    "error_type": "model_unavailable",
                    "error_message": f"Groq model '{self.model}' is unavailable or not found.",
                }

            except groq.BadRequestError as bad_req_err:
                safe_msg = _sanitize_error_text(str(bad_req_err), self._api_key)
                if "model" in safe_msg.lower() or "decommissioned" in safe_msg.lower():
                    return {
                        "ok": False,
                        "content": None,
                        "parsed_json": None,
                        "model": self.model,
                        "error_type": "model_unavailable",
                        "error_message": f"Groq model '{self.model}' is unavailable: {safe_msg}",
                    }
                return {
                    "ok": False,
                    "content": None,
                    "parsed_json": None,
                    "model": self.model,
                    "error_type": "bad_request",
                    "error_message": f"Invalid request to Groq API: {safe_msg}",
                }

            except groq.RateLimitError:
                last_error_type = "rate_limit"
                last_error_message = (
                    "Groq API rate limit reached (HTTP 429). Please try again shortly."
                )

            except groq.APITimeoutError:
                last_error_type = "timeout"
                last_error_message = (
                    f"Groq API request timed out after {self.timeout:.0f}s."
                )

            except groq.InternalServerError:
                last_error_type = "server_error"
                last_error_message = (
                    "Groq API experienced a temporary server error (HTTP 5xx)."
                )

            except groq.APIConnectionError:
                last_error_type = "connection_error"
                last_error_message = "Could not reach Groq API due to a network error."

            except groq.APIStatusError as status_err:
                status_code = getattr(status_err, "status_code", 0)
                if status_code == 429:
                    last_error_type = "rate_limit"
                    last_error_message = "Groq API rate limit reached (HTTP 429)."
                elif 500 <= status_code < 600:
                    last_error_type = "server_error"
                    last_error_message = f"Groq API server error (HTTP {status_code})."
                else:
                    safe_msg = _sanitize_error_text(str(status_err), self._api_key)
                    return {
                        "ok": False,
                        "content": None,
                        "parsed_json": None,
                        "model": self.model,
                        "error_type": "api_error",
                        "error_message": f"Groq API error: {safe_msg}",
                    }

            except Exception as unexpected_err:
                safe_msg = _sanitize_error_text(str(unexpected_err), self._api_key)
                return {
                    "ok": False,
                    "content": None,
                    "parsed_json": None,
                    "model": self.model,
                    "error_type": "unexpected_error",
                    "error_message": f"Unexpected LLM client error: {safe_msg}",
                }

            # Bounded exponential backoff only for transient errors (429, 5xx, timeout, network)
            if attempt < self.max_retries and self.backoff_seconds > 0:
                time.sleep(self.backoff_seconds * (2 ** attempt))

        return {
            "ok": False,
            "content": None,
            "parsed_json": None,
            "model": self.model,
            "error_type": last_error_type,
            "error_message": last_error_message,
        }
