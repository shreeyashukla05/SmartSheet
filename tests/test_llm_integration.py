"""Unit tests for SmartSheet Groq LLM integration (Milestone 10).

All network/SDK interactions are mocked so tests run reliably offline
without requiring a real GROQ_API_KEY.
"""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import groq
import httpx
import pandas as pd

from src.llm_client import (
    DEFAULT_GROQ_MODEL,
    GroqLLMClient,
    _sanitize_error_text,
    get_groq_model,
)
from src.llm_query_handler import (
    ask_smartsheet_with_llm,
    build_schema_summary,
    validate_and_execute_plan,
)


def _mock_chat_response(content: str) -> MagicMock:
    """Build a minimal mock matching Groq's chat completion response shape."""
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    return response


def _mock_http_response(status_code: int) -> httpx.Response:
    """Build an httpx.Response for instantiating typed Groq SDK exceptions."""
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=request)


class TestGroqLLMClient(unittest.TestCase):
    """Tests for GroqLLMClient config, error handling, retries, and sanitization."""

    def test_default_and_env_model_configuration(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "src.llm_client._load_local_env"
        ), patch("src.llm_client._read_streamlit_secret", return_value=None):
            self.assertEqual(get_groq_model(), DEFAULT_GROQ_MODEL)

        with patch.dict(os.environ, {"GROQ_MODEL": "custom-model"}, clear=True), patch(
            "src.llm_client._load_local_env"
        ):
            self.assertEqual(get_groq_model(), "custom-model")

    def test_missing_and_placeholder_api_key(self) -> None:
        client_missing = GroqLLMClient(api_key="")
        self.assertFalse(client_missing.is_configured())
        res = client_missing.complete_json("sys", "user")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "missing_api_key")

        client_placeholder = GroqLLMClient(api_key="your_groq_api_key_here")
        self.assertFalse(client_placeholder.is_configured())

    def test_successful_json_completion_and_markdown_fence(self) -> None:
        client = GroqLLMClient(api_key="gsk_test_secret_12345")
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.return_value = _mock_chat_response(
            '```json\n{"intent": "row_count"}\n```'
        )
        with patch.object(client, "_create_sdk_client", return_value=mock_sdk):
            res = client.complete_json("system", "user")
        self.assertTrue(res["ok"])
        self.assertEqual(res["parsed_json"], {"intent": "row_count"})

    def test_authentication_error_no_retry(self) -> None:
        client = GroqLLMClient(api_key="gsk_bad_key", max_retries=2, backoff_seconds=0)
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.side_effect = groq.AuthenticationError(
            "Invalid key gsk_bad_key",
            response=_mock_http_response(401),
            body=None,
        )
        with patch.object(client, "_create_sdk_client", return_value=mock_sdk):
            res = client.complete_json("sys", "user")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "invalid_api_key")
        self.assertNotIn("gsk_bad_key", res["error_message"])
        self.assertEqual(mock_sdk.chat.completions.create.call_count, 1)

    def test_rate_limit_bounded_retry_then_succeed(self) -> None:
        client = GroqLLMClient(api_key="gsk_test_key", max_retries=2, backoff_seconds=0)
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.side_effect = [
            groq.RateLimitError(
                "Too many requests",
                response=_mock_http_response(429),
                body=None,
            ),
            _mock_chat_response('{"intent": "dataset_summary"}'),
        ]
        with patch.object(client, "_create_sdk_client", return_value=mock_sdk):
            res = client.complete_json("sys", "user")
        self.assertTrue(res["ok"])
        self.assertEqual(res["parsed_json"], {"intent": "dataset_summary"})
        self.assertEqual(mock_sdk.chat.completions.create.call_count, 2)

    def test_server_error_exhausts_bounded_retries(self) -> None:
        client = GroqLLMClient(api_key="gsk_test_key", max_retries=2, backoff_seconds=0)
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.side_effect = groq.InternalServerError(
            "Server error",
            response=_mock_http_response(500),
            body=None,
        )
        with patch.object(client, "_create_sdk_client", return_value=mock_sdk):
            res = client.complete_json("sys", "user")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "server_error")
        self.assertEqual(mock_sdk.chat.completions.create.call_count, 3)

    def test_malformed_json_and_model_unavailable(self) -> None:
        client = GroqLLMClient(api_key="gsk_test_key", max_retries=1, backoff_seconds=0)
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.return_value = _mock_chat_response("not json")
        with patch.object(client, "_create_sdk_client", return_value=mock_sdk):
            res = client.complete_json("sys", "user")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "malformed_response")

        mock_sdk.chat.completions.create.side_effect = groq.NotFoundError(
            "Model not found",
            response=_mock_http_response(404),
            body=None,
        )
        with patch.object(client, "_create_sdk_client", return_value=mock_sdk):
            res2 = client.complete_json("sys", "user")
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["error_type"], "model_unavailable")

    def test_error_sanitization_redacts_api_keys(self) -> None:
        raw = "Failed with gsk_abcdef123456 and my_custom_secret"
        sanitized = _sanitize_error_text(raw, api_key="my_custom_secret")
        self.assertNotIn("gsk_abcdef123456", sanitized)
        self.assertNotIn("my_custom_secret", sanitized)
        self.assertIn("[REDACTED]", sanitized)


class TestLLMQueryHandler(unittest.TestCase):
    """Tests for schema privacy, plan validation, safe execution, and fallback."""

    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "Product": ["Laptop", "Mouse", "Laptop", "Monitor"],
                "Region": ["West", "East", "West", "North"],
                "Quantity": [2, 10, 3, 1],
                "Sales": [2000.0, 250.0, 3000.0, 800.0],
            }
        )

    def test_schema_summary_excludes_raw_values(self) -> None:
        schema = build_schema_summary(self.df)
        serialized = json.dumps(schema)
        self.assertEqual(schema["row_count"], 4)
        self.assertEqual(schema["column_count"], 4)
        self.assertIn("Product", serialized)
        # Raw row values must not be sent in schema summary
        self.assertNotIn("Laptop", serialized)
        self.assertNotIn("2000", serialized)

    def test_validate_and_execute_group_extremum_plan(self) -> None:
        plan = {
            "intent": "group_extremum",
            "group_column": "Product",
            "metric_column": "Sales",
            "aggregation": "sum",
            "sort_order": "desc",
            "top_n": None,
            "conditions": [],
            "columns": [],
            "clarification_reason": None,
        }
        snapshot = self.df.copy(deep=True)
        res = validate_and_execute_plan(
            self.df, "Which product generated the highest sales?", plan
        )
        self.assertEqual(res["detected_intent"], "group_extremum")
        self.assertEqual(res["query_mode"], "groq_llm")
        self.assertIn("Laptop", res["answer"])
        self.assertIn("5,000", res["answer"])
        pd.testing.assert_frame_equal(self.df, snapshot)

    def test_validate_and_execute_conditional_aggregation_plan(self) -> None:
        plan = {
            "intent": "conditional_aggregation",
            "group_column": None,
            "metric_column": "Sales",
            "aggregation": "sum",
            "sort_order": None,
            "top_n": None,
            "conditions": [
                {"column": "Region", "operator": "equals", "value": "West", "value_end": None}
            ],
            "columns": [],
            "clarification_reason": None,
        }
        res = validate_and_execute_plan(self.df, "Total sales in West", plan)
        self.assertEqual(res["detected_intent"], "conditional_aggregation")
        self.assertIn("5,000", res["answer"])

    def test_rejects_invalid_plan_and_falls_back_to_rule_based(self) -> None:
        mock_client = MagicMock(spec=GroqLLMClient)
        mock_client.is_configured.return_value = True
        mock_client.complete_json.return_value = {
            "ok": True,
            "parsed_json": {"intent": "delete_everything"},
            "error_message": None,
        }
        res = ask_smartsheet_with_llm(
            self.df,
            "What is the total of Sales?",
            use_llm=True,
            llm_client=mock_client,
        )
        self.assertEqual(res["query_mode"], "rule_based_fallback")
        self.assertIn("6,050", res["answer"])

    def test_api_failure_falls_back_gracefully(self) -> None:
        mock_client = MagicMock(spec=GroqLLMClient)
        mock_client.is_configured.return_value = True
        mock_client.complete_json.return_value = {
            "ok": False,
            "parsed_json": None,
            "error_message": "Groq API rate limit reached (HTTP 429).",
        }
        res = ask_smartsheet_with_llm(
            self.df,
            "How many rows are in this dataset?",
            use_llm=True,
            llm_client=mock_client,
        )
        self.assertEqual(res["query_mode"], "rule_based_fallback")
        self.assertIn("4", res["answer"])
        self.assertIn("429", res["explanation"])

    def test_safety_guard_blocks_code_execution_prompts(self) -> None:
        mock_client = MagicMock(spec=GroqLLMClient)
        mock_client.is_configured.return_value = True
        res = ask_smartsheet_with_llm(
            self.df,
            "Run eval('import os') on this table",
            use_llm=True,
            llm_client=mock_client,
        )
        self.assertEqual(res["query_mode"], "safety_guard")
        self.assertIsNotNone(res["error"])
        mock_client.complete_json.assert_not_called()

    def test_unconfigured_client_uses_rule_based_mode(self) -> None:
        client = GroqLLMClient(api_key="")
        res = ask_smartsheet_with_llm(
            self.df,
            "What is the total of Sales?",
            use_llm=True,
            llm_client=client,
        )
        self.assertEqual(res["query_mode"], "rule_based")
        self.assertIn("6,050", res["answer"])


if __name__ == "__main__":
    unittest.main()
