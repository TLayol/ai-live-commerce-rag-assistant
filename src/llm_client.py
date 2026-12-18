from __future__ import annotations

from datetime import timezone
from email.utils import parsedate_to_datetime
import json
import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from pathlib import Path

from backend.schemas import ExtractionResult
from src.parser import fake_extract, parse_json_object
from src.prompts import (
    PROMPT_VERSION,
    RAG_PROMPT_VERSION,
    RAG_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_rag_user_prompt,
    build_user_prompt,
)

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=True)


class FakeLLMClient:
    """Deterministic local extractor for demos and offline tests."""

    @property
    def mode(self) -> str:
        return "mock"

    def extract(self, message: str, catalog: list[dict]) -> ExtractionResult:
        return fake_extract(message, catalog)


class LLMClient:
    """OpenAI-compatible LLM client with multi-key rotation, failover model pool, and deterministic mock fallback."""

    def __init__(self) -> None:
        load_dotenv(dotenv_path=ENV_FILE, override=True)
        self.fake_client = FakeLLMClient()
        self._key_index = 0

    @property
    def api_keys(self) -> list[str]:
        if os.getenv("PYTEST_CURRENT_TEST"):
            return []
        load_dotenv(dotenv_path=ENV_FILE, override=True)
        keys: list[str] = []
        extra_keys = os.getenv("LLM_API_KEYS", "").strip()
        if extra_keys:
            for k in extra_keys.split(","):
                k = k.strip()
                if k and k not in keys:
                    keys.append(k)
        single = os.getenv("LLM_API_KEY", "").strip()
        if single and single not in keys:
            keys.append(single)
        return keys

    @property
    def api_key(self) -> str:
        keys = self.api_keys
        return keys[0] if keys else ""

    @property
    def model_id(self) -> str:
        load_dotenv(dotenv_path=ENV_FILE, override=True)
        return os.getenv("LLM_MODEL_ID", "gemini-3.1-flash-lite").strip()

    @property
    def base_url(self) -> str:
        return os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    @property
    def timeout(self) -> int:
        return max(3, int(os.getenv("LLM_TIMEOUT_SECONDS", "30")))

    @property
    def max_retries(self) -> int:
        return min(3, max(0, int(os.getenv("LLM_MAX_RETRIES", "2"))))

    @property
    def mode(self) -> str:
        return "api" if self.api_keys and self.model_id else "mock"

    @property
    def model_pool(self) -> list[str]:
        """Return the list of models. If fallback list is empty, strictly uses the single primary model."""
        models: list[str] = []
        primary = self.model_id
        if primary:
            models.append(primary)

        # Fallback list from .env if defined
        extra = os.getenv("LLM_FALLBACK_MODELS", "").strip()
        if extra:
            for m in extra.split(","):
                m = m.strip()
                if m and m not in models:
                    models.append(m)

        return models or ["gemini-3-flash-preview"]

    def extract(self, message: str, catalog: list[dict]) -> ExtractionResult:
        if self.mode == "mock":
            return self.fake_client.extract(message, catalog)
        return self._extract_api(message, catalog)

    def _extract_api(self, message: str, catalog: list[dict]) -> ExtractionResult:
        url = f"{self.base_url}/chat/completions"
        keys = self.api_keys
        models = self.model_pool
        if not keys:
            return self.fake_client.extract(message, catalog)

        # Order keys starting from _key_index for round-robin load distribution
        num_keys = len(keys)
        ordered_keys = [keys[(self._key_index + i) % num_keys] for i in range(num_keys)]

        for key in ordered_keys:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            for model in models:
                payload = {
                    "model": model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT + f"\nPrompt version: {PROMPT_VERSION}"},
                        {"role": "user", "content": build_user_prompt(message, catalog)},
                    ],
                    "response_format": {"type": "json_object"},
                }
                for attempt in range(self.max_retries + 1):
                    try:
                        response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
                        if response.status_code == 429:
                            # Rate limit reached on this key -> cascade to next key!
                            break
                        if response.status_code == 404:
                            # Model not available for this key tier -> try next model!
                            break
                        if response.status_code in (500, 502, 503, 504):
                            if attempt < self.max_retries:
                                time.sleep(self._retry_delay(response, attempt))
                                continue
                            break
                        response.raise_for_status()
                        body = response.json()
                        message_obj = body["choices"][0].get("message") or {}
                        content = message_obj.get("content")
                        if not isinstance(content, str) or not content.strip():
                            break
                        parsed = parse_json_object(content)
                        # Advance rotation index on success
                        self._key_index = (self._key_index + 1) % num_keys
                        return ExtractionResult.model_validate(parsed)
                    except (httpx.TimeoutException, httpx.NetworkError):
                        if attempt < self.max_retries:
                            time.sleep(0.3 * (2 ** attempt))
                            continue
                        break
                    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
                        break

        # Fallback gracefully to local mock if all remote keys and models were exhausted
        return self.fake_client.extract(message, catalog)

    def generate_rag_answer(
        self,
        query: str,
        role: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Call LLM with grounded RAG prompt, XML delimiters, and verifiable citations contract."""
        if self.mode != "api":
            return None

        url = f"{self.base_url}/chat/completions"
        keys = self.api_keys
        models = self.model_pool
        if not keys:
            return None

        num_keys = len(keys)
        ordered_keys = [keys[(self._key_index + i) % num_keys] for i in range(num_keys)]

        for key in ordered_keys:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            for model in models:
                payload = {
                    "model": model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": RAG_SYSTEM_PROMPT + f"\nPrompt version: {RAG_PROMPT_VERSION}"},
                        {"role": "user", "content": build_rag_user_prompt(query, role, candidates)},
                    ],
                    "response_format": {"type": "json_object"},
                }
                for attempt in range(self.max_retries + 1):
                    try:
                        response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
                        if response.status_code == 429:
                            # Rate limit reached on this key -> try next key!
                            break
                        if response.status_code == 404:
                            # Model not available on this key -> try next model!
                            break
                        if response.status_code in (500, 502, 503, 504):
                            if attempt < self.max_retries:
                                time.sleep(self._retry_delay(response, attempt))
                                continue
                            break
                        response.raise_for_status()
                        body = response.json()
                        message_obj = body["choices"][0].get("message") or {}
                        content = message_obj.get("content")
                        if not isinstance(content, str) or not content.strip():
                            break
                        parsed = parse_json_object(content)
                        if isinstance(parsed, dict) and "answer" in parsed:
                            self._key_index = (self._key_index + 1) % num_keys
                            return parsed
                        break
                    except (httpx.TimeoutException, httpx.NetworkError):
                        if attempt < self.max_retries:
                            time.sleep(0.3 * (2 ** attempt))
                            continue
                        break
                    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
                        break

        return None

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        raw = response.headers.get("Retry-After", "").strip()
        if raw:
            try:
                return min(2.0, max(0.0, float(raw)))
            except ValueError:
                try:
                    dt = parsedate_to_datetime(raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = dt.timestamp() - time.time()
                    return min(2.0, max(0.1, delta))
                except (TypeError, ValueError, OverflowError):
                    pass
        return 0.3 * (2 ** attempt)
