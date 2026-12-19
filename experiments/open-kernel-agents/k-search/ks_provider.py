"""Exact-model API adapter for K-Search's existing text-prompt calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit


MODEL = "gpt-6-astra"
EFFORT = "medium"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
API_MODES = ("responses", "chat_completions")
RECORDED_API_ERRORS = {
    "model_not_found", "invalid_api_key", "insufficient_quota", "billing_hard_limit_reached",
    "unsupported_country_region_territory", "rate_limit_exceeded", "invalid_value",
}


class ProviderError(RuntimeError):
    """Safe to print without propagating provider bodies or connection details."""


class TraceWriteError(BaseException):
    """Stop native search when required local evidence cannot be written."""


@dataclass(frozen=True)
class Profile:
    profile: str
    model: str
    effort: str
    thinking: str | None = None

    def public(self):
        fields = {"provider": self.profile, "model": self.model, "effort": self.effort}
        if self.thinking is not None:
            fields["thinking"] = self.thinking
        return fields


PROFILES = {
    "openai": Profile("openai", MODEL, EFFORT),
    "deepseek": Profile("deepseek", "deepseek-flash", "high", "enabled"),
}


def settings_for_profile(profile):
    try:
        return PROFILES[profile]
    except KeyError:
        raise ProviderError("Unknown K-Search provider profile.") from None


@dataclass(frozen=True)
class Settings:
    mode: str
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    profile: str = "openai"

    def __post_init__(self):
        settings_for_profile(self.profile)
        if not self.api_key:
            raise ProviderError("The configured model API key is empty.")
        if self.profile == "deepseek" and self.mode != "chat_completions":
            raise ProviderError("DeepSeek requires Chat Completions.")

    @property
    def model(self):
        return settings_for_profile(self.profile).model

    @property
    def effort(self):
        return settings_for_profile(self.profile).effort

    def public(self):
        endpoint_identity = hashlib.sha256(self.base_url.rstrip("/").encode("utf-8")).hexdigest()
        fields = settings_for_profile(self.profile).public()
        if self.profile == "openai":
            # Keep the existing OpenAI smoke identity readable.
            fields.pop("provider")
        return fields | {"api_mode": self.mode, "endpoint_sha256": endpoint_identity}


def settings_from_env(profile="openai"):
    raise RuntimeError("Historical live transport omitted from the public archive")


def _append_usage(path, event):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _token_count(usage, key):
    value = getattr(usage, key, None)
    if type(value) is not int or value < 0:
        raise ProviderError("The provider did not return valid usage counters.")
    return value


def _counts(usage, mode):
    input_key, output_key = (
        ("input_tokens", "output_tokens")
        if mode == "responses"
        else ("prompt_tokens", "completion_tokens")
    )
    cached = getattr(getattr(usage, input_key + "_details", None), "cached_tokens", None)
    if cached is None and mode == "chat_completions":
        cached = getattr(usage, "prompt_cache_hit_tokens", None)
    return {
        "input_tokens": _token_count(usage, input_key),
        "output_tokens": _token_count(usage, output_key),
        "total_tokens": _token_count(usage, "total_tokens"),
        "cached_input_tokens": cached,
        "reasoning_tokens": getattr(getattr(usage, output_key + "_details", None), "reasoning_tokens", None),
    }


class Provider:
    settings_from_env = staticmethod(settings_from_env)

    def __init__(self, settings, usage_log, *, client=None, request_scope=nullcontext,
                 trace_dir=None, context=None):
        self.settings = settings
        self.usage_log = Path(usage_log)
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        self._request_scope = request_scope
        self._trace_dir = Path(trace_dir) if trace_dir is not None else None
        self._context = context
        self._sequence = 0
        self.latest_call_id = None
        if self._trace_dir is not None:
            self._trace_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._sequence = max((int(path.stem) for path in self._trace_dir.glob("*.json")
                                  if re.fullmatch(r"[0-9]{8,}", path.stem)), default=0)
        if client is None:
            raise RuntimeError("Historical live transport omitted from the public archive")
        self._client = client
        self.responses = SimpleNamespace(create=self._create_responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    @property
    def api_key(self):
        return self.settings.api_key

    @property
    def base_url(self):
        return self.settings.base_url

    @classmethod
    def from_env(cls, usage_log, *, profile="openai", request_scope=nullcontext, trace_dir=None):
        return cls(settings_from_env(profile), usage_log, request_scope=request_scope, trace_dir=trace_dir)

    def close(self):
        self._client.close()

    def _save_trace(self, path, record):
        try:
            payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
            escaped_key = json.dumps(self.api_key, ensure_ascii=False)[1:-1]
            payload = payload.replace(escaped_key, "[redacted]")
            scratch = path.with_suffix(".tmp")
            fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(payload + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            scratch.replace(path)
        except (OSError, ValueError, TypeError):
            raise TraceWriteError("Could not persist the local K-Search model trace.") from None

    def _call_args(self, messages, output_limit):
        if self.settings.mode == "responses":
            limits = {"max_output_tokens": output_limit} if output_limit else {}
            return {"model": self.settings.model, "input": messages,
                    "reasoning": {"effort": self.settings.effort}, "store": False} | limits
        args = {"model": self.settings.model, "messages": messages, "reasoning_effort": self.settings.effort}
        if self.settings.profile == "deepseek":
            profile = settings_for_profile("deepseek")
            limits = {"max_tokens": output_limit} if output_limit is not None else {}
            return args | {"thinking": {"type": profile.thinking}} | limits
        limits = {"max_completion_tokens": output_limit} if output_limit else {}
        return args | {"store": False} | limits

    def _send(self, args):
        if self.settings.mode == "responses":
            return self._client.responses.create(**args)
        if self.settings.profile == "deepseek":
            args = args.copy()
            args["extra_body"] = {"thinking": args.pop("thinking")}
        return self._client.chat.completions.create(**args)

    def _create_chat(self, *, model, messages):
        # KS routes gpt-6-astra here because its original model-prefix list predates it.
        response = self._request(model=model, messages=messages, native_route="chat_completions")
        if self.settings.mode == "chat_completions":
            return response
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=response.output_text))],
            usage=response.usage,
            model=response.model,
        )

    def _create_responses(self, *, model, input, reasoning):
        if reasoning != {"effort": self.settings.effort}:
            raise ProviderError("The native call requested a different reasoning effort.")
        messages = [{"role": "user", "content": input}] if isinstance(input, str) else input
        response = self._request(model=model, messages=messages, native_route="responses")
        if self.settings.mode == "responses":
            return response
        return SimpleNamespace(
            output_text=response.choices[0].message.content,
            usage=response.usage,
            model=response.model,
        )

    def _request(self, *, model, messages, native_route, output_limit=None):
        if model != self.settings.model:
            raise ProviderError("The native call requested a different model.")
        mode = self.settings.mode
        event = self.settings.public() | {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "native_route": native_route,
            "status": "interrupted",
            "usage": None,
        }
        started = time.monotonic()
        args = self._call_args(messages, output_limit)
        trace_path = None
        if self._trace_dir is not None:
            self._sequence += 1
            self.latest_call_id = f"{self._sequence:08d}"
            event["call_id"] = self.latest_call_id
            trace_path = self._trace_dir / f"{self.latest_call_id}.json"
            trace = {"id": self.latest_call_id, "context": self._context() if self._context else {},
                     "request": args, "response": None}
            self._save_trace(trace_path, trace | event | {"status": "started"})
        try:
            with self._request_scope():
                response = self._send(args)
                if trace_path is not None:
                    trace["response"] = response.model_dump(mode="json", exclude_unset=True)
                    self._save_trace(trace_path, trace | event | {"status": "received"})
            if mode == "responses":
                status = getattr(response, "status", None)
                if status != "completed":
                    raise ProviderError("The Responses request did not complete.")
                reported_effort = getattr(getattr(response, "reasoning", None), "effort", None)
            else:
                reported_effort = None
            event["reported_effort"] = reported_effort if reported_effort == self.settings.effort else None
            event["usage"] = _counts(getattr(response, "usage", None), mode)
            if getattr(response, "model", None) != self.settings.model:
                raise ProviderError("The provider did not confirm the exact requested model.")
            if reported_effort is not None and reported_effort != self.settings.effort:
                raise ProviderError("The provider reported a different reasoning effort.")
            if self.settings.profile == "deepseek" and (
                    not response.choices or response.choices[0].finish_reason != "stop"):
                raise ProviderError("DeepSeek did not return a complete Chat Completions response.")
            content = (
                response.output_text
                if mode == "responses"
                else response.choices[0].message.content
            )
            if not isinstance(content, str) or not content.strip():
                raise ProviderError("The provider did not return the expected text output.")
            event["status"] = "ok"
            return response
        except Exception as exc:
            event["status"] = "error"
            event["error_type"] = type(exc).__name__
            status_code = getattr(exc, "status_code", None)
            if isinstance(status_code, int):
                event["http_status"] = status_code
            code = getattr(exc, "code", None)
            if isinstance(code, str) and code in RECORDED_API_ERRORS:
                event["provider_error_code"] = code
            if isinstance(exc, ProviderError):
                raise
            request_id = getattr(exc, "request_id", None)
            if isinstance(request_id, str) and re.fullmatch(r"req_[A-Za-z0-9_-]{1,100}", request_id):
                event["request_id"] = request_id
            raise ProviderError(f"Standalone API request failed ({type(exc).__name__}).") from None
        finally:
            event["wall_seconds"] = round(time.monotonic() - started, 6)
            if trace_path is not None:
                self._save_trace(trace_path, trace | event)
            _append_usage(self.usage_log, event)

    def smoke(self):
        # The native evaluator hands structured results back as plain prompt text.
        response = self._request(
            model=self.settings.model,
            messages=[{"role": "user", "content": (
                'An evaluator returned {"status":"ok","marker":"KSEARCH_SMOKE_7C82"}. '
                "Reply with the marker value only."
            )}],
            native_route="chat_completions",
            output_limit=512,
        )
        content = (
            response.output_text
            if self.settings.mode == "responses"
            else response.choices[0].message.content
        )
        if content.strip() != "KSEARCH_SMOKE_7C82":
            raise ProviderError("The model did not return the expected evaluator marker.")


def _smoke_directory(root, profile):
    settings_for_profile(profile)
    return root if profile == "openai" else root / profile


def latest_smoke_record(root, profile="openai"):
    """Read the latest canonical attempt written by the bounded smoke command."""
    root = _smoke_directory(root, profile)
    initial = root / "model-live.json"
    paths = {1: initial} if initial.is_file() else {}
    for path in root.glob("model-live-retry-*.json"):
        match = re.fullmatch(r"model-live-retry-([0-9]{4,})\.json", path.name)
        if match:
            attempt = int(match[1])
            if attempt >= 2 and path.name == f"model-live-retry-{attempt:04d}.json" and path.is_file():
                paths[attempt] = path
    if not paths:
        return None
    latest = max(paths)
    if len(paths) != latest:
        raise ProviderError("Live smoke attempt records are incomplete.")
    try:
        record = json.loads(paths[latest].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ProviderError("The latest live smoke record could not be read.") from None
    if (not isinstance(record, dict) or type(record.get("attempt")) is not int or record["attempt"] != latest
            or record.get("status") not in ("in_progress", "failed", "passed")):
        raise ProviderError("Invalid latest live smoke record.")
    return record


def _live_smoke(root, retry_failed, profile="openai"):
    raise RuntimeError("Historical live transport omitted from the public archive")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=("preflight", "live-smoke"))
    parser.add_argument("--provider", choices=tuple(PROFILES), default="deepseek")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.retry_failed and args.check != "live-smoke":
        parser.error("--retry-failed applies only to live-smoke")
    try:
        os.umask(0o077)
        if args.check == "preflight":
            print(json.dumps(settings_from_env(args.provider).public()))
        else:
            _live_smoke(Path(__file__).resolve().parent / "smoke", args.retry_failed, args.provider)
    except (ProviderError, TraceWriteError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
