"""Bounded DeepSeek calls; explicit thinking settings and auditable responses."""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def request_options(prompt, system_prompt, model, max_tokens, config):
    messages = ([{"role": "system", "content": system_prompt},
                 {"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt)
    result = dict(model=model, messages=messages, max_tokens=max_tokens, stream=False,
                  extra_body={"thinking": {"type": config["thinking"]}})
    if config["thinking"] == "enabled":
        result["reasoning_effort"] = config["reasoning_effort"]
    else:
        result["temperature"] = 1.0
        result["top_p"] = 1.0
    return result


def query_deepseek(prompt, system_prompt, model_name, max_tokens, log_path=None,
                   call_type="unknown", round_idx=-1):
    from openai import OpenAI
    config = json.loads((ROOT/"config.json").read_text())
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set the DEEPSEEK_API_KEY environment variable")
    options = request_options(prompt, system_prompt, model_name, max_tokens, config)
    started = time.monotonic()
    with OpenAI(api_key=key, base_url=config["base_url"],
                timeout=config["request_timeout_seconds"], max_retries=config["api_retries"]) as client:
        response = client.chat.completions.create(**options)
    usage = response.usage.model_dump() if response.usage else {}
    choice = response.choices[0]
    stamp = datetime.now(timezone.utc).isoformat()
    if log_path:
        usage_path = Path(log_path)
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        new = not usage_path.exists()
        with usage_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["timestamp","round_idx","call_type","input_tokens","output_tokens","total_tokens"])
            writer.writerow([stamp, round_idx, call_type, usage.get("prompt_tokens",0),
                             usage.get("completion_tokens",0), usage.get("total_tokens",0)])
        response_dir = usage_path.parent/"evaluation"/"provider_responses"
        response_dir.mkdir(parents=True, exist_ok=True)
        # The provider response includes reasoning and token details, but no key.
        receipt = {"timestamp": stamp, "elapsed_seconds": time.monotonic()-started,
                   "requested_model": model_name, "thinking": config["thinking"],
                   "response": response.model_dump()}
        path = response_dir/f"round{round_idx:03d}_{call_type}_{time.time_ns()}.json"
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    if choice.finish_reason != "stop" or not choice.message.content:
        raise RuntimeError(f"Incomplete DeepSeek response: finish_reason={choice.finish_reason}; see provider receipt")
    return choice.message.content
