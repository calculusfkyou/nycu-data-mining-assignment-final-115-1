"""Stdlib OpenAI-compatible vLLM client, resume-safe JSONL cache, and deterministic dry-run mock."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from config import (
    DEFAULT_API_KEY_FILE,
    DEFAULT_BASE_URL,
    DEFAULT_ENABLE_THINKING,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
)
from schemas import extract_json_object


def load_api_key(key_file: Path = DEFAULT_API_KEY_FILE) -> str:
    """Read API key from VLLM_API_KEY env var or local key file (never hardcoded)."""
    env_key = os.environ.get("VLLM_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    return ""


class VLLMClient:
    """Lightweight OpenAI-compatible HTTP client using Python stdlib only."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        timeout: int = 180,
        enable_thinking: bool = DEFAULT_ENABLE_THINKING,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else load_api_key()
        self.timeout = timeout
        self.enable_thinking = enable_thinking

    def complete_json(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any],
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        seed: int = DEFAULT_SEED,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_retries: int = 2,
        validator_fn: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        cur_messages = list(messages)
        cur_max_tokens = int(max_tokens)
        cur_temp = float(temperature)
        last_err: Exception | None = None
        last_raw_content = ""

        for attempt in range(max_retries + 1):
            body: dict[str, Any] = {
                "model": self.model,
                "messages": cur_messages,
                "temperature": cur_temp,
                "top_p": top_p,
                "seed": seed + attempt,
                "max_tokens": cur_max_tokens,
                "response_format": response_format,
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            }
            data = json.dumps(body).encode("utf-8")
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.monotonic() - t0) * 1000.0
                msg = raw["choices"][0]["message"]
                content = msg.get("content")
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                if content is None or not str(content).strip():
                    raise ValueError(
                        f"Empty content (finish_reason={raw['choices'][0].get('finish_reason')}, "
                        f"reasoning_chars={len(reasoning)}); thinking may have truncated output"
                    )
                last_raw_content = str(content)
                parsed = extract_json_object(last_raw_content)
                validated = validator_fn(parsed) if validator_fn is not None else None
                usage = raw.get("usage", {})
                return {
                    "parsed": parsed,
                    "validated": validated,
                    "raw_content": last_raw_content,
                    "reasoning_chars": len(reasoning),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "latency_ms": round(latency_ms, 1),
                    "model_returned": raw.get("model", self.model),
                }
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
                last_err = e
                if attempt < max_retries:
                    err_s = str(e)
                    if "Empty content" in err_s or "truncated" in err_s:
                        cur_max_tokens = min(6144, int(cur_max_tokens * 1.5))
                    elif validator_fn is not None and last_raw_content:
                        cur_messages = list(messages) + [
                            {"role": "assistant", "content": last_raw_content[:2000]},
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous JSON failed validation with error: {err_s[:300]}. "
                                    "Return ONLY corrected valid JSON matching the exact required schema and all q_idx values."
                                ),
                            },
                        ]
                        cur_temp = 0.15
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"vLLM call failed after {max_retries + 1} attempts ({self.base_url}): {last_err}")


class MockDryRunClient:
    """Deterministic zero-GPU mock client producing schema-valid JSON grounded in input text."""

    def __init__(self, model: str = "mock-dry-run") -> None:
        self.model = model

    def complete_json(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any],
        validator_fn: Callable[[dict[str, Any]], Any] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        schema_name = response_format["json_schema"]["name"]
        user_txt = messages[-1]["content"]
        # Estimate realistic token counts from character lengths
        in_tok = int(sum(len(m["content"].split()) for m in messages) * 1.33)

        # Extract interview answer snippet for grounded mock quote
        ans_marker = "Interview Answer:\n"
        if ans_marker in user_txt:
            ans_body = user_txt.split(ans_marker, 1)[1].split("\n\n", 1)[0].strip()
        elif "Original Interview Answer:\n" in user_txt:
            ans_body = user_txt.split("Original Interview Answer:\n", 1)[1].split("\n\n", 1)[0].strip()
        else:
            ans_body = ""
        snippet = " ".join(ans_body.split()[:8]) if ans_body else "NONE"

        # Determine number of q_idx entries requested
        import re
        q_idxs = [int(m) for m in re.findall(r"^\s*\[(\d+)\]\s+", user_txt, flags=re.MULTILINE)]
        if not q_idxs:
            q_idxs = [int(m) for m in re.findall(r'"q_idx"\s*:\s*(\d+)', user_txt)]
        n_q = max(q_idxs) + 1 if q_idxs else 1

        # Deterministic cyclic evasion label by q_idx + prompt length
        ev_cycle = [
            ("Explicit", "Clear Reply", "Sufficient"),
            ("Implicit", "Ambivalent", "Partial"),
            ("Dodging", "Ambivalent", "Missing"),
            ("Declining to answer", "Clear Non-Reply", "Refused"),
        ]
        h_seed = len(user_txt)

        if schema_name == "clarity_exp1_direct":
            ev9, cl3, _ = ev_cycle[h_seed % len(ev_cycle)]
            parsed = {"evasion_9class": ev9, "clarity_3class": cl3}
        elif schema_name == "clarity_exp2_joint":
            preds = []
            for qi in range(n_q):
                ev9, cl3, _ = ev_cycle[(h_seed + qi) % len(ev_cycle)]
                preds.append({"q_idx": qi, "evasion_9class": ev9, "clarity_3class": cl3})
            parsed = {"predictions": preds}
        elif schema_name in {"clarity_exp3_evidence", "clarity_exp5_judge", "clarity_exp6_judge"}:
            preds = []
            for qi in range(n_q):
                ev9, cl3, suff = ev_cycle[(h_seed + qi) % len(ev_cycle)]
                item = {
                    "q_idx": qi,
                    "requested_info": f"[DRY-RUN] info slot for sub-question {qi}",
                    "answer_evidence_quote": snippet if suff != "Missing" else "NONE",
                    "missing_info": "none" if suff == "Sufficient" else f"[DRY-RUN] missing detail for q{qi}",
                    "evidence_sufficiency": suff,
                    "evasion_9class": ev9,
                    "clarity_3class": cl3,
                }
                if schema_name in {"clarity_exp5_judge", "clarity_exp6_judge"}:
                    item["arbitration_reason"] = f"[DRY-RUN] verified evidence sufficiency={suff} for q{qi}"
                preds.append(item)
            parsed = {"predictions": preds}
        elif schema_name == "clarity_exp6_analyst":
            parsed = {
                "requirements": [
                    {
                        "q_idx": qi,
                        "requested_info": f"[DRY-RUN] requested slot q{qi}",
                        "expected_answer_form": "direct factual commitment",
                    }
                    for qi in range(n_q)
                ]
            }
        elif schema_name == "clarity_exp6_extractor":
            parsed = {
                "evidence": [
                    {
                        "q_idx": qi,
                        "answer_evidence_quote": snippet,
                        "missing_info": "none" if qi % 2 == 0 else "specific date/number",
                    }
                    for qi in range(n_q)
                ]
            }
        else:
            raise ValueError(f"Unsupported mock schema: {schema_name}")

        raw_content = json.dumps(parsed, ensure_ascii=False)
        validated = validator_fn(parsed) if validator_fn is not None else None
        return {
            "parsed": parsed,
            "validated": validated,
            "raw_content": raw_content,
            "reasoning_chars": 0,
            "prompt_tokens": in_tok,
            "completion_tokens": int(len(raw_content.split()) * 1.33) + 4,
            "latency_ms": 0.5,
            "model_returned": self.model,
        }


class JSONLCache:
    """Thread-safe append-only resume-safe JSONL cache keyed by (exp, model, split, unit_id, prompt_hash, think)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._index: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "cache_key" in rec:
                        self._index[rec["cache_key"]] = rec

    @staticmethod
    def make_key(
        exp_name: str,
        model: str,
        split: str,
        unit_id: str,
        p_hash: str,
        enable_thinking: bool = False,
    ) -> str:
        t_flag = 1 if enable_thinking else 0
        return f"{exp_name}|{model}|{split}|{unit_id}|{p_hash}|think={t_flag}"

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._index.get(key)

    def put(self, record: dict[str, Any]) -> None:
        key = record["cache_key"]
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            self._index[key] = record
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def all_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._index.values())
