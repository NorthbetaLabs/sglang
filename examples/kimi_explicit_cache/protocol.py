"""Native SGLang /generate response checks for the synthetic retrieval task."""

import hashlib
import json


class CheckError(Exception):
    def __init__(self, message, status="失败"):
        super().__init__(message)
        self.status = status


def require(condition, message, status="失败"):
    if not condition:
        raise CheckError(message, status)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def integer(obj, key):
    value = obj.get(key)
    require(value is not None, f"缺少 {key}", "待核")
    require(type(value) is int and value >= 0, f"无效数值 {key}")
    return value


def validate_generation(data, rid, input_tokens, prewarm):
    require(isinstance(data, dict), "Worker response is not an object")
    require("error" not in data, "Worker returned an error")
    meta = data.get("meta_info")
    require(isinstance(meta, dict), "Missing Worker metadata")
    require(meta.get("id") == rid, "Unexpected Worker request ID", "阻断")
    text, ids = data.get("text"), data.get("output_ids")
    require(isinstance(text, str) and isinstance(ids, list), "Missing Worker output")
    require(
        "\ufffd" not in text and not any(0xD800 <= ord(c) <= 0xDFFF for c in text),
        "Invalid Unicode in Worker output",
        "阻断",
    )
    require(
        all(type(token) is int and token >= 0 for token in ids),
        "Invalid output token IDs",
    )
    finish = meta.get("finish_reason")
    require(
        isinstance(finish, dict) and finish.get("type") in {"stop", "length"},
        "Worker did not complete the request",
    )
    require(
        integer(meta, "prompt_tokens") == input_tokens, "Worker input length changed"
    )
    require(
        integer(meta, "completion_tokens") == len(ids), "Worker output length mismatch"
    )
    require(
        integer(meta, "cached_tokens") <= input_tokens,
        "Cache hit exceeds input length",
        "阻断",
    )
    if prewarm:
        require(not ids and not text, "Zero-output prewarm generated content")
    return meta
