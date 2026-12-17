"""Manage demo TTLs around SGLang's existing cache and generation API."""

import hashlib
import json
import os
import threading
import time
import uuid
from array import array
from dataclasses import dataclass, field
from urllib.request import Request, urlopen

from protocol import CheckError, validate_generation

TTL_SECONDS = {"5m": 300, "1h": 3600}
OUTPUT_BUDGET = 32


class Worker:
    def __init__(self, url, model):
        self.url = url.rstrip("/")
        self.model = model
        self.token = os.environ.get("KIMI_CACHE_LAB_TOKEN")
        info = self.request("/server_info")
        if (
            not info.get("enable_hierarchical_cache")
            or "hicache_storage_backend" not in info
            or info["hicache_storage_backend"]
            or info.get("allow_auto_truncate") is not False
        ):
            raise ValueError(
                "Worker must use HiCache without external storage or input truncation"
            )
        if info.get("explicit_cache_read_limit") is not True:
            raise ValueError("Worker does not support the explicit cache read limit")
        # DCP shards each logical radix page across physical pages.
        self.page_size = info["page_size"] * info.get("dcp_size", 1)
        self.context = info["context_length"]
        self.input_limit = info["max_req_input_len"]
        self.chunk = info.get("chunked_prefill_size")
        if model not in {item["id"] for item in self.request("/v1/models")["data"]}:
            raise ValueError("Unexpected Worker model")

    def request(self, path, payload=None):
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        with urlopen(
            Request(self.url + path, data=body, headers=headers), timeout=180
        ) as response:
            try:
                return json.loads(response.read().decode("utf-8", errors="strict"))
            except UnicodeDecodeError as exc:
                raise CheckError("Invalid UTF-8 in Worker response", "阻断") from exc

    def tokenize(self, text):
        return self.request(
            "/v1/tokenize",
            {"model": self.model, "prompt": text, "add_special_tokens": False},
        )["tokens"]

    def fits(self, input_tokens):
        return (
            input_tokens < self.input_limit
            and input_tokens + OUTPUT_BUDGET <= self.context
        )

    def generate(self, ids, salt, *, prewarm=False, read_limit=None):
        rid = uuid.uuid4().hex
        sampling = {"max_new_tokens": 0 if prewarm else OUTPUT_BUDGET, "temperature": 0}
        if not prewarm:
            sampling["stop"] = ["」", "\n"]
        started = time.monotonic()
        if read_limit is not None:
            sampling["custom_params"] = {"explicit_cache_read_limit": read_limit}
        data = self.request(
            "/generate",
            {
                "input_ids": ids,
                "cache_salt": salt,
                "rid": rid,
                "sampling_params": sampling,
            },
        )
        meta = validate_generation(data, rid, len(ids), prewarm)
        if read_limit is not None and meta["cached_tokens"] > read_limit:
            raise CheckError("Worker exceeded the explicit cache read limit", "阻断")
        return {
            "answer": data["text"],
            "rid": rid,
            "input_tokens": meta["prompt_tokens"],
            "cached_tokens": meta["cached_tokens"],
            "read_limit": read_limit,
            "sources": meta.get("cached_tokens_details"),
            "ms": round((time.monotonic() - started) * 1000, 1),
        }


@dataclass
class Page:
    expires: float


@dataclass
class Slot:
    lock: threading.Lock = field(default_factory=threading.Lock)
    salt: str = field(default_factory=lambda: uuid.uuid4().hex)
    pages: dict = field(default_factory=dict)
    next_cleanup: float = 0

    def eligible(self, pages, now):
        live = 0
        remaining = float("inf")
        for page in pages:
            entry = self.pages.get(page)
            if entry is None or entry.expires <= now:
                break
            live += 1
            remaining = min(remaining, entry.expires - now)
        return live, remaining if live else 0

    def publish(self, pages, now, ttl):
        for page in pages:
            entry = self.pages.get(page)
            if entry is None or entry.expires <= now:
                self.pages[page] = Page(now + ttl)

    def finish(self, pages, admitted, hit_pages, now, ttl):
        for index, (page, prior) in enumerate(zip(pages, admitted)):
            current = self.pages.get(page)
            # A concurrent request or reset may have replaced this page.
            if current is not prior:
                continue
            if current is None or current.expires <= now:
                if index >= hit_pages:
                    self.pages[page] = Page(now + ttl)
            else:
                current.expires = max(current.expires, now + ttl)

    def prune(self, now):
        if now >= self.next_cleanup:
            self.pages = {
                page: entry for page, entry in self.pages.items() if entry.expires > now
            }
            self.next_cleanup = now + 60


class CacheDemo:
    def __init__(self, worker, tenants, clock=time.monotonic, *, enable_1h=True):
        self.worker = worker
        self.clock = clock
        self.slots = {
            tenant: {ttl: Slot() for ttl in TTL_SECONDS if enable_1h or ttl == "5m"}
            for tenant in tenants
        }

    def prefix_pages(self, prefix):
        page_bytes = self.worker.page_size * array("q").itemsize
        ids = memoryview(array("q", prefix)).cast("B")
        fingerprint = hashlib.sha256()
        pages = []
        for end in range(page_bytes, len(ids) + 1, page_bytes):
            fingerprint.update(ids[end - page_bytes : end])
            pages.append(fingerprint.digest())
        return pages

    def status(self, tenant, prefix):
        return self._status(tenant, self.prefix_pages(prefix))

    def _status(self, tenant, pages):
        state = {}
        for ttl, slot in self.slots[tenant].items():
            with slot.lock:
                count, remaining = slot.eligible(pages, self.clock())
                state[ttl] = {
                    "remaining": remaining,
                    "eligible_tokens": count * self.worker.page_size,
                }
        return state

    def reset(self, tenant):
        for slot in self.slots[tenant].values():
            with slot.lock:
                slot.salt = uuid.uuid4().hex
                slot.pages.clear()
                slot.next_cleanup = 0

    def ask(
        self,
        tenant,
        prefix,
        question,
        ttl="5m",
        *,
        expected=None,
        other_markers=(),
        cancelled=None,
    ):
        slot = self.slots[tenant][ttl]
        ids = prefix + question
        if not prefix or not question:
            raise ValueError("Document and question are required")
        if not self.worker.fits(len(ids)):
            raise ValueError("Input exceeds this Worker's limit with output allowance")
        started = self.clock()
        pages = self.prefix_pages(prefix)
        page_size = self.worker.page_size
        prewarm = None

        # Publish newly computed prewarm pages atomically. Existing hits are
        # renewed only after the answer succeeds.
        with slot.lock:
            now = self.clock()
            slot.prune(now)
            live, _ = slot.eligible(pages, now)
            salt = slot.salt
            limit = live * page_size
            if live < len(pages):
                prewarm = self.worker.generate(
                    prefix, salt, prewarm=True, read_limit=limit
                )
                slot.publish(pages[live:], self.clock(), TTL_SECONDS[ttl])
                # This request just verified or computed the complete document.
                limit = len(pages) * page_size
            admitted = [slot.pages.get(page) for page in pages]

        generation = self.worker.generate(ids, salt, read_limit=limit)
        answer = generation["answer"]
        if any(marker in answer for marker in other_markers):
            raise CheckError("Response contains another answer marker", "阻断")
        if expected is not None and answer != expected:
            raise ValueError("Unexpected answer for this request")
        completed = self.clock()
        read = prewarm if prewarm is not None else generation
        with slot.lock:
            if cancelled and cancelled():
                raise ConnectionAbortedError("Demo client disconnected")
            if slot.salt == salt:
                hit_pages = (
                    min(read["cached_tokens"], generation["cached_tokens"]) // page_size
                )
                slot.finish(pages, admitted, hit_pages, completed, TTL_SECONDS[ttl])

        return {
            "answer": answer,
            "ttl": ttl,
            "prefix_tokens": len(prefix),
            "reused_tokens": read["cached_tokens"],
            "prewarm": prewarm,
            "generation": generation,
            "total_ms": round((self.clock() - started) * 1000, 1),
            "cache_status": self._status(tenant, pages),
        }
