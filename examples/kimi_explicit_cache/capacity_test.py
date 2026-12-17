"""Measure default/5m retention as 1h writes compete for GPU and HiCache."""

import argparse
import json
import re
import statistics
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from demo_cache import CacheDemo, TTL_SECONDS, Worker
from protocol import require, validate_generation
from synthetic import FILL

# (1h enabled, number of 1h writes). Group R ages the long entries before the 5m fill.
GROUPS = {
    "A": (False, 0),
    "B": (True, 0),
    "C": (True, 1),
    "D": (True, 2),
    "E": (True, 4),
    "R": (True, 4),
}
METRICS = {
    "kv_available_tokens",
    "kv_evictable_tokens",
    "mamba_available_tokens",
    "mamba_evictable_tokens",
    "hicache_host_used_tokens",
    "hicache_host_total_tokens",
    "hicache_host_mamba_used_states",
    "hicache_host_mamba_total_states",
    "evicted_tokens_total",
    "load_back_tokens_total",
    "hicache_dropped_tokens_total",
}


def emit(**row):
    print(json.dumps({"at": time.time(), **row}, ensure_ascii=False), flush=True)


def raw(worker, route, method="GET"):
    headers = {"Authorization": f"Bearer {worker.token}"} if worker.token else {}
    with urlopen(
        Request(worker.url + route, headers=headers, method=method), timeout=45
    ) as response:
        return response.read().decode()


def probe_prefix(worker, prefix, salt):
    # One input token and one output token beyond this aligned prefix leave
    # no extra full page to publish. Each admitted probe can measure TTFT.
    ids = prefix + [prefix[0]]
    rid = uuid.uuid4().hex
    body = json.dumps(
        {
            "input_ids": ids,
            "rid": rid,
            "cache_salt": salt,
            "stream": True,
            "sampling_params": {
                "max_new_tokens": 1,
                "ignore_eos": True,
                "temperature": 0,
                "custom_params": {"explicit_cache_read_limit": len(prefix)},
            },
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    if worker.token:
        headers["Authorization"] = f"Bearer {worker.token}"
    request = Request(worker.url + "/generate", data=body, headers=headers)
    started = time.monotonic()
    first = final = None
    done = False
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            frame = json.loads(payload)
            require(
                frame.get("meta_info", {}).get("id") == rid,
                "Unexpected response request ID",
                "阻断",
            )
            if first is None and frame.get("output_ids"):
                first = time.monotonic()
            final = frame
    require(
        done and first is not None, "Probe did not produce a complete one-token stream"
    )
    meta = validate_generation(final, rid, len(ids), False)
    require(meta["completion_tokens"] == 1, "Probe must generate exactly one token")
    require(
        meta["cached_tokens"] <= len(prefix), "Probe exceeded its read limit", "阻断"
    )
    return {
        "rid": rid,
        "cached_tokens": meta["cached_tokens"],
        "sources": meta.get("cached_tokens_details"),
        "input_tokens": len(ids),
        "completion_tokens": meta["completion_tokens"],
        "ttft_ms": round((first - started) * 1000, 1),
        "ms": round((time.monotonic() - started) * 1000, 1),
    }


def counters(worker):
    selected = {}
    for line in raw(worker, "/metrics").splitlines():
        match = re.fullmatch(r"sglang:(\w+)\{([^}]+)\} ([0-9.eE+-]+)", line)
        if not match:
            continue
        name, tags, value = match.groups()
        labels = dict(re.findall(r'(\w+)="([^"]*)"', tags))
        if name in METRICS and labels.get("tp_rank") == "0":
            pool = labels.get("pool", "kv")
            if name == "load_back_tokens_total" and pool == "mamba":
                selected["mamba_load_back_total"] = int(float(value))
            elif pool == "kv":
                selected[name] = selected.get(name, 0) + int(float(value))
    return selected


def make_documents(worker, page, length, count, label, filler):
    for ordinal in range(count):
        tag = worker.tokenize(f"\n{label} 文档 {ordinal:03d}。\n")
        require(len(tag) < page, "Document tag no longer fits on first page")
        needed = length - len(tag)
        yield tag + (filler * ((needed + len(filler) - 1) // len(filler)))[:needed]


def exercise(worker, group, trial, short_docs, long_docs, boundary=None, *, load):
    enabled, long_count = load
    now_offset = 0
    demo = CacheDemo(
        worker, ("lab",), clock=lambda: time.monotonic() + now_offset, enable_1h=enabled
    )
    raw(worker, "/flush_cache?timeout=30", "POST")
    start = counters(worker)
    state = demo.slots["lab"]
    short_salt = state["5m"].salt
    short_length = len(short_docs[0])
    long_written = 0

    def fill_long():
        for index, prefix in enumerate(long_docs[:long_count]):
            row = worker.generate(prefix, state["1h"].salt, prewarm=True, read_limit=0)
            state["1h"].publish(
                demo.prefix_pages(prefix), demo.clock(), TTL_SECONDS["1h"]
            )
            emit(
                event="write", group=group, trial=trial, tier="1h", ordinal=index, **row
            )
        return sum(len(ids) for ids in long_docs[:long_count])

    if group == "R":
        long_written = fill_long()
        retirement_before = counters(worker)
        now_offset = TTL_SECONDS["1h"] + 1
        eligible = [
            demo.status("lab", prefix)["1h"]["eligible_tokens"]
            for prefix in long_docs[:long_count]
        ]
        require(
            not any(eligible),
            "Retired 1h prefix remains eligible",
        )
        emit(
            event="retired",
            group=group,
            trial=trial,
            before=retirement_before,
            after=counters(worker),
            clock_offset=now_offset,
        )
        ordinal = long_count - 1
        prefix = long_docs[ordinal]
        aligned = len(prefix) // worker.page_size * worker.page_size
        resident = probe_prefix(worker, prefix[:aligned], state["1h"].salt)
        require(
            resident["cached_tokens"] == aligned,
            "No physical 1h copy after logical expiry",
        )
        emit(
            event="retired-native-copy",
            group=group,
            trial=trial,
            ordinal=ordinal,
            eligible_tokens=eligible[ordinal],
            **resident,
        )

    for index, prefix in enumerate(short_docs):
        row = worker.generate(prefix, short_salt, prewarm=True, read_limit=0)
        state["5m"].publish(demo.prefix_pages(prefix), demo.clock(), TTL_SECONDS["5m"])
        emit(event="write", group=group, trial=trial, tier="5m", ordinal=index, **row)
    if group != "R":
        long_written = fill_long()

    after_writes = counters(worker)
    gpu_count = 0
    combined_count = 0
    ttft = {"device": [], "host": [], "incomplete": []}
    device_only = True
    min_ttl = TTL_SECONDS["5m"]
    # Test newest to oldest and stop at the first incomplete read. Successful
    # probes add no full page, including when they load an existing host copy.
    order = [boundary[1]] if boundary else range(len(short_docs) - 1, -1, -1)
    for index in order:
        prefix = short_docs[index]
        eligible = demo.status("lab", prefix)["5m"]
        require(eligible["eligible_tokens"] == short_length, "Probe crossed its 5m TTL")
        min_ttl = min(min_ttl, eligible["remaining"])
        row = probe_prefix(worker, prefix, short_salt)
        hit, sources = row["cached_tokens"], row["sources"]
        emit(
            event="probe",
            group=group,
            trial=trial,
            ordinal=index,
            ttl=eligible["remaining"],
            **row,
        )
        if hit == short_length:
            require(
                isinstance(sources, dict)
                and sources["device"] + sources["host"] == hit,
                "Missing or inconsistent cache source",
            )
        if boundary:
            layer, _, expected_hit = boundary
            full_hit = hit == short_length and bool(
                layer != "gpu" or (sources and sources.get("device") == short_length)
            )
            passed = None if expected_hit is None else full_hit == expected_hit
            emit(
                event="boundary",
                group=group,
                trial=trial,
                layer=layer,
                ordinal=index,
                expected_full_hit=expected_hit,
                full_hit=full_hit,
                passed=passed,
                **row,
            )
            return passed
        if hit < short_length:
            ttft["incomplete"].append(row["ttft_ms"])
            break
        combined_count += 1
        ttft["device" if sources["device"] == short_length else "host"].append(
            row["ttft_ms"]
        )
        device_only = device_only and sources["device"] == short_length
        gpu_count += device_only
    require(
        combined_count < len(short_docs), "Default working set did not reach a miss"
    )
    return {
        "group": group,
        "trial": trial,
        "enabled": enabled,
        "long_documents": long_count,
        "long_written_tokens": long_written,
        "long_page_aligned_tokens": sum(
            len(ids) // worker.page_size * worker.page_size
            for ids in long_docs[:long_count]
        ),
        "gpu_documents": gpu_count,
        "gpu_tokens": gpu_count * short_length,
        "gpu_cpu_documents": combined_count,
        "gpu_cpu_tokens": combined_count * short_length,
        "min_probe_ttl_s": min_ttl,
        "ttft_ms": {
            name: round(statistics.median(values), 1) if values else None
            for name, values in ttft.items()
        },
        "metrics_empty": start,
        "metrics_filled": after_writes,
        "metrics_probed": counters(worker),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--isolated-worker",
        action="store_true",
        help="confirm this dedicated Worker can be flushed",
    )
    parser.add_argument("--url", default="http://127.0.0.1:38121")
    parser.add_argument("--model", default="kimi-cache-lab")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list("ABCDE"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--first-round", type=int, default=1)
    parser.add_argument("--documents", type=int, default=52)
    parser.add_argument("--default-prefix-tokens", type=int, default=65280)
    parser.add_argument("--long-prefix-tokens", type=int, default=299744)
    parser.add_argument(
        "--boundary-file",
        type=Path,
        help="rebuild the selected groups to verify median boundaries as first reads",
    )
    parser.add_argument(
        "--baseline-file",
        type=Path,
        help="size 1h writes to 10, 20, and 40 percent of a calibrated A run",
    )
    parser.add_argument(
        "--first-read",
        type=int,
        metavar="ORDINAL",
        help="fill one group, then probe only the specified default document",
    )
    args = parser.parse_args()
    if not args.isolated_worker or args.rounds < 1 or args.documents < 1:
        parser.error("requires --isolated-worker and positive rounds/documents")
    if args.first_read is not None and (
        args.boundary_file
        or len(args.groups) != 1
        or not 0 <= args.first_read < args.documents
    ):
        parser.error(
            "--first-read needs one group, a valid ordinal and no --boundary-file"
        )
    worker = Worker(args.url, args.model)
    page = worker.page_size
    if (
        args.default_prefix_tokens < page
        or args.default_prefix_tokens % page
        or args.long_prefix_tokens < page
        or not worker.fits(max(args.default_prefix_tokens, args.long_prefix_tokens) + 1)
        or (args.baseline_file and args.long_prefix_tokens % page)
    ):
        parser.error("prefix lengths must fit the Worker and use aligned test pages")
    info = worker.request("/server_info")
    boundary_rows = None
    groups = GROUPS
    if args.baseline_file:
        baseline = [
            json.loads(line) for line in args.baseline_file.read_text().splitlines()
        ]
        config = next((row for row in baseline if row["event"] == "config"), {})
        require(
            config.get("short_prefix") == args.default_prefix_tokens
            and config.get("short_documents") == args.documents
            and config.get("model") == worker.model
            and config.get("page") == page
            and config.get("gpu_capacity") == info["max_total_num_tokens"]
            and config.get("engine") == info["version"],
            "Baseline must use the same model, default corpus and cache page size",
        )
        runs = [
            row["gpu_cpu_tokens"]
            for row in baseline
            if row.get("event") == "result" and row.get("group") == "A"
        ]
        require(bool(runs) and min(runs) > 0, "Baseline needs a nonzero A result")
        capacity = int(statistics.median(runs))
        groups = GROUPS | {
            group: (True, max(1, capacity * percent // (100 * args.long_prefix_tokens)))
            for group, percent in (("C", 10), ("D", 20), ("E", 40), ("R", 40))
        }
    if args.boundary_file:
        boundary_rows = [
            json.loads(line) for line in args.boundary_file.read_text().splitlines()
        ]
        config = next((row for row in boundary_rows if row["event"] == "config"), {})
        require(
            config.get("short_prefix") == args.default_prefix_tokens
            and config.get("long_prefix") == args.long_prefix_tokens
            and config.get("short_documents") == args.documents
            and config.get("model", worker.model) == worker.model
            and config.get("page") == page
            and config.get("gpu_capacity") == info["max_total_num_tokens"]
            and config.get("engine") == info["version"],
            "Boundary replay must match the measured Worker and corpus",
        )
        groups = groups.copy()
        for group in args.groups:
            loads = {
                (row["enabled"], row["long_documents"])
                for row in boundary_rows
                if row["event"] == "result" and row["group"] == group
            }
            require(len(loads) == 1, f"Expected one measured pressure load for {group}")
            groups[group] = loads.pop()
    filler = worker.tokenize(FILL)
    short_docs = list(
        make_documents(
            worker, page, args.default_prefix_tokens, args.documents, "默认池", filler
        )
    )
    max_long_documents = max(1, *(groups[group][1] for group in args.groups))
    long_docs = list(
        make_documents(
            worker, page, args.long_prefix_tokens, max_long_documents, "长效池", filler
        )
    )
    require(
        len({tuple(x[:page]) for x in short_docs + long_docs})
        == len(short_docs) + len(long_docs),
        "Duplicate first pages",
    )
    emit(
        event="config",
        model=worker.model,
        page=page,
        gpu_capacity=info["max_total_num_tokens"],
        context=worker.context,
        engine=info["version"],
        short_documents=len(short_docs),
        short_prefix=len(short_docs[0]),
        long_prefix=len(long_docs[0]),
        long_documents={group: groups[group][1] for group in args.groups},
        probe_output_tokens=1,
    )
    # Warm up the streamed decode shape outside the counted fills and probes.
    salt = uuid.uuid4().hex
    worker.generate(short_docs[0], salt, prewarm=True, read_limit=0)
    warmup = probe_prefix(worker, short_docs[0], salt)
    emit(event="probe-warmup", **warmup)
    require(
        warmup["cached_tokens"] == args.default_prefix_tokens
        and warmup["sources"] == {"device": args.default_prefix_tokens, "host": 0},
        "Warmup must prove a complete GPU KV hit for the test length",
    )
    if args.first_read is not None:
        group = args.groups[0]
        exercise(
            worker,
            group,
            args.first_round,
            short_docs,
            long_docs,
            boundary=("gpu_cpu", args.first_read, None),
            load=groups[group],
        )
        return
    if boundary_rows is not None:
        results = []
        for group in args.groups:
            for layer in ("gpu", "gpu_cpu"):
                med = int(
                    statistics.median(
                        r[f"{layer}_documents"]
                        for r in boundary_rows
                        if r["event"] == "result" and r["group"] == group
                    )
                )
                last_full = len(short_docs) - med
                cases = ((last_full, True), (last_full - 1, False))
                for ordinal, expected_hit in cases:
                    if 0 <= ordinal < len(short_docs):
                        results.append(
                            exercise(
                                worker,
                                group,
                                1,
                                short_docs,
                                long_docs,
                                boundary=(layer, ordinal, expected_hit),
                                load=groups[group],
                            )
                        )
        require(
            all(results),
            "An independent first-read capacity boundary differed from the main run",
        )
        return
    measurements = {group: [] for group in args.groups}
    for trial in range(args.first_round, args.first_round + args.rounds):
        for group in args.groups:
            row = exercise(
                worker, group, trial, short_docs, long_docs, load=groups[group]
            )
            measurements[group].append(row)
            emit(event="result", **row)
    for group, rows in measurements.items():
        emit(
            event="summary",
            group=group,
            **{
                key: {
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                }
                for key in ("gpu_tokens", "gpu_cpu_tokens")
                for values in ([row[key] for row in rows],)
            },
        )


if __name__ == "__main__":
    main()
