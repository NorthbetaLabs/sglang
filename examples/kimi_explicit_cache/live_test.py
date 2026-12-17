"""Run short, TTL, HiCache and long scenarios against the assigned Worker."""

import fcntl
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from demo_cache import CacheDemo, TTL_SECONDS
from protocol import CheckError, require


def checked_ask(demo, fixture, question, tenant="A", ttl="5m", label="", markers=()):
    expected = fixture["answers"][question]
    result = demo.ask(
        tenant,
        fixture["prefix"],
        fixture["questions"][question],
        ttl,
        expected=expected,
        other_markers=set(markers) - {expected},
    )
    print(
        json.dumps(
            {"case": label, "tenant": tenant, "question": question + 1, **result},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


def short(ask, examples, demo, worker):
    sample = examples.fixture(15872, "A2")
    first = ask(sample, 0, label="short-cold")
    require(
        first["prewarm"]["cached_tokens"] == 0 and first["reused_tokens"] == 0,
        "New namespace already has a cache hit",
    )
    require(
        first["generation"]["cached_tokens"] == 15872,
        "First prewarm did not take effect",
    )
    for q in range(10):
        hit = ask(sample, q, label="short-warm")
        require(
            hit["prewarm"] is None and hit["reused_tokens"] == 15872,
            "Incomplete short prefix hit",
        )

    demo.reset("A")
    lcp_start = ask(sample, 0, label="lcp-original")
    require(
        lcp_start["reused_tokens"] == 0, "LCP case did not start from a fresh partition"
    )
    partial = examples.extend(sample)
    edited = ask(partial, 1, label="extended-document")
    require(
        0 < edited["reused_tokens"] == len(sample["prefix"]) < len(partial["prefix"]),
        "Extended document did not reuse the known KDA checkpoint",
    )
    for tenant, ttl in (("A", "1h"), ("B", "5m")):
        raw = worker.generate(
            sample["prefix"] + [sample["prefix"][0]],
            demo.slots[tenant][ttl].salt,
            prewarm=True,
        )
        print(
            json.dumps(
                {"case": "native-salt-control", "tenant": tenant, "ttl": ttl, **raw}
            ),
            flush=True,
        )
        require(raw["cached_tokens"] == 0, "Physical salt isolation failed", "阻断")
        cold = ask(sample, 1, tenant, ttl, label="isolation")
        require(cold["prewarm"]["cached_tokens"] == 0, "Cache hit across tenant or TTL")
        require(
            ask(sample, 2, tenant, ttl, label="isolated-warm")["reused_tokens"]
            == 15872,
            "Incomplete hit in independently warmed namespace",
        )

    a1, edited_a1 = (examples.fixture(3840, name) for name in ("A1", "A1-edit"))
    common = next(
        i for i, (a, b) in enumerate(zip(a1["prefix"], edited_a1["prefix"])) if a != b
    )
    ask(a1, 0, label="before-middle-edit")
    observed = ask(edited_a1, 5, label="middle-edit")
    require(
        observed["reused_tokens"] <= common, "Reuse exceeds the shared prefix", "阻断"
    )

    boundary = (3840 + worker.page_size - 1) // worker.page_size * worker.page_size
    for prefix in (boundary - 1, boundary, 15873):
        expected_hit = prefix // worker.page_size * worker.page_size
        demo.reset("A")
        row = ask(examples.fixture(prefix), 0, label=f"edge-{prefix}")
        require(
            row["generation"]["cached_tokens"] == expected_hit, "Unexpected aligned hit"
        )

    # Each request carries its own answer and engine request ID.
    with ThreadPoolExecutor(max_workers=2) as executor:
        for left, right in (("A", "A"), ("A", "B")):
            a = executor.submit(ask, sample, 3, left, label="concurrent")
            b = executor.submit(ask, sample, 6, right, label="concurrent")
            require(
                a.result()["generation"]["rid"] != b.result()["generation"]["rid"],
                "Responses share a request ID",
            )


def wait_until(deadline):
    time.sleep(max(0, deadline - time.monotonic()))


def expiry(ask, examples):
    original = examples.fixture(15872, "A2")
    extended = examples.extend(original)
    unrelated = examples.fixture(15872, "B1")
    ask(original, 0, label="5m-start")
    ask(extended, 0, label="5m-shared-start")
    ask(unrelated, 0, label="5m-unrelated-start")
    ask(original, 0, ttl="1h", label="1h-start")
    started = time.monotonic()
    wait_until(started + 180)
    require(
        ask(original, 1, label="5m-sliding")["reused_tokens"] == 15872,
        "5m prefix did not hit before the initial expiry",
    )
    wait_until(started + 361)
    require(
        ask(original, 2, label="5m-sliding-beyond-old-expiry")["reused_tokens"]
        == 15872,
        "5m renewal did not survive the initial expiry",
    )
    b = ask(unrelated, 1, label="5m-unrelated-expired")
    require(
        b["prewarm"]["read_limit"] == 0 and b["reused_tokens"] == 0,
        "An unrelated 5m document was renewed",
        "阻断",
    )
    tail = ask(extended, 1, label="5m-tail-expired")
    require(
        tail["prewarm"]["read_limit"] == tail["reused_tokens"] == 15872,
        "Expected only still-live shared pages",
        "阻断",
    )
    require(
        ask(original, 1, ttl="1h", label="1h-still-live")["reused_tokens"] == 15872,
        "Default pool or idle expiry affected 1h",
    )


def hour(ask, examples, worker, demo):
    prefix_length = (3840 + worker.page_size - 1) // worker.page_size * worker.page_size
    sample = examples.fixture(prefix_length)
    ask(sample, 0, ttl="1h", label="1h-real-start")
    initial = time.monotonic()
    wait_until(initial + TTL_SECONDS["1h"] + 1)
    # Capacity runs may reset the physical cache during the wait. Restore a
    # native control copy if needed, without touching the Demo's TTL metadata.
    with Path("capacity.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        prefix = sample["prefix"]
        salt = demo.slots["A"]["1h"].salt
        require(
            demo.status("A", prefix)["1h"]["eligible_tokens"] == 0,
            "1h entry is still eligible after its natural deadline",
        )
        probe = prefix + [prefix[0]]
        row = worker.generate(probe, salt, prewarm=True, read_limit=len(prefix))
        print(json.dumps({"case": "1h-native-before", **row}), flush=True)
        if row["cached_tokens"] == 0:
            seeded = worker.generate(prefix, salt, prewarm=True, read_limit=0)
            print(json.dumps({"case": "1h-native-reseed", **seeded}), flush=True)
            row = worker.generate(probe, salt, prewarm=True, read_limit=len(prefix))
        print(
            json.dumps(
                {
                    "case": "1h-native-positive",
                    "elapsed_s": time.monotonic() - initial,
                    **row,
                }
            ),
            flush=True,
        )
        require(
            row["cached_tokens"] == len(prefix),
            "No physical 1h copy to challenge expiry",
        )
        result = ask(sample, 1, ttl="1h", label="1h-real-expired")
        require(
            result["reused_tokens"] == 0 and result["prewarm"]["read_limit"] == 0,
            "Expired 1h copy was reused",
            "阻断",
        )


def host_counter(worker):
    headers = {"Authorization": f"Bearer {worker.token}"} if worker.token else {}
    with urlopen(
        Request(worker.url + "/metrics", headers=headers), timeout=10
    ) as response:
        body = response.read().decode("utf-8")
    values = []
    rank0 = []
    for labels, count in re.findall(
        r"^sglang:load_back_tokens_total\{([^}]+)\} ([0-9.eE+-]+)$", body, re.MULTILINE
    ):
        if 'pool="kv"' in labels:
            values.append(float(count))
            if re.search(
                r'(?:^|,)(?:tp_rank|tensor_parallel_rank|rank)="0"(?:,|$)', labels
            ):
                rank0.append(float(count))
    if len(rank0) == 1:
        return rank0[0]
    if len(set(values)) == 1:
        return values[0]
    if (
        not values
        and "sglang:load_back_tokens_total{" not in body
        and "# TYPE sglang:hicache_backup_tokens_total counter" in body
    ):
        # This Worker registers the load-back series on its first transfer.
        return 0
    raise ValueError("No unambiguous HiCache H2D metric")


def cpu(ask, examples, worker, clock_offset):
    sample = fixed_lookup(examples.fixture(15872, "A2"))
    filler = examples.fixture(65280)
    baseline = worker.generate(
        sample["prefix"] + sample["questions"][1], uuid.uuid4().hex, read_limit=0
    )
    print(json.dumps({"case": "cpu-independent-cold", **baseline}), flush=True)
    require(
        baseline["answer"] == sample["answers"][1],
        "Cold control did not match the CPU lookup fixture",
    )
    ask(sample, 0, label="cpu-write")
    ask(sample, 0, "B", label="cpu-expiry-write")
    pool = worker.request("/server_info")["max_total_num_tokens"]
    for _ in range(pool // len(filler["prefix"]) + 2):
        row = worker.generate(
            filler["prefix"], uuid.uuid4().hex, prewarm=True, read_limit=0
        )
        require(
            row["cached_tokens"] == 0, "Unexpected hit in pressure namespace", "阻断"
        )
    before = host_counter(worker)
    try:
        returned = ask(sample, 1, label="host-read")
    finally:
        loaded = host_counter(worker) - before
        print(
            json.dumps({"case": "host-load-metric", "h2d_tokens": loaded}), flush=True
        )
    require(
        returned["prewarm"] is None
        and returned["reused_tokens"] == 15872
        and returned["generation"]["sources"] == {"device": 0, "host": 15872}
        and loaded == 15872,
        "No verified GPU eviction and host restore",
    )
    device = ask(sample, 2, label="device-read")
    require(
        device["generation"]["sources"] == {"device": 15872, "host": 0},
        "No device hit after load-back",
    )
    clock_offset[0] = 301
    before_expired = host_counter(worker)
    expired = ask(sample, 1, "B", label="host-expired")
    stale_load = host_counter(worker) - before_expired
    print(
        json.dumps({"case": "host-expired-metric", "h2d_tokens": stale_load}),
        flush=True,
    )
    require(
        expired["reused_tokens"] == 0 and stale_load == 0,
        "Expired request loaded old host cache",
        "阻断",
    )


def restart(ask, examples, worker):
    prefix_length = (3840 + worker.page_size - 1) // worker.page_size * worker.page_size
    sample = examples.fixture(prefix_length)
    startup = worker.request("/server_info")["startup_time"]
    require(startup is not None, "Worker omitted its startup identity")
    ask(sample, 0, ttl="1h", label="restart-prewarm")
    require(
        ask(sample, 1, ttl="1h", label="restart-before")["reused_tokens"]
        == prefix_length,
        "No cache hit before restart",
    )
    print(json.dumps({"case": "waiting-for-worker-restart"}), flush=True)
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        try:
            current = worker.request("/server_info")["startup_time"]
        except (URLError, OSError):
            current = None
        if current is not None and current != startup:
            cold = ask(sample, 2, ttl="1h", label="restart-after")
            require(
                cold["prewarm"] is None and cold["reused_tokens"] == 0,
                "Restart did not exercise safe generation from full input",
            )
            return
        time.sleep(5)
    raise TimeoutError("Did not observe the replacement Worker")


def long_inputs(ask, examples, worker):
    failures = []
    for size in (32768, 65536, 300000):
        if not worker.fits(size):
            failures.append((size, "capacity"))
            print(
                json.dumps({"case": "capacity-blocked", "input_tokens": size}),
                flush=True,
            )
            continue
        sample = examples.fixture(size - 256, chunk=worker.chunk)
        for q in (0, 4, 9):
            try:
                cold = worker.generate(
                    sample["prefix"] + sample["questions"][q], uuid.uuid4().hex
                )
                print(
                    json.dumps(
                        {"case": f"{size}-cold", "question": q + 1, **cold},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                require(
                    cold["cached_tokens"] == 0,
                    "Unexpected hit in cold namespace",
                    "阻断",
                )
                expected = sample["answers"][q]
                require(
                    not any(
                        marker != expected and marker in cold["answer"]
                        for answers in examples.markers.values()
                        for marker in answers
                    ),
                    "Cold control contains another answer marker",
                    "阻断",
                )
                require(
                    cold["input_tokens"] == size and cold["answer"] == expected,
                    "Independent cold control failed",
                )
                warm = ask(sample, q, label=f"{size}-shared")
                phase = warm["generation"]
                require(
                    phase["input_tokens"] == size and phase["cached_tokens"] > 0,
                    "No validated model hit at the intended length",
                )
            except (CheckError, ValueError) as exc:
                if isinstance(exc, CheckError) and exc.status == "阻断":
                    raise
                failures.append((size, q + 1))
                print(
                    json.dumps(
                        {
                            "case": "long-failure",
                            "input_tokens": size,
                            "question": q + 1,
                            "reason": str(exc),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    require(not failures, f"Long-context cases failed: {failures}")


def fixed_lookup(fixture):
    first = fixture["questions"][0]
    return {
        **fixture,
        "questions": [[question[0]] + first[1:] for question in fixture["questions"]],
        "answers": [fixture["answers"][0]] * len(fixture["questions"]),
    }


def long_prefix_control(ask, examples, worker):
    fixture = fixed_lookup(examples.fixture(299744, chunk=worker.chunk))
    for ttl in ("5m", "1h"):
        start = ask(fixture, 0, ttl=ttl, label="300000-fixture-first")
        hit = ask(fixture, 2, ttl=ttl, label="300000-fixture-hit")
        require(
            start["reused_tokens"] == 0
            and hit["reused_tokens"] == 299744 // worker.page_size * worker.page_size
            and hit["generation"]["input_tokens"] == 300000,
            "300K fixed-lookup fixture failed isolation or reuse",
        )


def run(worker, examples, suite):
    clock_offset = [0]
    demo = CacheDemo(
        worker, ("A", "B"), clock=lambda: time.monotonic() + clock_offset[0]
    )
    markers = {marker for values in examples.markers.values() for marker in values}

    def ask(*args, **kwargs):
        return checked_ask(demo, *args, **kwargs, markers=markers)

    if suite == "short":
        short(ask, examples, demo, worker)
    elif suite == "ttl":
        expiry(ask, examples)
    elif suite == "hour":
        hour(ask, examples, worker, demo)
    elif suite == "cpu":
        cpu(ask, examples, worker, clock_offset)
    elif suite == "restart":
        restart(ask, examples, worker)
    else:
        diagnostic = None
        try:
            long_inputs(ask, examples, worker)
        except CheckError as error:
            if error.status == "阻断":
                raise
            diagnostic = error
        if worker.fits(300000):
            demo.reset("A")
            long_prefix_control(ask, examples, worker)
        if diagnostic:
            raise diagnostic
