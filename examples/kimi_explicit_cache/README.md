# Kimi explicit-cache demo

This example demonstrates sliding expiration for text prefixes with SGLang and HiCache. Run it with a dedicated Kimi K3.1 Pro Worker built from this branch. The demo keeps expiration times in one Python process and submits the full document and question to the Worker's native `/generate` endpoint.

## Run the demo

Enable HiCache and cache reporting on the Worker. Disable automatic truncation and leave the external storage backend unset. Keep the model and tokenizer fixed for the lifetime of the demo process. Set `KIMI_CACHE_LAB_TOKEN` in the environment if the Worker requires authentication.

From this directory, run the following commands with Python 3.9 or newer. Adjust the Worker URL and served model name to match your deployment.

```bash
worker=http://127.0.0.1:30000
model=kimi-k3.1-pro
python3 -B -m unittest -v
python3 -B demo.py --url "$worker" --model "$model" smoke --suite short
python3 -B demo.py --url "$worker" --model "$model" serve --port 38122
```

Open `http://127.0.0.1:38122` on the demo host. The page uses a single synthetic tenant. The smoke tests exercise two synthetic tenants.

1. Ask a question about the original document with the default TTL. Switch to explicit `5m` and ask a different question. The second request can reuse the first request's prefix.
2. Select the extended document. Its first prefill can reuse the common prefix. The added tail has its own deadline.
3. Switch to `1h` and repeat the original question. The first read in this namespace starts cold. Switch back to `5m` to inspect the original deadline and eligible prefix. Reset starts a fresh namespace.

## How reuse is measured

Requests with an omitted TTL or `5m` share a per-tenant namespace. The `1h` namespace is separate. Both compete for the same GPU and CPU cache space. Each logical radix page has a sliding idle deadline of 300 or 3,600 seconds. A successful read renews the matched pages, including any shared prefix. Expiration excludes stale pages from new reads. The Worker handles physical eviction and may reclaim pages earlier under pressure.

The demo fingerprints cumulative prefixes at logical page boundaries. With decode context parallelism, a logical page spans `page_size × dcp_size` tokens. The demo sends the eligible length in `sampling_params.custom_params.explicit_cache_read_limit`. The Worker advertises this capability through `/server_info` and caps native longest-prefix matching on GPU and CPU. Chunked prefill can continue from pages computed by the same request.

A zero-output prefill warms missing document pages. The page counts earlier cache reuse from the first Worker operation only, since the following generation can reuse its own prefill. Total request time includes both operations. An eligible prefix can yield a shorter hit if KV or a required model checkpoint has been evicted. Restarting the demo discards its in-memory deadlines and salts.

## Run the live checks

Use the same Worker options as above and change the smoke suite.

| Suite | What it checks |
| --- | --- |
| `short` | Repeated queries, partial prefixes, page boundaries, concurrent requests and isolation |
| `ttl` | Sliding 5m renewal and expiry of unrelated pages and tails over about six minutes |
| `hour` | Real 1h expiration. If the Worker lost the physical copy, the test reseeds it without updating the demo deadline |
| `cpu` | GPU eviction, host reload and H2D counters. Run alone so the counter delta belongs to the test |
| `restart` | Restart the dedicated Worker when the process prints `waiting-for-worker-restart`. Keep the test process running |
| `long` | Larger synthetic inputs up to 300,000 tokens, subject to the Worker's context and output budget |

## Measure capacity

The capacity script **flushes the dedicated Worker before every sample**. Run it without other traffic. Use a document count large enough to observe an incomplete hit while the target is still within its 5m deadline. The example below uses 8,192-token documents. Set `N` to the calibrated document count for your Worker.

```bash
capacity=(python3 -B capacity_test.py --isolated-worker --url "$worker" --model "$model"
          --default-prefix-tokens 8192 --long-prefix-tokens 8192 --documents "${N:?set the document count}")
"${capacity[@]}" --groups A --rounds 1 > baseline.jsonl
"${capacity[@]}" --baseline-file baseline.jsonl --rounds 3 > capacity.jsonl
"${capacity[@]}" --boundary-file capacity.jsonl --groups A E > boundaries.jsonl
```

A disables the 1h namespace. B enables it with zero writes. With the baseline file, C, D and E write approximately 10%, 20% and 40% of A's measured GPU plus CPU capacity into the 1h namespace. Without a baseline file they write one, two and four documents. The optional R group ages the 1h entries before filling the default namespace.

The script probes from newest to oldest until the first incomplete read. It reports complete GPU KV hits and complete hits across GPU and CPU, counting each document once. Boundary replay independently refills the Worker before each first read to check whether earlier probes changed residency. Use `--first-read ORDINAL` with one group to inspect a single zero-based document after a fresh fill.
