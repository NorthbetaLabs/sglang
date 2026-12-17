"""Run the loopback-only Kimi explicit-cache demo."""

import argparse
import functools
import json
import select
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError

from demo_cache import CacheDemo, Worker
from protocol import CheckError
from synthetic import FILL, build, documents

PAGE = Path(__file__).with_name("index.html")
TENANT = "demo"
SEED = 20261215


class Examples:
    def __init__(self, worker):
        self.tokenize = functools.lru_cache(maxsize=128)(worker.tokenize)
        self.markers = documents(SEED)
        self.page_size = worker.page_size

    def fixture(self, size, doc="A1", chunk=None):
        return build(doc, self.markers[doc], size, self.tokenize, chunk)

    def extend(self, fixture):
        # One complete page gives the extended fixture its own native checkpoint.
        filler = self.tokenize(FILL)
        tail = (filler * ((self.page_size + len(filler) - 1) // len(filler)))[
            : self.page_size
        ]
        return {**fixture, "prefix": fixture["prefix"] + tail}


def serve(worker, port, prefix_tokens, *, enable_1h=True):
    demo = CacheDemo(worker, (TENANT,), enable_1h=enable_1h)
    examples = Examples(worker)
    original = examples.fixture(prefix_tokens, "A2")
    presets = {"original": original, "edited": examples.extend(original)}
    markers = {marker for group in examples.markers.values() for marker in group}

    def document_status():
        return {
            key: demo.status(TENANT, item["prefix"]) for key, item in presets.items()
        }

    class DemoHandler(BaseHTTPRequestHandler):
        def send_body(self, status, content, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, value):
            self.send_body(
                status,
                json.dumps(value, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def do_GET(self):
            if self.path == "/cache-status":
                self.send_json(200, {"documents": document_status()})
                return
            if self.path != "/":
                self.send_json(404, {"error": "路径不存在"})
                return
            data = {
                "lengths": {key: len(item["prefix"]) for key, item in presets.items()},
                "excerpt": [
                    f"第{i}项的校验答案是「{answer}」。"
                    for i, answer in enumerate(original["answers"], 1)
                ],
                "documents": document_status(),
            }
            bootstrap = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
            body = PAGE.read_text(encoding="utf-8").replace(
                "__DEMO_PRESETS__", bootstrap, 1
            )
            self.send_body(200, body.encode("utf-8"), "text/html; charset=utf-8")

        def client_disconnected(self):
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            try:
                return not self.connection.recv(
                    1, socket.MSG_PEEK | socket.MSG_DONTWAIT
                )
            except BlockingIOError:
                return False
            except ConnectionResetError:
                return True

        def do_POST(self):
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError
                if self.path == "/reset" and not payload:
                    demo.reset(TENANT)
                    self.send_json(200, {"documents": document_status()})
                    return
                if self.path != "/ask":
                    self.send_json(404, {"error": "路径不存在"})
                    return
                doc, question, ttl = (
                    payload["document"],
                    payload["question"],
                    payload.get("ttl", "5m"),
                )
                if (
                    set(payload) - {"document", "question", "ttl"}
                    or doc not in presets
                    or type(question) is not int
                    or not 0 <= question < 10
                    or ttl not in demo.slots[TENANT]
                ):
                    raise ValueError
            except (KeyError, ValueError, TypeError):
                self.send_json(400, {"error": "请使用页面中的文档、问题和有效期选项"})
                return
            fixture = presets[doc]
            expected = fixture["answers"][question]
            try:
                result = demo.ask(
                    TENANT,
                    fixture["prefix"],
                    fixture["questions"][question],
                    ttl,
                    expected=expected,
                    other_markers=markers - {expected},
                    cancelled=self.client_disconnected,
                )
            except ConnectionAbortedError:
                return
            except (
                URLError,
                TimeoutError,
                CheckError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                print(f"Worker response rejected: {exc}", file=sys.stderr)
                self.send_json(
                    502,
                    {
                        "error": "推理请求未通过校验，请重试",
                        "documents": document_status(),
                    },
                )
                return
            self.send_json(200, {**result, "documents": document_status()})

    with ThreadingHTTPServer(("127.0.0.1", port), DemoHandler) as server:
        print(
            f"Kimi explicit-cache Demo at http://127.0.0.1:{server.server_port}",
            flush=True,
        )
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:38121")
    parser.add_argument("--model", default="kimi-cache-lab")
    modes = parser.add_subparsers(dest="mode", required=True)
    web = modes.add_parser("serve")
    web.add_argument("--port", type=int, default=38122)
    web.add_argument("--prefix-tokens", type=int, default=15872)
    web.add_argument("--disable-1h", action="store_true")
    smoke = modes.add_parser("smoke")
    smoke.add_argument(
        "--suite",
        choices=("short", "ttl", "hour", "cpu", "long", "restart"),
        default="short",
    )
    args = parser.parse_args()
    worker = Worker(args.url, args.model)
    if args.mode == "serve":
        serve(worker, args.port, args.prefix_tokens, enable_1h=not args.disable_1h)
    else:
        from live_test import run

        run(worker, Examples(worker), args.suite)


if __name__ == "__main__":
    main()
