import concurrent.futures
import threading
import unittest
from itertools import takewhile
from unittest.mock import patch

from demo import Examples
from demo_cache import CacheDemo, Worker
from protocol import CheckError


class FakeWorker:
    fits = Worker.fits
    page_size = 1
    input_limit = 16378
    context = 16384

    def __init__(self):
        self.calls = []
        self.prefixes = {}
        self.failure = None
        self.before_generate = None

    def generate(self, ids, salt, *, prewarm=False, read_limit=None):
        self.calls.append((ids, salt, prewarm))
        if self.failure == ("prewarm" if prewarm else "answer"):
            raise TimeoutError
        if self.before_generate and not prewarm:
            self.before_generate()
        hit = max(
            (
                sum(
                    1
                    for _ in takewhile(lambda pair: pair[0] == pair[1], zip(ids, past))
                )
                for past in self.prefixes.get(salt, [])
            ),
            default=0,
        )
        self.prefixes.setdefault(salt, []).append(ids)
        return {
            "cached_tokens": min(hit, read_limit),
            "answer": "" if prewarm else "正确答案",
        }


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.worker = FakeWorker()
        self.demo = CacheDemo(self.worker, ("A", "B"), clock=lambda: self.now)

    def ask(self, ttl="5m", tenant="A", prefix=None, **kwargs):
        return self.demo.ask(tenant, prefix or [1, 2, 3], [10], ttl, **kwargs)

    def remaining(self, tenant="A", ttl="5m", prefix=None):
        return self.demo.status(tenant, prefix or [1, 2, 3])[ttl]["remaining"]

    def test_dcp_uses_logical_radix_pages(self):
        info = {
            "page_size": 64,
            "dcp_size": 8,
            "enable_hierarchical_cache": True,
            "hicache_storage_backend": None,
            "allow_auto_truncate": False,
            "explicit_cache_read_limit": True,
            "context_length": 16384,
            "max_req_input_len": 16380,
        }
        with patch.object(
            Worker, "request", side_effect=[info, {"data": [{"id": "lab"}]}]
        ):
            worker = Worker("http://localhost", "lab")
        self.assertEqual(worker.page_size, 512)
        with patch.object(worker, "tokenize", return_value=[1]):
            extended = Examples(worker).extend({"prefix": [1] * 8192})
        self.assertEqual(len(extended["prefix"]), 8704)
        demo = CacheDemo(worker, ("A",))
        self.assertEqual(len(demo.prefix_pages(extended["prefix"])), 17)

    def test_lcp_isolation_and_individual_renewal(self):
        first = self.ask()
        self.assertEqual(first["reused_tokens"], 0)
        self.assertEqual(first["generation"]["cached_tokens"], 3)
        self.ask("1h")
        self.ask(tenant="B")
        self.now = 240
        edited = self.ask(prefix=[1, 2, 4])
        self.assertEqual(edited["reused_tokens"], 2)
        self.assertEqual(edited["prewarm"]["cached_tokens"], 2)
        self.assertEqual(self.remaining(ttl="1h"), 3360)
        self.assertEqual(self.remaining(tenant="B"), 60)
        self.now = 300
        previous = self.ask()
        self.assertEqual(previous["reused_tokens"], 2)
        self.assertEqual(previous["prewarm"]["cached_tokens"], 2)

    def test_ttl_boundaries_keep_stable_salt_and_make_old_pages_unreadable(self):
        for ttl, duration in (("5m", 300), ("1h", 3600)):
            with self.subTest(ttl=ttl):
                self.demo.reset("A")
                self.ask(ttl)
                initial_salt = self.worker.calls[-1][1]
                self.now += duration - 1
                self.assertEqual(self.remaining(ttl=ttl), 1)
                self.now += 1
                self.assertEqual(self.ask(ttl)["reused_tokens"], 0)
                self.assertEqual(initial_salt, self.worker.calls[-1][1])
                self.assertGreater(self.ask(ttl)["reused_tokens"], 0)

    def test_omitted_ttl_shares_5m_both_directions(self):
        prefix = [1, 2, 3]
        self.demo.ask("A", prefix, [10])
        self.assertEqual(self.ask("5m")["reused_tokens"], 3)
        self.demo.reset("A")
        self.ask("5m")
        self.assertEqual(self.demo.ask("A", prefix, [11])["reused_tokens"], 3)
        self.assertEqual(self.ask("1h")["reused_tokens"], 0)

    def test_unrelated_document_does_not_renew(self):
        self.ask()
        self.ask(prefix=[4, 5, 6])
        self.now = 180
        self.assertEqual(self.ask()["reused_tokens"], 3)
        self.now = 300
        self.assertEqual(self.ask(prefix=[4, 5, 6])["reused_tokens"], 0)
        self.assertEqual(self.ask()["reused_tokens"], 3)

    def test_disabled_long_pool_rejected_before_worker(self):
        self.demo = CacheDemo(self.worker, ("A",), enable_1h=False)
        with self.assertRaises(KeyError):
            self.ask("1h")
        self.assertEqual(self.worker.calls, [])

    def test_failure_and_wrong_marker_do_not_renew(self):
        self.worker.failure = "prewarm"
        with self.assertRaises(TimeoutError):
            self.ask()
        self.assertEqual(self.remaining(), 0)
        self.worker.failure = None
        self.ask()
        self.now = 100
        self.worker.failure = "answer"
        with self.assertRaises(TimeoutError):
            self.ask()
        self.worker.failure = None
        with self.assertRaises(ValueError):
            self.ask(expected="别人的答案")
        self.assertEqual(self.remaining(), 200)
        self.assertEqual(self.ask()["cache_status"]["5m"]["remaining"], 300)

    def test_worker_rejects_response_exceeding_limit(self):
        worker = Worker.__new__(Worker)
        worker.request = lambda path, payload: {
            "text": "",
            "output_ids": [],
            "meta_info": {
                "id": payload["rid"],
                "prompt_tokens": 3,
                "cached_tokens": 1,
                "completion_tokens": 0,
                "finish_reason": {"type": "stop"},
            },
        }
        with self.assertRaises(CheckError):
            worker.generate([1, 2, 3], "salt", prewarm=True, read_limit=0)

    def test_disconnected_client_does_not_renew(self):
        self.ask()
        self.now = 100
        with self.assertRaises(ConnectionAbortedError):
            self.ask(cancelled=lambda: True)
        self.assertEqual(self.remaining(), 200)

    def test_eviction_or_restart_uses_full_input(self):
        self.ask()
        self.worker.prefixes.clear()
        self.now = 100
        miss = self.ask()
        self.assertIsNone(miss["prewarm"])
        self.assertEqual(miss["reused_tokens"], 0)
        self.assertEqual(miss["cache_status"]["5m"]["remaining"], 300)
        self.assertEqual(self.worker.calls[-1][0], [1, 2, 3, 10])
        self.assertEqual(self.ask()["reused_tokens"], 3)

    def test_concurrent_first_use_prewarms_once(self):
        overlap = threading.Barrier(2)
        self.worker.before_generate = lambda: overlap.wait(timeout=3)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            a, b = executor.submit(self.ask), executor.submit(self.ask)
            self.assertEqual({a.result()["answer"], b.result()["answer"]}, {"正确答案"})
        self.assertEqual(sum(prewarm for _, _, prewarm in self.worker.calls), 1)

    def test_old_request_cannot_renew_expired_or_replaced_partition(self):
        self.ask()
        old_salt = self.worker.calls[-1][1]
        running = threading.Event()
        resume = threading.Event()

        def wait():
            running.set()
            if not resume.wait(timeout=3):
                raise TimeoutError

        self.worker.before_generate = wait
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            old = executor.submit(self.ask)
            self.assertTrue(running.wait(timeout=3))
            self.worker.before_generate = None
            self.now = 300
            self.demo.reset("A")
            fresh = self.ask()
            new_salt = self.worker.calls[-1][1]
            self.assertEqual(fresh["reused_tokens"], 0)
            self.now = 320
            resume.set()
            old.result()
        self.assertEqual(self.remaining(), 280)
        self.assertNotEqual(old_salt, new_salt)

    def test_late_hit_cannot_extend_rewritten_page_with_same_salt(self):
        self.ask()
        running, resume = threading.Event(), threading.Event()

        def wait():
            running.set()
            if not resume.wait(timeout=3):
                raise TimeoutError

        self.worker.before_generate = wait
        self.now = 299
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            old = executor.submit(self.ask)
            self.assertTrue(running.wait(timeout=3))
            self.worker.before_generate = None
            self.now = 301
            self.assertEqual(self.ask()["reused_tokens"], 0)
            self.now = 320
            resume.set()
            old.result()
        self.assertEqual(self.remaining(), 281)

    def test_failed_answer_after_partial_prewarm_does_not_extend_live_pages(self):
        self.ask()
        self.worker.prefixes.clear()
        self.now = 100
        self.worker.failure = "answer"
        with self.assertRaises(TimeoutError):
            self.ask(prefix=[1, 2, 4])
        self.assertEqual(self.remaining(), 200)

    def test_invalid_request_never_contacts_worker(self):
        with self.assertRaises(KeyError):
            self.ask("60m")
        with self.assertRaises(KeyError):
            self.ask(tenant="unknown")
        with self.assertRaises(ValueError):
            self.ask(prefix=[1] * self.worker.input_limit)
        self.assertEqual(self.worker.calls, [])


if __name__ == "__main__":
    unittest.main()
