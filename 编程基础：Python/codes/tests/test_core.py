import json
import math
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from interview_python.algorithms import stable_topk
from interview_python.files import atomic_json
from interview_python.records import batched, iter_jsonl, strict_loads, text_chunks


class TopKTests(unittest.TestCase):
    def test_ties_unorderable_records(self):
        values = [
            {"name": name, "score": score} for name, score in [("a", 2), ("b", 3), ("c", 3)]
        ]
        self.assertEqual(stable_topk(values, 2, score=lambda x: x["score"]), values[1:])

    def test_all_k_against_sort(self):
        values = [2.0, -1.0, 2.0, 7.0, 3.0, -5.0]
        for k in range(9):
            for strategy in ("auto", "heap", "sort"):
                for source in (values, iter(values)):
                    with self.subTest(k=k, strategy=strategy, source=type(source)):
                        self.assertEqual(
                            stable_topk(source, k, score=float, strategy=strategy),
                            sorted(values, reverse=True)[:k],
                        )

    def test_zero_does_not_consume(self):
        def bad():
            raise AssertionError("consumed")
            yield

        self.assertEqual(stable_topk(bad(), 0, score=float), [])

    def test_reject_invalid(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                stable_topk([value], 1, score=float)
        with self.assertRaises(ValueError):
            stable_topk([], -1, score=float)

    def test_one_score_per_item(self):
        calls = []

        def score(value):
            calls.append(value)
            return value

        self.assertEqual(stable_topk(range(20), 3, score=score), [19, 18, 17])
        self.assertEqual(calls, list(range(20)))


class RecordTests(unittest.TestCase):
    def test_json_rejections(self):
        for text in (
            '{"a":1,"a":2}',
            '{"v":NaN}',
            "[]",
            "null",
            '{"x":Infinity}',
            '{"x":1e400}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                strict_loads(text)

    def test_jsonl_unicode_blank_and_final_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text('{"文本":"中文"}\n\n{"n":2}', encoding="utf-8")
            self.assertEqual(list(iter_jsonl(path)), [{"文本": "中文"}, {"n": 2}])

    def test_jsonl_byte_limit_and_line_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_bytes(b"{}\n" + b"x" * 100_000)
            with closing(iter_jsonl(path, max_line_bytes=16)) as values:
                self.assertEqual(next(values), {})
                with self.assertRaisesRegex(ValueError, "data.jsonl:2"):
                    next(values)

    def test_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                list(iter_jsonl(path))

    def test_batches_and_chunks(self):
        self.assertEqual(list(batched(range(5), 2)), [(0, 1), (2, 3), (4,)])
        self.assertEqual(
            list(text_chunks("abcdef", size=4, overlap=2)), [(0, 4, "abcd"), (2, 6, "cdef")]
        )
        self.assertEqual(list(text_chunks("", size=4)), [])
        for size, overlap in [(0, 0), (2, 2), (2, -1)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                list(text_chunks("abc", size=size, overlap=overlap))
        with self.assertRaises(ValueError):
            list(batched([], 0))


class AtomicFileTests(unittest.TestCase):
    def test_success_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_json(path, {"step": 1, "文本": "中文"})
            self.assertEqual(json.loads(path.read_text()), {"step": 1, "文本": "中文"})
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_serialization_failure_preserves_old(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text("old")
            with self.assertRaises(ValueError):
                atomic_json(path, {"value": math.nan})
            self.assertEqual(path.read_text(), "old")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_replace_failure_removes_temporary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text("old")
            with patch("interview_python.files.os.replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    atomic_json(path, {"x": 1})
            self.assertEqual(path.read_text(), "old")
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
