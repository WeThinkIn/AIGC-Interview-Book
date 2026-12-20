"""Local standard-library test harness for frozen examples and independently generated cases."""

import hashlib
import json
import runpy
from pathlib import Path
from copy import deepcopy

BASE = Path(__file__).resolve().parents[1]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Batch:
    def __init__(self, scope, env=None):
        self.scope = scope
        self.official = {}
        self.sources = {}
        self.inputs = {}
        self.info = {}
        self.stats = {}
        path = BASE / "tests" / "examples" / (scope + ".json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        for number, item in saved.items():
            n = int(number) if number.isdigit() else number
            folder = BASE / "problems" / item["directory"]
            source = folder / (
                "alternative.py" if scope == "variants" else "solution.py"
            )
            proof = json.loads(
                (folder / "verification.json").read_text(encoding="utf-8")
            )
            if scope == "variants":
                proof = proof["alternative"]
            assert (
                source.is_file()
                and not source.is_symlink()
                and source.resolve().is_relative_to((BASE / "problems").resolve())
            )
            assert (
                item["sha256"] == sha256(source.read_bytes()) == proof["source_sha256"]
            )
            assert (
                item["snapshot_sha256"] == proof["snapshot_sha256"]
                and proof["question_id"] == number
            )
            assert (
                sha256(json.dumps(item["examples"], sort_keys=True).encode())
                == proof["local_tests"]["examples_sha256"]
            )
            namespace = runpy.run_path(str(source), init_globals=env or {})
            cls = namespace[item["class"]]
            self.sources[n] = getattr(cls(), item["method"]) if item["method"] else cls
            self.inputs[n], self.official[n] = item["examples"]
            self.info[n] = item.get("info", {})
            self.stats[n] = proof["local_tests"]

    def run(self, t, n, check, generate):
        done = 0
        for args, want in zip(self.inputs[n], self.official[n], strict=True):
            with t.subTest(number=n, sample=done):
                check(t, n, self.sources[n], deepcopy(args), want, True)
                done += 1
        t.assertEqual(done, self.stats[n]["public_inputs"])
        extra = 0
        for args in generate(n):
            with t.subTest(number=n, extra=extra):
                check(t, n, self.sources[n], args, None, False)
                extra += 1
        t.assertEqual(extra, self.stats[n]["generated"])

    def finish(self, result, required):
        if (
            not result.wasSuccessful()
            or result.skipped
            or set(required) != set(self.sources)
        ):
            raise SystemExit(1)
