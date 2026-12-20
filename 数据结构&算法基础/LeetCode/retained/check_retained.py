"""Replay the existing 51 local candidates against their original problem oracles."""

import sys, json, runpy, hashlib, unittest, importlib
from copy import deepcopy
from pathlib import Path

HOME = Path(__file__).resolve().parent
BASE = HOME.parent / "first600"
sys.path.insert(0, str(BASE / "checks"))
cases = json.loads((BASE / "python_cases.json").read_text())
test = unittest.TestCase()
count = total = 0
for v in json.loads((HOME / "index.json").read_text())["questions"]:
    n = v["number"]
    path = HOME / str(n) / "variant.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == v["source_sha256"]
    info = cases[str(n)]
    module = importlib.import_module("test_" + info["scope"])
    cls = runpy.run_path(str(path), init_globals=module.BATCH.env)[info["class"]]
    fn = getattr(cls(), info["method"]) if info["method"] else cls

    def check(args, want, public):
        if n == 384:
            obj = fn(list(args[1][0][0]))
            for name in args[0][1:]:
                got = getattr(obj, name)()
                test.assertCountEqual(got, args[1][0][0])
                got.append(None)
                test.assertEqual(obj.reset(), args[1][0][0])
        else:
            module.check(test, n, fn, deepcopy(args), want, public)

    inputs, expected = info["examples"]
    assert len(inputs) == v["public"]
    for a, b in zip(inputs, expected, strict=True):
        check(a, b, True)
    extra = 0
    for a in module.generate(n):
        check(a, None, False)
        extra += 1
    assert extra == v["extra"]
    count += 1
    total += extra + len(inputs)
assert count == 51
print("Retained", count, "local candidates passed", total, "tests")
