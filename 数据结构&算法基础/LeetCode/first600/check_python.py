"""Replay CN examples and local independent test generators for Python 3."""

from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import argparse, collections, importlib, json, runpy, sys, unittest

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "checks"))
import test_hot100 as hot


def verify(ids=(), candidate=None):
    if candidate is not None:
        assert len(ids) == 1
    index = json.loads((BASE / "python_cases.json").read_text(encoding="utf-8"))
    assert len(index) == 461
    if ids and not set(map(str, ids)) <= index.keys():
        raise ValueError("Only free algorithm IDs")
    stats = collections.Counter()
    test = unittest.TestCase()
    for key, info in index.items():
        n = int(key)
        if ids and n not in ids:
            continue
        module = importlib.import_module("test_" + info["scope"])
        env = (
            module.BATCH.env
            if module != hot
            else dict(ListNode=hot.ListNode, TreeNode=hot.TreeNode, Node=hot.ListNode)
        )
        results = json.loads((BASE / key / "verification.json").read_text())
        checks = [row for row in results["entries"] if row["language"] == "python3"]
        assert checks and not results["paid"] and results["number"] == n
        if candidate is not None:
            checks = [
                dict(
                    file=candidate.name,
                    source_sha256=sha256(candidate.read_bytes()).hexdigest(),
                )
            ]
        for row in checks:
            path = candidate if candidate is not None else BASE / key / row["file"]
            assert (
                not path.is_symlink()
                and sha256(path.read_bytes()).hexdigest() == row["source_sha256"]
                and (candidate is not None or row["source_verified"])
            )
            cls = runpy.run_path(str(path), init_globals=env)[info["class"]]
            fn = getattr(cls(), info["method"]) if info["method"] else cls
            inputs, expected = info["examples"]
            assert inputs

            def check(args, want, public):
                if n == 384 and row["file"] == "alternative.py":
                    import shuffle_check

                    shuffle_check.check(test, n, fn, deepcopy(args))
                elif module != hot:
                    module.check(test, n, fn, deepcopy(args), want, public)
                elif n in hot.SPECIAL:
                    hot.check_design(test, n, cls, deepcopy(args))
                elif n in hot.LINKED:
                    hot.check_list(test, n, fn, deepcopy(args))
                elif n in hot.TREES:
                    hot.check_tree(test, n, fn, deepcopy(args))
                else:
                    hot.check_values(test, n, fn, deepcopy(args))

            try:
                for args, want in zip(inputs, expected, strict=True):
                    check(args, want, True)
                    stats["public"] += 1
                extra = 0
                create = hot.generated if module == hot else module.generate
                for args in create(n):
                    check(args, None, False)
                    extra += 1
                assert extra > 0
                if candidate is None and row.get("file") == "variant.py":
                    assert (row["public"], row["extra"]) == (len(inputs), extra)
                stats["extra"] += extra
            except Exception as exc:
                raise RuntimeError(f"{n} {path.name}") from exc
            stats["implementations"] += 1
        stats["questions"] += 1
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="+")
    args = parser.parse_args()
    print(json.dumps(verify(args.only)))
