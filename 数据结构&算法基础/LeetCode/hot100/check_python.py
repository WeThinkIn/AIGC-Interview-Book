"""Run deterministic oracle tests for all Python versions in the CN Hot 100."""

from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import argparse, collections, json, runpy, sys, unittest

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "checks"))
import test_hot100 as hot


def pressure(n, method, t):
    from itertools import combinations_with_replacement

    def skew(size, value=lambda i: i):
        root = None
        for i in range(size - 1, -1, -1):
            p = hot.TreeNode(value(i))
            p.right = root
            root = p
        return root

    if n == 15:
        cnt = 0
        for size in range(3, 9):
            for a in combinations_with_replacement(range(-3, 4), size):
                hot.check_values(t, 15, method, [list(a)])
                cnt += 1
        t.assertEqual(method([0] * 3000), [[0, 0, 0]])
        t.assertEqual(method(list(range(1, 3001))), [])
        return cnt + 2
    if n == 240:
        cnt = 0
        for h in (1, 2, 3, 10):
            for w in (1, 2, 3, 12):
                for target in range(-1, h + w + 1):
                    hot.check_values(
                        t,
                        240,
                        method,
                        [
                            [[i // 2 + j // 2 for j in range(w)] for i in range(h)],
                            target,
                        ],
                    )
                    cnt += 1
        return cnt
    if n == 41:
        t.assertEqual(method(list(range(100000, 0, -1))), 100001)
    elif n == 84:
        t.assertEqual(method([9] * 100000), 900000)
        t.assertEqual(method(list(range(1, 10001))), 5000 * 5001)
        return 2
    elif n == 98:
        t.assertTrue(method(skew(10000)))
    elif n == 543:
        t.assertEqual(method(skew(10000)), 9999)
    elif n == 124:
        t.assertEqual(method(skew(30000, lambda _: 1)), 30000)
    elif n == 236:
        root = skew(100000)
        x = root.right
        y = x
        while y.right:
            y = y.right
        t.assertIs(method(root, x, y), x)
    elif n == 148:
        p, nodes = hot.linked([i % 127 for i in range(50000)])
        t.assertEqual(hot.collect(method(p)), sorted(nodes, key=lambda x: x.val))
    elif n == 76:
        t.assertEqual(method("Z" * 99996 + "ABCX", "CAB"), "ABC")
    elif n == 239:
        t.assertEqual(method(list(range(100000)), 2500), list(range(2499, 100000)))
    else:
        return 0
    return 1


def exercise(n, info, path):
    env = dict(TreeNode=hot.TreeNode, ListNode=hot.ListNode, Node=hot.ListNode)
    cls = runpy.run_path(str(path), init_globals=env)[info["class"]]
    method = cls if n in hot.SPECIAL else getattr(cls(), info["method"])
    t = unittest.TestCase()

    def check(raw):
        args = deepcopy(raw)
        if n in hot.SPECIAL:
            hot.check_design(t, n, cls, args)
        elif n in hot.LINKED:
            hot.check_list(t, n, method, args)
        elif n in hot.TREES:
            hot.check_tree(t, n, method, args)
        else:
            hot.check_values(t, n, method, args)

    for args in info["examples"]:
        check(args)
    extra = 0
    for args in hot.generated(n):
        check(args)
        extra += 1
    if path.name == "alternative.py":
        extra += pressure(n, method, t)
    assert extra > 0 and info["examples"]
    return len(info["examples"]), extra


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", type=int)
    args = parser.parse_args()
    index = read(BASE / "python_cases.json")
    assert len(index) == 100
    assert not args.only or set(map(str, args.only)) <= index.keys()
    counts = collections.Counter()
    for key, info in index.items():
        n = int(key)
        if args.only and n not in args.only:
            continue
        q = read(BASE / key / "verification.json")
        assert q["number"] == n and q["hot100"] and not q["paid"]
        entries = [v for v in q["entries"] if v["language"] == "python3"]
        assert entries
        for v in entries:
            p = BASE / key / v["file"]
            assert (
                not p.is_symlink()
                and p.parent == BASE / key
                and sha256(p.read_bytes()).hexdigest() == v["source_sha256"]
            )
            try:
                public, extra = exercise(n, info, p)
                assert (public, extra) == (v["public"], v["extra"]), (
                    public,
                    extra,
                    v["public"],
                    v["extra"],
                )
            except Exception as e:
                raise RuntimeError(f"{n} {p.name}") from e
            counts.update(dict(public=public, extra=extra, implementations=1))
        counts["questions"] += 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
