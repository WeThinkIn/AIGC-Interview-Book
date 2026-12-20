"""Local timing diagnostics for comparing Python approaches, never used as judge scores.

Timing excludes input reconstruction and output validation, but includes construction
of output objects. Traced allocations are measured in another run. The measured
function order rotates between repetitions. No external calls are made.
"""

import gc
import json
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from collections import defaultdict
from pathlib import Path
from random import Random
import runpy
import statistics
import time
import tracemalloc
import platform

BASE = Path(__file__).resolve().parent


class Node:
    def __init__(self, val=0, next=None, random=None):
        self.val, self.next, self.random = val, next, random


def chain(values, tail=None):
    next_node = tail
    for x in reversed(values):
        next_node = Node(x, next_node)
    return next_node


def cases():
    rng = Random(90127)

    def seq(nums, want):
        def factory():
            return (nums.copy(),), lambda v: v == want

        return factory

    a = list(range(10000))
    rng.shuffle(a)
    for k in (20, 5000):
        parts = [sorted(a[i::k]) for i in range(k)]

        def merge(parts=parts):
            heads = [chain(arr) for arr in parts]

            def valid(h):
                for i in range(10000):
                    if h is None or h.val != i:
                        return False
                    h = h.next
                return h is None

            return (heads,), valid

        yield 23, f"{k} 条升序链，共 10000 个节点", merge
    values = list(range(1, 100001))
    rng.shuffle(values)
    yield 41, "连续正数随机打乱", seq(values, 100001)
    yield 41, "零、负数与正数各占一部分", seq([1, 0, -5, 3, 5] * 20000, 2)
    yield 128, "值域密集且乱序", seq(values, 100000)
    sparse = [8 * i - 92000 for i in range(100000)]
    rng.shuffle(sparse)
    yield 128, "间隔为八的离散值", seq(sparse, 1)
    distant = [127 * i - 6_000_000 for i in range(100000)]
    Random(80123).shuffle(distant)
    yield 128, "间隔为 127 的离散值", seq(distant, 1)
    for pos in (-1, 0, 8888):

        def cycle(pos=pos):
            nodes = [Node(i % 5) for i in range(10000)]
            for p, q in zip(nodes, nodes[1:]):
                p.next = q
            target = nodes[pos] if pos >= 0 else None
            nodes[-1].next = target
            return (nodes[0],), lambda h: h is target

        yield 142, "长度 10000，入口下标 " + str(pos), cycle
    yield 169, "首项恰好是多数", seq([8] * 25001 + [9] * 24999, 8)
    yield 169, "第一项是少数，交错排列", seq([6, 8] * 24999 + [8, 8], 8)
    for rows, cols in ((300, 300), (10, 300), (300, 10)):
        matrix = [[2 * (i + j) for j in range(cols)] for i in range(rows)]
        for value in (2 * (rows + cols - 2), 2 * ((rows + cols) // 2) - 1):

            def search(matrix=matrix, value=value):
                return (matrix, value), lambda got: got is (value % 2 == 0)

            yield 240, f"{rows}×{cols} 矩阵，" + (
                "末项命中" if value % 2 == 0 else "不存在"
            ), search
    for n in (1, 17, 500):
        nums = [rng.randrange(-10000, 10001) for _ in range(50000)]
        from collections import deque

        result = []
        pending = deque()
        for i, x in enumerate(nums):
            if pending and pending[0] <= i - n:
                pending.popleft()
            while pending and nums[pending[-1]] <= x:
                pending.pop()
            pending.append(i)
            if i >= n - 1:
                result.append(nums[pending[0]])

        def window(nums=nums, n=n, result=result):
            return (nums, n), lambda y: y == result

        yield 239, "随机数组，窗口宽 " + str(n), window
    for low in (0, 1):
        values = (
            [rng.randint(-(10**5), 10**5) for _ in range(10000)]
            if low == 0
            else list(range(10000, 0, -1))
        )

        def stack_case(values=values):
            return (values,), lambda x: x == (min(values), values[-1])

        yield 155, "最小栈，" + (
            "随机入栈再全部弹出" if low == 0 else "递减入栈再全部弹出"
        ), stack_case
    for length in (4, 75):
        strings = ["".join(rng.choices("abctxyz", k=length)) for _ in range(6000)]
        group = defaultdict(list)
        for x in strings:
            group["".join(sorted(x))].append(x)
        expected = sorted(sorted(row) for row in group.values())

        def anagrams(s=strings, g=expected):
            return (s,), lambda output: sorted(sorted(row) for row in output) == g

        yield 49, "6000 个长度为 " + str(length) + " 的单词", anagrams
    for step in (3, 1000):
        values = [rng.randrange(1, 101) if i % step == 0 else 0 for i in range(10000)]

        def move(arr=values):
            a = arr.copy()
            res = [x for x in arr if x] + [0] * arr.count(0)
            return (a,), lambda output: output is None and a == res

        yield 283, "非零项间隔 " + str(step), move

    for x, y, title in (
        (int("34" * 50), int("22" * 50), "等长的 100 位数，各位都不进位"),
        (10**100 - 1, 1, "100 位全 9，加 1 连续进位"),
        (int("31" * 50), 5, "100 位加 1 位，无进位"),
    ):

        def addition(x=x, y=y):
            def digits(k):
                return [int(c) for c in reversed(str(k))]

            a, b = chain(digits(x)), chain(digits(y))
            want = digits(x + y)

            def correct(node):
                for digit in want:
                    if node is None or node.val != digit:
                        return False
                    node = node.next
                return node is None

            return (a, b), correct

        yield 2, title, addition

    for m, n, k in ((20000, 20000, 0), (1, 1, 19999), (18000, 5000, 2000)):

        def intersect(m=m, n=n, k=k):
            shared = chain([6] * k)
            a, b = chain([6] * m, shared), chain([6] * n, shared)
            return (a, b), lambda res: res is shared

        yield 160, f"独有前缀 {m} 与 {n}，共用尾部 {k}", intersect

    for step in (1, 50000, 99999):

        def rotate(step=step):
            arr = list(range(100000))
            want = [(i - step) % len(arr) for i in range(len(arr))]
            return (arr, step), lambda _: arr == want

        yield 189, f"长度 100000，右移 {step} 位", rotate

    for positions in ((), (50000,), (1, 99998)):
        items = [1, -1] * 50000
        result = items.copy() if not positions else [0] * len(items)
        for pos in positions:
            items[pos] = 0
        if len(positions) == 1:
            result[positions[0]] = 1
        yield 238, f"长度 100000，含 {len(positions)} 个零", seq(items, result)

    for values, answer, title in (
        ([55] * 100000, [0] * 100000, "气温持平"),
        ([30] * 99999 + [80], list(range(99999, -1, -1)), "最后一天才升温"),
        ([30, 40, 50, 60] * 25000, [1, 1, 1, 0] * 25000, "四天一轮的升温周期"),
    ):
        yield 739, title, seq(values, answer)

    # These triples have known results without using either solution.
    for title, values, expected in (
        ("只有 −1、0 和 1", [-1, 0, 1] * 1000, [(-1, 0, 1), (0, 0, 0)]),
        ("互异奇数，正负各半", list(range(-2999, 3000, 2)), []),
        ("互异正数，逆序", list(range(3000, 0, -1)), []),
    ):

        def triples(a=values, want=expected):
            return (a.copy(),), lambda out: sorted(
                tuple(sorted(t)) for t in out
            ) == want

        yield 15, title, triples
    shuffled = list(range(20000))
    Random(148).shuffle(shuffled)
    for title, values in (
        ("节点已按值升序", list(range(20000))),
        ("节点随机打乱", shuffled),
    ):

        def links(a=values):
            nodes = [Node(i) for i in range(len(a))]
            for i, j in zip(a, a[1:]):
                nodes[i].next = nodes[j]

            def validate(head):
                for i, original in enumerate(nodes):
                    if head is not original or head.val != i:
                        return False
                    head = head.next
                return head is None

            return (nodes[a[0]],), validate

        yield 148, title, links
    yield 42, "等高平台", seq([777] * 20000, 0)
    yield 42, "两边高，中间全为零", seq([100000] + [0] * 19998 + [100000], 1999800000)
    yield 42, "高低柱交错", seq([100000, 0] * 10000, 999900000)
    yield 84, "全部等高", seq([10000] * 100000, 1000000000)
    yield 84, "十段阶梯，每段升到 9999", seq(list(range(10000)) * 10, 25000000)
    yield 84, "交错的 1 和 10000", seq([1, 10000] * 50000, 100000)
    for title, values, expected in (
        ("长链，末端重复", list(range(1, 100001)) + [99999], 99999),
        ("重复三次，少了 1", [99999] + list(range(2, 100001)) + [99999], 99999),
        ("全部是同一个数", [100000] * 100001, 100000),
    ):

        def unchanged(a=values, want=expected):
            work = a.copy()
            return (work,), lambda out: out == want and a == work

        yield 287, title, unchanged


def bind(n, path, api):
    env = runpy.run_path(str(path), init_globals=dict(Node=Node, ListNode=Node))
    cls = env[api["class"]]
    if n == 155:

        def run(a):
            obj = cls()
            for x in a:
                obj.push(x)
            result = (obj.getMin(), obj.top())
            for _ in a:
                obj.pop()
            return result

        return run
    return getattr(cls(), api["method"])


def measure(n, title, factory, paths, api):
    funcs = [(path, bind(n, path, api)) for path in paths]

    def once(fn, mem=False):
        args, valid = factory()
        if mem:
            tracemalloc.start()
            try:
                result = fn(*args)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        else:
            start = time.perf_counter_ns()
            result = fn(*args)
            ns = time.perf_counter_ns() - start
        assert valid(result), (n, title)
        return ns if not mem else peak

    samples = defaultdict(list)
    gc.collect()
    gc.disable()
    try:
        for path, fn in funcs:
            once(fn)
        for index in range(9):
            cut = index % len(funcs)
            for path, fn in funcs[cut:] + funcs[:cut]:
                samples[path].append(once(fn))
            gc.collect()
    finally:
        gc.enable()
    rows = []
    for path, fn in funcs:
        peak = once(fn, True)
        times = samples[path]
        rows.append(
            dict(
                source=path.name,
                sha256=sha256(path.read_bytes()).hexdigest(),
                median_us=round(statistics.median(times) / 1000, 3),
                times_ns=times,
                peak_bytes=peak,
            )
        )
        gc.collect()
    return dict(number=n, case=title, candidates=rows)


def run(top, only=None):
    manifest = json.loads((top / "index.json").read_text())
    methods = json.loads((top / "python_cases.json").read_text())
    sources = {}
    inputs = list(cases())
    available = {n for n, _, _ in inputs}
    if only and not set(only) <= available:
        raise ValueError("Available problems: " + str(sorted(available)))
    for q in manifest["questions"]:
        n = q["number"]
        if n not in available:
            continue
        sources[n] = []
        for entry in q["entries"]:
            if entry["language"] != "python3":
                continue
            path = top / str(n) / entry["file"]
            assert path.parent == top / str(n) and not path.is_symlink()
            assert sha256(path.read_bytes()).hexdigest() == entry["source_sha256"]
            sources[n].append(path)
    results = []
    for n, description, factory in inputs:
        if only and n not in only:
            continue
        result = measure(n, description, factory, sources[n], methods[str(n)])
        results.append(result)
    return dict(
        when=datetime.now(timezone.utc).isoformat(),
        mode="local_only",
        environment=platform.python_version(),
        system=platform.system(),
        arch=platform.machine(),
        method="One warmup, nine rotated single-call timings, median in microseconds. Input setup and validation outside timing. Separate tracemalloc run for peak bytes.",
        cases=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="+")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    print(json.dumps(run(BASE, args.only), ensure_ascii=False, indent=2))
