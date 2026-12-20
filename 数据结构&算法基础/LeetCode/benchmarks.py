"""对首批十题交替计时，仅测本地 Python 开销。输入和随机种子固定。"""

import gc
import platform
import random
import runpy
from statistics import median
from time import perf_counter_ns
from tracemalloc import get_traced_memory, start, stop

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN_BOOK = (HERE / "problems").is_dir()
ROOT = HERE if IN_BOOK else HERE.parent
STAGE = ROOT / "staged"
EXTRA = {
    1: ("001-lookup.py", "twoSum"),
    3: ("003-dict.py", "lengthOfLongestSubstring"),
    20: ("020-openings.py", "isValid"),
    70: ("070-fast-doubling.py", "climbStairs"),
    102: ("102-levels.py", "levelOrder"),
    146: ("146-sentinel.py", "LRUCache"),
    200: ("200-visited.py", "numIslands"),
    206: ("206-tuple.py", "reverseList"),
    207: ("207-colors.py", "canFinish"),
    215: ("215-three-way.py", "findKthLargest"),
}


class Node:
    __slots__ = ("val", "next")

    def __init__(self, val, nxt):
        self.val, self.next = val, nxt


def chain(n):
    head = None
    for i in reversed(range(n)):
        head = Node(i, head)
    return head


def benchmark_function(path, method):
    namespace = runpy.run_path(str(path))
    if method != "LRUCache":
        return getattr(namespace["Solution"](), method)
    cls = namespace["LRUCache"]

    def replay(operations):
        obj = cls(128)
        total = 0
        for k, value in operations:
            if value is None:
                total += obj.get(k)
            else:
                obj.put(k, value)
        return total

    return replay


def values(head):
    ans = []
    while head:
        ans.append(head.val)
        head = head.next
    return ans


def sample(n):
    rng = random.Random(8068)
    if n == 1:
        for size in (16, 10000):
            nums = list(range(size))
            yield (
                f"末尾命中，n={size}",
                lambda a=nums: (a, 2 * len(a) - 3),
                300 if size < 100 else 2,
            )
    if n == 20:
        for label, text in (
            ("嵌套匹配", "(" * 5000 + ")" * 5000),
            ("末尾失配", "()" * 4999 + "(]"),
            ("奇数长度", "(" * 9999),
        ):
            yield label, lambda s=text: (s,), 5
    if n == 146:
        for width in (64, 1024):
            ops = [
                (
                    rng.randrange(width),
                    rng.randrange(1000) if rng.random() < 0.45 else None,
                )
                for _ in range(20000)
            ]
            yield f"键空间 {width}，容量 128", lambda ops=ops: (ops,), 1
    if n == 206:
        for size in (20, 5000):
            yield (
                f"{size} 个节点",
                lambda size=size: (chain(size),),
                300 if size < 100 else 3,
            )
    if n == 207:
        for label, edges in (
            ("无环长链", [[i + 1, i] for i in range(1999)]),
            ("起点有环", [[0, 1], [1, 0]] + [[i + 1, i] for i in range(2, 1999)]),
        ):
            yield label, lambda edges=edges: (2000, edges), 4
    if n == 3:
        for label, s in (
            ("重复字符", "x" * 100000),
            ("混合字符", "".join(rng.choices("abdef1234 !" * 3, k=100000))),
        ):
            yield label, lambda s=s: (s,), 1
    if n == 70:
        for i in (5, 45):
            yield f"n={i}", lambda i=i: (i,), 3000
    if n == 102:

        class TreeNode:
            def __init__(self, val):
                self.val, self.left, self.right = val, None, None

        for width in (False, True):
            nodes = [TreeNode(i % 100) for i in range(2000)]
            for i in range(1, len(nodes)):
                parent = nodes[(i - 1) // 2] if width else nodes[i - 1]
                setattr(parent, "left" if i % 2 else "right", nodes[i])
            yield "完全树" if width else "单链树", lambda nodes=nodes: (nodes[0],), 3
    if n == 200:
        for p in (0.18, 0.9):
            grid = [
                ["1" if rng.random() < p else "0" for _ in range(160)]
                for _ in range(160)
            ]
            yield (
                f"陆地比例约 {p:.0%}",
                lambda grid=grid: ([row[:] for row in grid],),
                1,
            )
    if n == 215:
        for label, nums in [
            ("窄值域", rng.choices(range(-5, 6), k=30000)),
            ("宽值域", rng.choices(range(-10000, 10001), k=30000)),
            ("小数组跨大值域", [-10000, 5, 9980, 10000, 20]),
        ]:
            yield label, lambda nums=nums: (nums[:], len(nums) // 2 + 1), 1


def measure(fn, get_args):
    args = get_args()
    answer = fn(*args)
    args = get_args()
    gc.collect()
    start()
    fn(*args)
    peak = get_traced_memory()[1]
    stop()
    return answer, peak


def main():
    if not IN_BOOK:
        qs = {
            int(q["question_id"]): q
            for q in json.loads((ROOT / "reports/python3_pilot.json").read_text())[
                "questions"
            ]
        }
    report = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        platform=platform.platform(),
        python=platform.python_version(),
        methodology="Local warm median of 9 interleaved batches. Input copies before timing. tracemalloc peak includes output, excludes inputs.",
        cases=[],
    )
    for n, (alt, method) in EXTRA.items():
        if IN_BOOK:
            (directory,) = (HERE / "problems").glob(f"{n:04d}-*")
            paths = [directory / "solution.py", directory / "alternative.py"]
        else:
            paths = [
                STAGE / "python3" / qs[n]["python_solution"],
                STAGE / "alternatives" / alt,
            ]
        functions = [benchmark_function(path, method) for path in paths]
        for label, fresh, repeats in sample(n):
            answers, peaks = zip(*(measure(fn, fresh) for fn in functions))
            if n == 206:
                answers = list(map(values, answers))
            if answers[0] != answers[1]:
                raise ValueError("Different outputs")
            times = [[], []]
            for iteration in range(9):
                if n == 146:
                    gc.collect()
                for i in (0, 1) if iteration % 2 else (1, 0):
                    fn = functions[i]
                    batch = [fresh() for _ in range(repeats)]
                    begin = perf_counter_ns()
                    for args in batch:
                        fn(*args)
                    times[i].append((perf_counter_ns() - begin) / repeats)
            result = dict(
                question=n,
                case=label,
                evaluations_per_batch=repeats,
                candidates=[
                    dict(
                        file=path.name,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        ns=times[i],
                        median_us=round(median(times[i]) / 1000, 3),
                        peak_bytes=peaks[i],
                    )
                    for i, path in enumerate(paths)
                ],
            )
            print(
                n,
                label,
                "主实现、对照实现的中位耗时（微秒）",
                [item["median_us"] for item in result["candidates"]],
                "峰值（字节）",
                [item["peak_bytes"] for item in result["candidates"]],
                flush=True,
            )
            report["cases"].append(result)
    if not IN_BOOK:
        (ROOT / "reports/local_comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
