"""Independent, bounded checks for order, insertion, selection and in-place updates.

The reference results are constructed using scans, explicit enumeration, or
sorting. Input for all implementations comes from the same sequence of cases.
"""

import argparse
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
import json
from pathlib import Path
import runpy

import check_large
import check_native

BASE = Path(__file__).resolve().parent
METHOD = {
    4: "findMedianSortedArrays",
    31: "nextPermutation",
    33: "search",
    34: "searchRange",
    35: "searchInsert",
    74: "searchMatrix",
    75: "sortColors",
    153: "findMin",
    189: "rotate",
    215: "findKthLargest",
    240: "searchMatrix",
    283: "moveZeroes",
    287: "findDuplicate",
}
IN_PLACE = {31, 75, 189, 283}
MATRIX = {74, 240}
TARGET = {33, 34, 35, 74, 189, 215, 240}
EXPECTED_COUNTS = {
    4: 15875,
    31: 9840,
    33: 10240,
    34: 5544,
    35: 2550,
    74: 1939,
    75: 9840,
    153: 1024,
    189: 700,
    215: 21324,
    240: 2310,
    283: 9840,
    287: 5841,
}


def sorted_vectors(values, start, end):
    for size in range(start, end + 1):
        yield from combinations_with_replacement(values, size)


def cases(n):
    if n == 4:
        arrays = list(sorted_vectors((-8, -1, 0, 2, 7), 0, 4))
        for a, b in product(arrays, repeat=2):
            if not a and not b:
                continue
            merged = sorted(a + b)
            size = len(merged)
            # Compare twice the median as an integer, including odd negative sums.
            yield (a, b), merged[(size - 1) // 2] + merged[size // 2]
    elif n == 34:
        for a in sorted_vectors(range(-2, 3), 0, 7):
            for x in range(-3, 4):
                indices = [i for i, v in enumerate(a) if v == x]
                yield (a, x), [indices[0], indices[-1]] if indices else [-1, -1]
    elif n in (33, 35, 153):
        for length in range(1, 9):
            for seq in combinations(range(-4, 4), length):
                if n == 35:
                    for x in range(-5, 5):
                        yield (seq, x), sum(v < x for v in seq)
                else:
                    for shift in range(length):
                        a = seq[shift:] + seq[:shift]
                        if n == 153:
                            yield (a,), min(a)
                        else:
                            for x in range(-5, 5):
                                yield (a, x), a.index(x) if x in a else -1
    elif n in MATRIX:
        for m, k in product(range(1, 4), repeat=2):
            if n == 74:
                inputs = combinations_with_replacement((-2, -1, 0, 1, 2), m * k)
            else:
                inputs = product((-1, 0, 2), repeat=m * k)
            for a in inputs:
                if n == 74 and not all(a[i - 1] < a[i] for i in range(k, len(a), k)):
                    continue
                if n == 240 and (
                    any(a[i] > a[i + k] for i in range(len(a) - k))
                    or any(a[i - 1] > a[i] for i in range(1, len(a)) if i % k)
                ):
                    continue
                grid = tuple(a[i : i + k] for i in range(0, len(a), k))
                for x in range(-3, 4):
                    yield (grid, x), int(x in a)
    elif n == 31:
        # Lexicographically ordered product supplies the permutation successor
        # for every multiset without reproducing the pivot algorithm.
        for size in range(1, 9):
            first = {}
            previous = {}
            for a in product((0, 1, 2), repeat=size):
                category = tuple(sorted(a))
                if category in previous:
                    yield (previous[category],), list(a)
                else:
                    first[category] = a
                previous[category] = a
            for category, last in previous.items():
                yield (last,), list(first[category])
    elif n in (75, 283):
        alphabet = (0, 1, 2) if n == 75 else (-2147483648, 0, 2147483647)
        for size in range(1, 9):
            for a in product(alphabet, repeat=size):
                yield (a,), sorted(a) if n == 75 else sorted(a, key=lambda x: x == 0)
    elif n == 189:
        for size in range(1, 26):
            a = tuple(range(size))
            for shift in (*range(2 * size + 1), 100000):
                want = [None] * size
                for i, x in enumerate(a):
                    want[(i + shift) % size] = x
                yield (a, shift), want
    elif n == 215:
        for size in range(1, 8):
            for a in product((-10000, 0, 10000), repeat=size):
                for k, x in enumerate(sorted(a, reverse=True), 1):
                    yield (a, k), x
    elif n == 287:
        # The repeated value is allowed to occur more than twice.
        for upper in range(1, 6):
            for a in product(range(1, upper + 1), repeat=upper + 1):
                repeat = [k for k, v in Counter(a).items() if v > 1]
                if len(repeat) == 1:
                    yield (a,), repeat[0]
    else:
        raise KeyError(n)


def encode(n, args, want):
    a = args[0]
    if n in MATRIX:
        data = [len(a), len(a[0]), *(x for row in a for x in row)]
    else:
        data = [len(a), *a]
    if n == 4:
        data.extend([len(args[1]), *args[1]])
    elif n in TARGET:
        data.append(args[1])
    data.extend([len(want), *want] if isinstance(want, list) else [want])
    return " ".join(map(str, data)) + "\n"


def python_test(n, path, rows):
    cls = runpy.run_path(str(path))["Solution"]
    fn = getattr(cls(), METHOD[n])
    for args, expected in rows:
        a = [list(v) for v in args[0]] if n in MATRIX else list(args[0])
        rest = [list(args[1])] if n == 4 else args[1:]
        got = fn(a, *rest)
        if n in IN_PLACE:
            assert got is None, (n, path.name, "in-place")
            got = a
        if n == 4:
            got *= 2
        if n == 287:
            assert tuple(a) == args[0], (n, path.name, "input changed")
        assert got == expected, (n, path.name, args, got, expected)


def native(n, java, count):
    if java:
        code = f'try(BufferedReader f=new BufferedReader(new FileReader("{n}.txt"))){{for(int tc=0;tc<{count};tc++){{StringTokenizer in=new StringTokenizer(f.readLine());'
        take = "Integer.parseInt(in.nextToken())"
    else:
        code = f'ifstream f("{n}.txt");auto take=[&](){{int x;ensure(bool(f>>x));return x;}};for(int tc=0;tc<{count};tc++){{'
        take = "take()"

    def array(name):
        var = "size" + name
        alloc = (
            f"int[] {name}=new int[{var}];" if java else f"vector<int> {name}({var});"
        )
        return (
            f"int {var}={take};" + alloc + f"for(int i=0;i<{var};++i){name}[i]={take};"
        )

    if n in MATRIX:
        code += f"int m={take},cols={take};"
        code += (
            "int[][] a=new int[m][cols];"
            if java
            else "vector<vector<int>> a(m,vector<int>(cols));"
        )
        code += f"for(int i=0;i<m;i++)for(int j=0;j<cols;j++)a[i][j]={take};"
    else:
        code += array("a")
    if n == 4:
        code += array("b")
    elif n in TARGET:
        code += f"int b={take};"
    if n == 287:
        code += "int[] original=a.clone();" if java else "auto original=a;"
    call = f"s.{METHOD[n]}(" + ("a,b" if n in TARGET or n == 4 else "a") + ");"
    if n in IN_PLACE:
        code += call
        value = "a"
    else:
        code += ("var " if java else "auto ") + "got=" + call
        value = "got"
    if n in IN_PLACE or n == 34:
        code += array("want")
        code += (
            f"ensure(Arrays.equals({value},want));"
            if java
            else f"ensure({value}==want);"
        )
    elif n in MATRIX:
        code += f"ensure(got==({take}!=0));"
    else:
        code += f"ensure({'2*' if n==4 else ''}got=={take});"
    if n == 287:
        code += "ensure(Arrays.equals(a,original));" if java else "ensure(a==original);"
    if java:
        code += "ensure(!in.hasMoreTokens());}ensure(f.readLine()==null);}catch(IOException ex){throw new RuntimeException(ex);}"
    else:
        code += "}string extra;ensure(!(f>>extra));"
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", type=int, choices=sorted(METHOD))
    p.add_argument("--lang", choices=["python3", "cpp", "java", "all"], default="all")
    p.add_argument("--ubsan", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    a.batch_size = 32
    ids = set(a.only or METHOD)
    items = [
        p
        for p in json.loads((BASE / "index.json").read_text())["questions"]
        if p["number"] in ids
    ]
    assert len(ids) == len(items)
    apis = json.loads((BASE / "python_cases.json").read_text())
    inputs = {}
    versions = Counter()
    checks = Counter()
    streams = {}
    for q in items:
        n = q["number"]
        assert apis[str(n)]["method"] == METHOD[n]
        rows = list(cases(n))
        assert len({args for args, want in rows}) == len(rows) == EXPECTED_COUNTS[n], n
        inputs[n] = len(rows)
        streams[n] = "".join(encode(n, *row) for row in rows)
        for e in q["entries"]:
            lang = e["language"]
            if a.lang not in ("all", lang):
                continue
            path = BASE / str(n) / e["file"]
            assert (
                path.parent == BASE / str(n)
                and not path.is_symlink()
                and check_native.digest(path) == e["source_sha256"]
            )
            if lang == "python3":
                python_test(n, path, rows)
            versions[lang] += 1
            checks[lang] += len(rows)
    for lang in ("cpp", "java"):
        if versions[lang]:
            tests = {n: native(n, lang == "java", inputs[n]) for n in ids}
            assert (
                check_large.exercise(lang, items, a, tests, streams) == versions[lang]
            )
    assert sum(checks.values()) > 0
    print(json.dumps(dict(inputs=inputs, versions=versions, checks=checks)))


if __name__ == "__main__":
    main()
