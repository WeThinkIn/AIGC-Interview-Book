"""Compare bounded exhaustive cases against independent, direct definitions.

All languages consume the same cases. No network or persistent build directory.
"""

from collections import Counter
from itertools import product, combinations, combinations_with_replacement, permutations
import argparse
import json
import math
from pathlib import Path
import runpy

import check_large
import check_native

BASE = Path(__file__).resolve().parent
METHOD = {
    15: "threeSum",
    32: "longestValidParentheses",
    41: "firstMissingPositive",
    128: "longestConsecutive",
    131: "partition",
    169: "majorityElement",
    200: "numIslands",
    207: "canFinish",
    238: "productExceptSelf",
    239: "maxSlidingWindow",
    394: "decodeString",
    438: "findAnagrams",
    763: "partitionLabels",
    994: "orangesRotting",
}


def words(maxsize):
    for length in range(1, maxsize + 1):
        for text in product("abc", repeat=length):
            yield "".join(text)


def synchronous(cells, rows, cols):
    # Compute all changes from the old board before applying one minute.
    grid = list(cells)
    elapsed = 0
    while 1 in grid:
        update = []
        for pos, value in enumerate(grid):
            if value != 1:
                continue
            r, c = divmod(pos, cols)
            if any(
                0 <= y < rows and 0 <= x < cols and grid[y * cols + x] == 2
                for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            ):
                update.append(pos)
        if not update:
            return -1
        for pos in update:
            grid[pos] = 2
        elapsed += 1
    return elapsed


def island_count(cells, rows, cols):
    # Unite each occupied cell with already scanned neighbors.
    representative = list(range(len(cells)))

    def find(i):
        while i != representative[i]:
            i = representative[i]
        return i

    for i, land in enumerate(cells):
        if not land:
            continue
        if i >= cols and cells[i - cols]:
            representative[find(i)] = find(i - cols)
        if i % cols and cells[i - 1]:
            representative[find(i)] = find(i - 1)
    return len({find(i) for i, x in enumerate(cells) if x})


def cases(n):
    if n == 131:
        for size in range(1, 9):
            for chars in product("ab", repeat=size):
                text = "".join(chars)
                legal = []
                for mask in range(1 << (size - 1)):
                    cuts = (
                        [0] + [i + 1 for i in range(size - 1) if mask >> i & 1] + [size]
                    )
                    pieces = [text[a:b] for a, b in zip(cuts, cuts[1:])]
                    if all(p == p[::-1] for p in pieces):
                        legal.append(",".join(pieces))
                yield (text,), sorted(legal)
        return
    if n == 200:
        for m, k in product(range(1, 5), repeat=2):
            for flat in product((0, 1), repeat=m * k):
                grid = tuple(flat[i : i + k] for i in range(0, len(flat), k))
                yield (grid,), island_count(flat, m, k)
        return
    if n == 207:
        for courses in range(1, 5):
            vertices = range(courses)
            edges = list(product(vertices, repeat=2))
            # A graph is feasible if it is a subset of some total order.
            valid = []
            for order in permutations(vertices):
                valid.append(
                    sum(
                        1 << i
                        for i, (a, b) in enumerate(edges)
                        if order.index(b) < order.index(a)
                    )
                )
            for mask in range(1 << len(edges)):
                rules = tuple(pair for i, pair in enumerate(edges) if mask >> i & 1)
                feasible = any(mask & ~allowed == 0 for allowed in valid)
                yield (courses, rules), int(feasible)
        return
    if n == 239:
        for size in range(1, 9):
            for a in product((-5, 0, 4), repeat=size):
                for k in range(1, size + 1):
                    yield (a, k), [max(a[i : i + k]) for i in range(size - k + 1)]
        return
    if n == 15:

        def triples(data):
            return sorted(
                {tuple(sorted(row)) for row in combinations(data, 3) if sum(row) == 0}
            )

        for size in range(3, 8):
            for values in combinations_with_replacement(range(-4, 5), size):
                data = values[::2] + values[1::2][::-1]
                yield (data,), triples(data)
        for data in (
            (-100000, 0, 100000, -50000, -50000, 0, 0),
            (-2, -1, 0, 1, 2, 2, 1, -2, -1),
        ):
            yield (data,), triples(data)
    elif n == 32:
        for size in range(1, 14):
            for chars in product("()", repeat=size):
                text = "".join(chars)
                best = 0
                for start in range(size):
                    unmatched = 0
                    for end in range(start, size):
                        unmatched += 1 if text[end] == "(" else -1
                        if unmatched < 0:
                            break
                        if not unmatched:
                            best = max(best, end - start + 1)
                yield (text,), best
    elif n == 41:
        for size in range(1, 6):
            for a in product((-(2**31), -1, 0, 1, 2, 3, 4, 2**31 - 1), repeat=size):
                yield (a,), next(v for v in range(1, size + 2) if v not in a)
    elif n == 128:
        for size in range(7):
            for vs in combinations_with_replacement(
                (-(10**9), -3, -2, -1, 0, 1, 2, 3, 4, 10**9), size
            ):
                data = vs[::-2] + vs[-2::-2]
                prev = None
                length = best = 0
                for value in sorted(set(data)):
                    length = length + 1 if prev is not None and value == prev + 1 else 1
                    prev = value
                    best = max(length, best)
                yield (data,), best
    elif n == 169:
        for length in range(1, 10):
            for a in product((-1, 0, 1), repeat=length):
                for x in (-1, 0, 1):
                    if a.count(x) * 2 > length:
                        yield (a,), x
                        break
    elif n == 238:
        for length in range(2, 7):
            for a in product(range(-2, 3), repeat=length):
                yield (a,), [math.prod(a[:i] + a[i + 1 :]) for i in range(length)]
    elif n == 394:
        # Generate the encoded and decoded strings together. No parser is used.
        for before, inner, after in product(("", "a", "bc"), repeat=3):
            for middle in ("a", "ba", "zzz", "pqrs"):
                for m, k in product((1, 2, 3, 10, 21), repeat=2):
                    encoded = f"{before}{m}[{inner}{k}[{middle}]{after}]x"
                    want = before + (inner + middle * k + after) * m + "x"
                    assert len(encoded) <= 30 and len(want) <= 100000
                    yield (encoded,), want
        for text in ("x", "ab", "abxy"):
            for k in (1, 2, 3, 12, 99, 300):
                yield (f"{k}[{text}]2[b]3[a]",), text * k + "bbaaa"
    elif n == 438:
        patterns = [(p, sorted(p)) for p in words(3)]
        for s in words(6):
            for p, key in patterns:
                m = len(p)
                found = [
                    i for i in range(len(s) - m + 1) if sorted(s[i : i + m]) == key
                ]
                yield (s, p), found
    elif n == 763:
        for s in words(7):
            # A cut is valid exactly when the two alphabets are disjoint.
            stops = [0] + [
                i for i in range(1, len(s) + 1) if set(s[:i]).isdisjoint(s[i:])
            ]
            yield (s,), [b - a for a, b in zip(stops, stops[1:])]
    elif n == 994:
        for m, k in product(range(1, 4), repeat=2):
            for flat in product(range(3), repeat=m * k):
                board = tuple(flat[i : i + k] for i in range(0, len(flat), k))
                yield (board,), synchronous(flat, m, k)


def encode(n, args, want):
    if n in (200, 994):
        (grid,) = args
        inp = [len(grid), len(grid[0]), *(x for line in grid for x in line)]
    elif n == 207:
        k, edges = args
        inp = [k, len(edges), *(x for edge in edges for x in edge)]
    elif n == 239:
        inp = [len(args[0]), *args[0], args[1]]
    elif n in (15, 41, 128, 169, 238):
        inp = [len(args[0]), *args[0]]
    else:
        inp = list(args)
    if n == 15:
        result = [len(want), *(v for row in want for v in row)]
    else:
        result = [len(want), *want] if type(want) is list else [want]
    return " ".join(str(x) for x in inp + result) + "\n"


def python_test(n, path, records):
    cls = runpy.run_path(str(path))["Solution"]
    method = getattr(cls(), METHOD[n])
    for args, want in records:
        if n == 200:
            actual = method([list(map(str, r)) for r in args[0]])
        elif n == 207:
            actual = method(args[0], [list(r) for r in args[1]])
        elif n == 239:
            actual = method(list(args[0]), args[1])
        elif n == 131:
            actual = sorted(",".join(group) for group in method(*args))
        elif n == 994:
            actual = method([list(r) for r in args[0]])
        elif n in (15, 41, 128, 169, 238):
            actual = method(list(args[0]))
        else:
            actual = method(*args)
        if n == 438:
            actual = sorted(actual)
        if n == 15:
            actual = sorted(tuple(sorted(t)) for t in actual)
        assert actual == want, (n, path.name, args, actual, want)


def native_test(n, java, count):
    if java:
        body = f"""
        try(BufferedReader stream=new BufferedReader(new FileReader("{n}.txt"))){{
            for(int tc=0;tc<{count};tc++){{
                StringTokenizer in=new StringTokenizer(stream.readLine());
        """
        integer = "Integer.parseInt(in.nextToken())"
        string = "in.nextToken()"
    else:
        body = f"""
        ifstream stream("{n}.txt");
        auto number=[&](){{int v; ensure(bool(stream>>v)); return v;}};
        auto word=[&](){{string v; ensure(bool(stream>>v)); return v;}};
        for(int tc=0;tc<{count};tc++){{
        """
        integer = "number()"
        string = "word()"
    auto = "var" if java else "auto"
    if n in (200, 994):
        body += f"int m={integer},cols={integer};"
        dtype = "char" if n == 200 else "int"
        body += (
            f"{dtype}[][] a=new {dtype}[m][cols];"
            if java
            else f"vector<vector<{dtype}>> a(m,vector<{dtype}>(cols));"
        )
        value = f"(char)('0'+{integer})" if n == 200 else integer
        body += f"for(int i=0;i<m;i++)for(int j=0;j<cols;j++)a[i][j]={value};"
    elif n == 207:
        body += f"int a={integer},m={integer};"
        body += (
            "int[][] b=new int[m][2];"
            if java
            else "vector<vector<int>> b(m,vector<int>(2));"
        )
        body += f"for(int i=0;i<m;i++)for(int j=0;j<2;j++)b[i][j]={integer};"
    elif n in (15, 41, 128, 169, 238, 239):
        body += f"int m={integer};"
        body += "int[] a=new int[m];" if java else "vector<int> a(m);"
        body += f"for(int i=0;i<m;i++)a[i]={integer};"
        if n == 239:
            body += f"int b={integer};"
    else:
        body += f"{auto} a={string};"
        if n == 438:
            body += f"{auto} b={string};"
    params = "a,b" if n in (207, 239, 438) else "a"
    body += f"{auto} got=s.{METHOD[n]}({params});"
    if n == 15:
        body += f"int size={integer};ensure(got.size()==size);"
        if java:
            body += """
            int[][] normalized=new int[size][3];
            for(int i=0;i<size;i++){
                var row=got.get(i);
                ensure(row.size()==3);
                for(int j=0;j<3;j++)normalized[i][j]=row.get(j);
                Arrays.sort(normalized[i]);
            }
            Arrays.sort(normalized, (p,q) -> Arrays.compare(p,q));
            """
        else:
            body += """
            for(auto& row:got){
                ensure(row.size()==3);
                sort(row.begin(),row.end());
            }
            sort(got.begin(),got.end());
            const auto& normalized=got;
            """
        body += f"for(int i=0;i<size;i++)for(int j=0;j<3;j++)ensure(normalized[i][j]=={integer});"
    elif n in (32, 41, 128, 169, 200, 994):
        body += f"ensure(got=={integer});"
    elif n == 207:
        body += f"ensure(got==({integer}!=0));"
    elif n == 131:
        body += f"int size={integer};ensure(got.size()==size);"
        if java:
            body += 'List<String> found=new ArrayList<>();for(var part:got)found.add(String.join(",",part));Collections.sort(found);'
            body += f"for(String x:found)ensure(x.equals({string}));"
        else:
            body += 'vector<string> found; for(auto& part:got){string joined;for(auto& piece:part){if(!joined.empty())joined+=",";joined+=piece;}found.push_back(joined);}sort(found.begin(),found.end());'
            body += f"for(const auto& x:found)ensure(x=={string});"
    elif n == 394:
        body += f"ensure(got.equals({string}));" if java else f"ensure(got=={string});"
    else:
        if n == 438:
            if java:
                body += (
                    "List<Integer> copy=new ArrayList<>(got);Collections.sort(copy);"
                )
            else:
                body += "sort(got.begin(),got.end());"
        length = "got.length" if java and n in (238, 239) else "got.size()"
        value = (
            "got[i]"
            if not java or n in (238, 239)
            else ("copy.get(i)" if n == 438 else "got.get(i)")
        )
        body += f"int size={integer};ensure({length}==size);for(int i=0;i<size;++i)ensure({value}=={integer});"
    if java:
        body += "ensure(!in.hasMoreTokens());}ensure(stream.readLine()==null);}catch(IOException ex){throw new RuntimeException(ex);}"
    else:
        body += "}string extra;ensure(!(stream>>extra));"
    return body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", type=int, choices=sorted(METHOD))
    p.add_argument("--lang", choices=["python3", "cpp", "java", "all"], default="all")
    p.add_argument("--ubsan", action="store_true")
    a = p.parse_args()
    assert __debug__, "Use Python without -O"
    a.batch_size = 40
    ids = set(a.only or METHOD)
    items = [
        q
        for q in json.loads((BASE / "index.json").read_text())["questions"]
        if q["number"] in ids
    ]
    assert len(items) == len(ids)
    versions = Counter()
    checks = Counter()
    sizes = {}
    streams = {}
    for q in items:
        n = q["number"]
        rows = list(cases(n))
        expected = {
            15: 2 + sum(math.comb(8 + n, n) for n in range(3, 8)),
            32: 2**14 - 2,
            41: sum(8**n for n in range(1, 6)),
            128: sum(math.comb(9 + n, n) for n in range(7)),
            131: 510,
            200: sum(2 ** (m * k) for m, k in product(range(1, 5), repeat=2)),
            207: sum(2 ** (m * m) for m in range(1, 5)),
            239: sum(k * 3**k for k in range(1, 9)),
            169: sum(
                3 * math.comb(m, j) * 2 ** (m - j)
                for m in range(1, 10)
                for j in range(m // 2 + 1, m + 1)
            ),
            238: 19525,
            394: 2718,
            438: 42588,
            763: 3279,
            994: 21297,
        }
        assert len(rows) == expected[n], (n, len(rows))
        sizes[n] = len(rows)
        streams[n] = "".join(encode(n, *r) for r in rows)
        for entry in q["entries"]:
            lang = entry["language"]
            if a.lang not in ("all", lang):
                continue
            path = BASE / str(n) / entry["file"]
            assert path.parent == BASE / str(n) and not path.is_symlink()
            assert check_native.digest(path) == entry["source_sha256"]
            if lang == "python3":
                python_test(n, path, rows)
            versions[lang] += 1
            checks[lang] += len(rows)
    for lang in ("cpp", "java"):
        if versions[lang]:
            tests = {n: native_test(n, lang == "java", sizes[n]) for n in ids}
            assert (
                check_large.exercise(lang, items, a, tests, streams) == versions[lang]
            )
    assert sum(checks.values()) > 0
    print(json.dumps(dict(inputs=sizes, versions=versions, checks=checks)))


if __name__ == "__main__":
    main()
