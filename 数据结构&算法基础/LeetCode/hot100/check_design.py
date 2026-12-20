"""Replay identical design-problem traces in Python, Java and C++.

All expected query results come from deterministic local reference models.
The generated input files live only in the test runner's temporary directory.
"""

import argparse
from bisect import insort, bisect_left
from collections import Counter, OrderedDict
import json
from pathlib import Path
from random import Random
import runpy
import string

import check_large
from check_native import digest

BASE = Path(__file__).resolve().parent
CAPACITY = 173
META = {
    146: ("LRUCache", 200000),
    155: ("MinStack", 30000),
    208: ("Trie", 30000),
    295: ("MedianFinder", 50000),
}


def stream(n):
    """Rows contain the operation name, its argument and a value or query result."""
    rng = Random(750031 + n)
    limit = META[n][1]
    if n == 146:
        seen = OrderedDict()
        for i in range(limit):
            k = rng.randrange(10001) if i % 3 == 0 else rng.randrange(240)
            if i % 503 == 0:
                k = 10000
            if rng.randrange(4) < 2:
                v = rng.randrange(100001)
                seen[k] = v
                seen.move_to_end(k)
                if len(seen) > CAPACITY:
                    seen.popitem(last=False)
                yield "put", k, v
            else:
                v = seen.get(k, -1)
                if k in seen:
                    seen.move_to_end(k)
                yield "get", k, v
    elif n == 155:
        stack = []
        special = [-(2**31), 2**31 - 1, -1, -1, 0, 1, 0]
        for i in range(limit):
            op = rng.randrange(6)
            if not stack or op < 2:
                x = (
                    rng.choice(special)
                    if i % 3 == 0
                    else rng.randint(-(2**31), 2**31 - 1)
                )
                stack.append(x)
                yield "push", x, 0
            elif op < 4:
                stack.pop()
                yield "pop", 0, 0
            elif op == 4:
                yield "top", 0, stack[-1]
            else:
                yield "getMin", 0, min(stack)
    elif n == 208:
        words = []
        pool = [
            "".join(rng.choices(string.ascii_lowercase, k=rng.randrange(1, 14)))
            for i in range(2400)
        ]
        pool[0] = "z" * 2000
        for i in range(limit):
            word = pool[0] if i == 0 else rng.choice(pool)
            op = rng.randrange(5) if i else 0
            if op < 2:
                pos = bisect_left(words, word)
                if pos == len(words) or words[pos] != word:
                    words.insert(pos, word)
                yield "insert", word, 0
            else:
                key = word[: rng.randint(1, len(word))] if i % 3 else word
                j = bisect_left(words, key)
                if op == 2:
                    yield "search", key, int(j < len(words) and words[j] == key)
                else:
                    yield "startsWith", key, int(
                        j < len(words) and words[j].startswith(key)
                    )
    elif n == 295:
        ordered = []
        for i in range(limit):
            if not ordered or rng.randrange(5) < 3:
                x = (
                    rng.choice([-100000, 100000, 0, -1, 1])
                    if i % 5 == 0
                    else rng.randint(-100000, 100000)
                )
                insort(ordered, x)
                yield "addNum", x, 0
            else:
                m = len(ordered)
                # Store twice the exact median, preserving both .0 and .5 values.
                yield "findMedian", 0, ordered[(m - 1) // 2] + ordered[m // 2]


def replay(cls, n, rows):
    obj = cls(CAPACITY) if n == 146 else cls()
    for i, (op, arg, v) in enumerate(rows):
        f = getattr(obj, op)
        if op == "put":
            good = f(arg, v) is None
        elif op == "pop":
            good = f() is None
        elif op in ("addNum", "push", "insert"):
            good = f(arg) is None
        elif op == "findMedian":
            good = f() * 2 == v
        elif op in ("top", "getMin"):
            good = f() == v
        elif op in ("search", "startsWith"):
            good = f(arg) is bool(v)
        else:
            good = f(arg) == v
        assert good, (n, i, op)


def native_body(n, java):
    name, total = META[n]
    params = str(CAPACITY) if n == 146 else ""
    code = f"{name} obj" + (
        f"=new {name}({params});" if java else (f"({params});" if params else ";")
    )
    if java:
        code += (
            f"""
        try(BufferedReader reader=new BufferedReader(new FileReader("{n}.txt"))){{
            for(int i=0;i<{total};i++){{
                StringTokenizer row=new StringTokenizer(reader.readLine());
                String op=row.nextToken();
                """
            + (
                "String arg=row.nextToken();"
                if n == 208
                else "int arg=Integer.parseInt(row.nextToken());"
            )
            + """
                int expected=Integer.parseInt(row.nextToken());
        """
        )
    else:
        code += (
            f"""
        ifstream reader("{n}.txt");
        for(int i=0;i<{total};i++){{
            string op;
            """
            + ("string arg;" if n == 208 else "int arg;")
            + """
            int expected;
            ensure(bool(reader>>op>>arg>>expected));
        """
        )
    checks = {
        146: {
            "put": "obj.put(arg,expected);",
            "get": "ensure(obj.get(arg)==expected);",
        },
        155: {
            "push": "obj.push(arg);",
            "pop": "obj.pop();",
            "getMin": "ensure(obj.getMin()==expected);",
            "top": "ensure(obj.top()==expected);",
        },
        208: {
            "insert": "obj.insert(arg);",
            "search": "ensure(obj.search(arg)==(expected!=0));",
            "startsWith": "ensure(obj.startsWith(arg)==(expected!=0));",
        },
        295: {
            "addNum": "obj.addNum(arg);",
            "findMedian": "ensure(2*obj.findMedian()==expected);",
        },
    }
    for op, check in checks[n].items():
        expr = f'op.equals("{op}")' if java else f'op=="{op}"'
        code += f"if ({expr}){{{check}}} else "
    code += "ensure(false);}"
    if java:
        code += "ensure(reader.readLine()==null);}catch(IOException e){throw new RuntimeException(e);}"
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", choices=["python3", "cpp", "java", "all"], default="all")
    p.add_argument("--only", type=int, choices=sorted(META), nargs="+")
    p.add_argument("--ubsan", action="store_true")
    a = p.parse_args()
    assert __debug__, "Run without -O"
    a.batch_size = 24
    data = json.loads((BASE / "index.json").read_text())["questions"]
    items = [q for q in data if q["number"] in META]
    assert len(items) == 4
    checks = Counter()
    versions = Counter()
    streams = {}
    queries = {}
    for q in items:
        n = q["number"]
        if a.only and n not in a.only:
            continue
        rows = list(stream(n))
        assert len(rows) == META[n][1]
        queries[n] = sum(
            x[0] not in ("put", "insert", "push", "pop", "addNum") for x in rows
        )
        streams[n] = "".join(f"{action} {arg} {v}\n" for action, arg, v in rows)
        for v in q["entries"]:
            lang = v["language"]
            if a.lang not in ("all", lang):
                continue
            versions[lang] += 1
            if lang == "python3":
                file = BASE / str(n) / v["file"]
                assert (
                    file.parent == BASE / str(n)
                    and not file.is_symlink()
                    and digest(file) == v["source_sha256"]
                )
                cls = runpy.run_path(str(file))[META[n][0]]
                replay(cls, n, rows)
            checks[lang] += len(rows)
    for lang in ("cpp", "java"):
        if lang in checks:
            tests = {n: native_body(n, lang == "java") for n in META}
            assert (
                check_large.exercise(lang, items, a, tests, streams) == versions[lang]
            )
    print(
        json.dumps(dict(versions=versions, operations=checks, queriesPerTrace=queries))
    )


if __name__ == "__main__":
    main()
