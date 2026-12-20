"""Additional independent checks for the 55 Hot 100 problems outside the
specialized shape, identity, design, small-input and ordered-input exercises.
Inputs are shared across all implementations. No network or stored answers.
"""

import argparse
from collections import Counter, defaultdict, deque
from itertools import product, combinations, combinations_with_replacement, permutations
from math import comb, prod, isqrt
import json
from pathlib import Path

import check_large
from check_limits import bind, exercise
import check_native as native
from check_trees import shapes, paths

BASE = Path(__file__).resolve().parent
ARRAY = {1, 11, 42, 560, 53, 739, 84, 347, 121, 55, 45, 198, 300, 152, 416, 136}
TEXT = {3, 5, 20, 49, 76, 1143, 72, 139}
GRID = {48, 54, 56, 64, 73, 79}
COINS = {70, 118, 279, 322, 62}
OBJECT = {206, 21, 19, 24, 94, 104, 226, 101, 102, 108, 98, 199, 114, 105}
ENUM = {46, 78, 17, 39, 22, 51}
NUMBERS = ARRAY | TEXT | GRID | COINS | OBJECT | ENUM
assert len(NUMBERS) == 55


def words(alphabet, low, high):
    for size in range(low, high + 1):
        for seq in product(alphabet, repeat=size):
            yield "".join(seq)


def segments(seq):
    return (seq[i:j] for i, j in combinations(range(len(seq) + 1), 2))


def vectors(n):
    if n == 136:
        for length in range(1, 5):
            values = (-30000, -3, 0, 30000)[:length]
            for single in values:
                items = values + tuple(v for v in values if v != single)
                for row in sorted(set(permutations(items))):
                    yield [list(row)], single
        return
    values = {
        1: (-1, 0, 3),
        53: (-2, 0, 3),
        560: (-1, 0, 2),
        739: (30, 71, 100),
        152: (-2, 0, 3),
        300: (-4, 0, 7),
        416: (1, 2, 5),
        347: (-10000, 0, 10000),
    }.get(n, (0, 1, 3))
    for length in range(2 if n in (1, 11) else 1, 8):
        for seq in product(values, repeat=length):
            a = list(seq)
            if n == 1:
                pairs = defaultdict(list)
                for i, j in combinations(range(length), 2):
                    pairs[seq[i] + seq[j]].append([i, j])
                for total, candidates in pairs.items():
                    if len(candidates) == 1:
                        yield [a, total], candidates[0]
            elif n == 560:
                totals = Counter(sum(part) for part in segments(seq))
                for target in (-2, 0, 1, 3):
                    yield [a, target], totals[target]
            elif n == 347:
                counts = Counter(seq).most_common()
                for k in range(1, len(counts) + 1):
                    if k == len(counts) or counts[k - 1][1] > counts[k][1]:
                        yield [a, k], [x for x, c in counts[:k]]
            elif n == 11:
                yield [a], max(
                    (j - i) * min(seq[i], seq[j])
                    for i, j in combinations(range(length), 2)
                )
            elif n == 42:
                yield [a], sum(
                    min(max(seq[: i + 1]), max(seq[i:])) - v for i, v in enumerate(seq)
                )
            elif n == 84:
                yield [a], max(len(part) * min(part) for part in segments(seq))
            elif n == 739:
                yield [a], [
                    next((j - i for j in range(i + 1, length) if seq[j] > x), 0)
                    for i, x in enumerate(seq)
                ]
            elif n in (53, 152):
                yield [a], max(map(sum if n == 53 else prod, segments(seq)))
            elif n == 121:
                yield [a], max([0] + [y - x for x, y in combinations(seq, 2)])
            elif n in (55, 45):
                # Breadth-first search in the explicit directed graph.
                layer = {0}
                seen = {0}
                jumps = 0
                while layer and length - 1 not in seen:
                    layer = {
                        j
                        for i in layer
                        for j in range(i + 1, min(length, i + seq[i] + 1))
                    } - seen
                    seen.update(layer)
                    jumps += 1
                if n == 55:
                    yield [a], length - 1 in seen
                elif length - 1 in seen:
                    yield [a], jumps
            elif n == 300:
                yield [a], max(
                    k
                    for k in range(1, length + 1)
                    if any(list(s) == sorted(set(s)) for s in combinations(seq, k))
                )
            elif n == 198:
                yield [a], max(
                    sum(x for i, x in enumerate(seq) if mask >> i & 1)
                    for mask in range(1 << length)
                    if not (mask & (mask >> 1))
                )
            elif n == 416:
                yield [a], any(
                    sum(s) * 2 == sum(seq)
                    for k in range(length // 2 + 1)
                    for s in combinations(seq, k)
                )
            else:
                raise KeyError(n)


def subsequences(s):
    return {"".join(p) for k in range(len(s) + 1) for p in combinations(s, k)}


def strings(n):
    if n == 3:
        for s in words("aA!", 0, 7):
            yield [s], max(
                (len(w) for w in segments(s) if len(set(w)) == len(w)), default=0
            )
    elif n == 5:
        for s in words("aB0", 1, 7):
            yield [s], max((w for w in segments(s) if w == w[::-1]), key=len)
    elif n == 20:
        for s in words("()[]{}", 1, 5):
            reduced = s
            while True:
                t = reduced.replace("()", "").replace("[]", "").replace("{}", "")
                if t == reduced:
                    break
                reduced = t
            yield [s], t == ""
    elif n == 49:
        pool = ["", "a", "b", "ba", "ab", "aa", "bba", "abb", "bab"]
        for size in range(1, 5):
            for s in combinations_with_replacement(pool, size):
                groups = defaultdict(list)
                for w in s:
                    groups["".join(sorted(w))].append(w)
                yield [list(s)], list(groups.values())
    elif n == 76:
        patterns = {t: Counter(t) for t in words("aAB", 1, 3)}
        for s in words("aAB", 1, 5):
            windows = [(w, Counter(w)) for w in segments(s)]
            for t, cnt in patterns.items():
                matches = [w for w, counts in windows if cnt <= counts]
                size = min(map(len, matches), default=0)
                shortest = [w for w in matches if len(w) == size]
                if len(shortest) <= 1:
                    yield [s, t], shortest[0] if shortest else ""
    elif n == 1143:
        allseq = {s: subsequences(s) for s in words("ab", 1, 5)}
        for s, t in product(allseq, repeat=2):
            yield [s, t], max(map(len, allseq[s] & allseq[t]))
    elif n == 72:
        # Enumerate all alignments. A non-aligned letter costs one insertion
        # or deletion; a pair of unequal aligned letters costs one replacement.
        for x, y in product(words("ab", 0, 4), repeat=2):
            yield [x, y], min(
                len(x) + len(y) - 2 * k + sum(a != b for a, b in zip(u, v))
                for k in range(min(len(x), len(y)) + 1)
                for u in combinations(x, k)
                for v in combinations(y, k)
            )
    elif n == 139:
        for d in (
            ["a", "ab", "bab"],
            ["b", "ba", "abb", "bb"],
            ["ab", "ba"],
            ["aa", "aaa", "aaaa"],
        ):
            possible = {""}
            for _ in range(8):
                possible.update({p + w for p in possible for w in d if len(p + w) <= 8})
            for s in words("ab", 1, 8):
                yield [s, d], s in possible
    else:
        raise KeyError(n)


def matrices(n):
    if n == 48:
        for d in range(1, 21):
            m = [[r * d + c - 200 for c in range(d)] for r in range(d)]
            yield [m], [[m[d - 1 - j][i] for j in range(d)] for i in range(d)]
    elif n == 54:
        for h, w in product(range(1, 11), repeat=2):
            m = [[r * w + c for c in range(w)] for r in range(h)]
            answer = []
            while m:
                answer.extend(m[0])
                m = [list(row) for row in zip(*m[1:])][::-1]
            yield [[[r * w + c for c in range(w)] for r in range(h)]], answer
    elif n in (64, 73):
        for h, w in product(range(1, 4), repeat=2):
            for flat in product((0, 9), repeat=h * w):
                m = [list(flat[i : i + w]) for i in range(0, h * w, w)]
                if n == 73:
                    yield [m], [
                        [
                            0 if 0 in row or not all(col) else v
                            for v, col in zip(row, zip(*m))
                        ]
                        for row in m
                    ]
                else:
                    # Choose the time of each down step and score the resulting path.
                    def cost(times):
                        r = c = 0
                        value = m[0][0]
                        for i in range(h + w - 2):
                            if i in times:
                                r += 1
                            else:
                                c += 1
                            value += m[r][c]
                        return value

                    yield [m], min(
                        cost(t) for t in combinations(range(h + w - 2), h - 1)
                    )
    elif n == 56:
        values = [(a, b) for a in range(5) for b in range(a, 5)]
        for k in range(1, 4):
            for group in product(values, repeat=k):
                # Mark half-integers as well, separating [0,1] and [2,3].
                covered = {i for a, b in group for i in range(2 * a, 2 * b + 1)}
                starts = sorted(i // 2 for i in covered if i - 1 not in covered)
                ends = sorted(i // 2 for i in covered if i + 1 not in covered)
                yield [[list(row) for row in group]], [
                    [a, b] for a, b in zip(starts, ends, strict=True)
                ]
    elif n == 79:
        for h, w in ((1, 2), (2, 2), (2, 3)):

            def adjacent(a, b):
                return abs(a // w - b // w) + abs(a % w - b % w) == 1

            routes = [
                path
                for length in range(1, h * w + 1)
                for path in permutations(range(h * w), length)
                if all(adjacent(i, j) for i, j in zip(path, path[1:]))
            ]
            for flat in product("Aa", repeat=h * w):
                m = [list(flat[i : i + w]) for i in range(0, h * w, w)]
                valid = {"".join(flat[i] for i in path) for path in routes}
                for word in words("Aa", 1, h * w + 1):
                    yield [m, word], word in valid
    else:
        raise KeyError(n)


def amounts(n):
    if n == 70:
        for i in range(1, 46):
            yield [i], sum(comb(i - k, k) for k in range(i // 2 + 1))
    elif n == 118:
        for i in range(1, 31):
            yield [i], [[comb(row, j) for j in range(row + 1)] for row in range(i)]
    elif n == 62:
        for h, w in product(range(1, 101), repeat=2):
            ways = comb(h + w - 2, h - 1)
            if ways <= 2 * 10**9:
                yield [h, w], ways
    elif n in (279, 322):
        top = 10000 if n == 279 else 40
        values = [i * i for i in range(1, isqrt(top) + 1)]
        pools = (
            [values]
            if n == 279
            else [
                list(c)
                for k in range(1, 4)
                for c in combinations([1, 2, 3, 5, 7, 8, 11, 2147483647], k)
            ]
        )
        for coins in pools:
            # Find the first level reaching each amount, starting at zero.
            depth = {0: 0}
            todo = deque([0])
            while todo:
                x = todo.popleft()
                for coin in coins:
                    nxt = x + coin
                    if nxt <= top and nxt not in depth:
                        depth[nxt] = depth[x] + 1
                        todo.append(nxt)
            for target in range(int(n == 279), top + 1):
                yield [target] if n == 279 else [coins, target], depth.get(target, -1)
    else:
        raise KeyError(n)


def linked_cases(n):
    if n == 21:
        pool = [
            list(p)
            for length in range(5)
            for p in combinations_with_replacement((-1, 0, 2), length)
        ]
        for a, b in product(pool, repeat=2):
            yield [a, b], sorted(a + b)
    elif n == 19:
        for length in range(1, 31):
            a = [i % 3 for i in range(length)]
            for i in range(length):
                yield [a, length - i], a[:i] + a[i + 1 :]
    else:
        for length in range(101):
            a = [i % 3 for i in range(length)]
            if n == 206:
                yield [a], a[::-1]
            else:
                yield [a], [
                    a[i ^ 1] if (i ^ 1) < length else a[i] for i in range(length)
                ]


def tree_cases(n):
    if n == 108:
        for length in range(1, 129):
            yield [[7 * i - 351 for i in range(length)]], None
        return
    if n not in (98, 101, 105):
        yield [[]], 0 if n == 104 else []
    for size in range(1, 8):
        for shape in shapes(size):
            kids, routes = paths(shape, size)
            # paths() labels vertices by preorder. Compute in-order positions
            # independently via the midpoint of each node's dyadic interval.
            loc = [0] * size
            for i, (left, right) in enumerate(kids):
                for child, sign in ((left, -1), (right, 1)):
                    if child < size:
                        loc[child] = loc[i] + sign * (1 << (size - len(routes[i])))
            inorder = sorted(range(size), key=lambda i: loc[i])
            assert len(set(loc)) == size

            def serialize(vals, mirror=False):
                q = deque([0])
                seq = []
                while q:
                    i = q.popleft()
                    if i == size:
                        seq.append(None)
                    else:
                        seq.append(vals[i])
                        q.extend(kids[i][::-1] if mirror else kids[i])
                while seq and seq[-1] is None:
                    seq.pop()
                return seq

            vals = [(3 * i + 5) % 11 - 5 for i in range(size)]
            ordered = [vals[i] for i in inorder]
            seq = serialize(vals)
            levels = defaultdict(list)
            for i, path in enumerate(routes):
                levels[len(path)].append(vals[i])
            if n == 94:
                yield [seq], ordered
            elif n == 104:
                yield [seq], len(levels)
            elif n == 226:
                yield [seq], serialize(vals, True)
            elif n == 101:
                for keys in (vals, [1] * size):
                    yield [serialize(keys)], serialize(keys) == serialize(keys, True)
            elif n == 102:
                yield [seq], list(levels.values())
            elif n == 98:
                keys = [11 * inorder.index(i) - 30 for i in range(size)]
                yield [serialize(keys)], True
                if size >= 2:
                    # Break the strict order at every adjacent pair separately.
                    for i, j in zip(inorder, inorder[1:]):
                        bad = keys.copy()
                        bad[j] = bad[i]
                        yield [serialize(bad)], False
            elif n == 199:
                yield [seq], [vs[-1] for vs in levels.values()]
            elif n == 114:
                yield [seq], [part for v in vals for part in (v, None)][:-1]
            elif n == 105:
                yield [vals, ordered], seq
            else:
                raise KeyError(n)


def enumerate_answers(n):
    if n in (46, 78):
        for size in range(1, 7 if n == 46 else 11):
            pool = [-8, 3, -1, 6, 0, 9, -2, 2, 10, -10][:size]
            for a in (pool, pool[::-1]) if size > 1 else (pool,):
                if n == 46:
                    yield [a], list(map(list, permutations(a)))
                else:
                    yield [a], [
                        list(row) for k in range(size + 1) for row in combinations(a, k)
                    ]
    elif n == 17:
        dial = dict(
            zip("23456789", ["abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"])
        )
        for s in [*words("23456789", 1, 3), "7979", "2222", "9654", "9327"]:
            yield [s], ["".join(v) for v in product(*(dial[c] for c in s))]
    elif n == 39:
        for values in ([3, 11, 2], [37, 13, 7], [25, 14, 8, 5], [17, 6, 9, 4]):
            out = defaultdict(list)
            for mult in product(*(range(40 // x + 1) for x in values)):
                row = [x for x, count in zip(values, mult) for _ in range(count)]
                if sum(row) <= 40:
                    out[sum(row)].append(row)
            for target in range(1, 41):
                assert len(out[target]) < 150
                yield [values, target], out[target]
    elif n == 22:
        # Unique decomposition of a balanced string at the matching first close.
        balanced = [[""]]
        for pairs in range(1, 9):
            good = [
                "(" + x + ")" + y
                for i in range(pairs)
                for x in balanced[i]
                for y in balanced[pairs - 1 - i]
            ]
            assert len(set(good)) == len(good) == comb(2 * pairs, pairs) // (pairs + 1)
            balanced.append(good)
            yield [pairs], good
    elif n == 51:
        for d in range(1, 10):
            layouts = []
            for perm in permutations(range(d)):
                if (
                    len({i + x for i, x in enumerate(perm)})
                    == d
                    == len({i - x for i, x in enumerate(perm)})
                ):
                    layouts.append(["." * x + "Q" + "." * (d - x - 1) for x in perm])
            assert len(layouts) == [1, 0, 0, 2, 10, 4, 40, 92, 352][d - 1]
            yield [d], layouts
    else:
        raise KeyError(n)


def samples(n):
    if n in ARRAY:
        gen = vectors
    elif n in TEXT:
        gen = strings
    elif n in GRID:
        gen = matrices
    elif n in COINS:
        gen = amounts
    elif n in OBJECT:
        gen = linked_cases if n in {19, 21, 24, 206} else tree_cases
    elif n in ENUM:
        gen = enumerate_answers
    else:
        raise KeyError(n)
    return list(gen(n))


def execute():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--lang", choices=["all", "python3", "cpp", "java"], default="all")
    p.add_argument("--only", nargs="+", type=int, choices=sorted(NUMBERS))
    p.add_argument("--ubsan", action="store_true")
    options = p.parse_args()
    options.batch_size = 30
    allowed = set(options.only or NUMBERS)

    def load(name):
        return json.loads((BASE / name).read_text(encoding="utf-8"))

    all_items = load("index.json")["questions"]
    apis = load("python_cases.json")
    native_data = load("native_cases.json")
    items = [p for p in all_items if p["number"] in allowed]
    assert len(items) == len(allowed)
    rows = {}
    counts = {}
    versions = Counter()
    checks = Counter()
    for item in items:
        n = item["number"]
        rows[n] = samples(n)
        counts[n] = len(rows[n])
        assert (
            counts[n] and len({native.compact(a) for a, w in rows[n]}) == counts[n]
        ), n
        print("Verified inputs", n, counts[n], flush=True)
        for v in item["entries"]:
            lang = v["language"]
            if options.lang not in ("all", lang):
                continue
            source = BASE / str(n) / v["file"]
            assert (
                source.parent == BASE / str(n)
                and not source.is_symlink()
                and native.digest(source) == v["source_sha256"]
            )
            if lang == "python3":
                fn = bind(source, apis[str(n)], n)
                for i, (args, want) in enumerate(rows[n]):
                    try:
                        exercise(n, fn, dict(args=args, want=want))
                    except Exception as exc:
                        raise AssertionError(
                            (n, v["file"], i, str(args)[:105])
                        ) from exc
            versions[lang] += 1
            checks[lang] += counts[n]
    for lang in ("cpp", "java"):
        if versions[lang]:
            compare_native(lang, items, native_data, rows, options, versions[lang])
    assert sum(checks.values()) > 0
    if not options.only:
        assert len(counts) == 55 and sum(counts.values()) == 150223
    print(
        json.dumps(
            dict(
                inputs=counts,
                questions=len(rows),
                distinct=sum(counts.values()),
                versions=versions,
                checks=checks,
            )
        )
    )


def tokens(kind, x):
    if kind == "integer":
        return [str(x)]
    if kind == "string":
        assert x.isascii() and not any(c.isspace() for c in x)
        return ["_" + x]
    if kind in ("ListNode", "integer[]", "TreeNode"):
        return [str(len(x)), *("null" if v is None else str(v) for v in x)]
    if kind in ("list<string>", "string[]"):
        return [str(len(x)), *(tokens("string", s)[0] for s in x)]
    if kind in ("integer[][]", "character[][]"):
        assert all(len(row) == len(x[0]) for row in x)
        return [str(len(x)), str(len(x[0])), *(str(v) for row in x for v in row)]
    raise ValueError(kind)


def reader(kind, v, j):
    read = "in.nextToken()" if j else "read()"
    number = "Integer.parseInt(in.nextToken())" if j else "stoi(read())"
    string = read + (".substring(1)" if j else ".substr(1)")
    if kind == "integer":
        return f"int {v}={number};"
    if kind == "string":
        return ("String" if j else "string") + f" {v}={string};"
    size = "len" + v
    start = f"int {size}={number};"
    if kind in ("integer[][]", "character[][]"):
        t = "int" if kind == "integer[][]" else "char"
        w = "width" + v
        start += f"int {w}={number};"
        start += (
            f"{t}[][] {v}=new {t}[{size}][{w}];"
            if j
            else f"vector<vector<{t}>> {v}({size},vector<{t}>({w}));"
        )
        item = (
            number if t == "int" else ("in.nextToken().charAt(0)" if j else "read()[0]")
        )
        return (
            start + f"for(int i=0;i<{size};i++)for(int k=0;k<{w};k++){v}[i][k]={item};"
        )
    array = "data" + v if kind in ("TreeNode", "ListNode", "list<string>") else v
    t = ("String" if j else "string") if kind in ("string[]", "list<string>") else "int"
    if kind == "TreeNode":
        t = "Integer" if j else "optional<int>"
    start += f"{t}[] {array}=new {t}[{size}];" if j else f"vector<{t}> {array}({size});"
    start += f"for(int i=0;i<{size};i++)"
    if kind == "TreeNode":
        start += "{" + (
            'String token=in.nextToken();if(!token.equals("null"))'
            if j
            else 'string token=read();if(token!="null")'
        )
        start += (
            f"{array}[i]=" + ("Integer.parseInt(token);" if j else "stoi(token);") + "}"
        )
    else:
        start += f"{array}[i]=" + (number if t == "int" else string) + ";"
    if kind in ("ListNode", "TreeNode"):
        method = "treeOf" if kind == "TreeNode" else "listOf"
        start += ("var" if j else "auto") + f" {v}={method}({array});"
    elif kind == "list<string>":
        start += (
            f"List<String> {v}=new ArrayList<>(Arrays.asList({array}));"
            if j
            else f"auto &{v}={array};"
        )
    return start


def object_call(n, call, j):
    var = "var " if j else "auto "
    if n in (19, 206, 21, 24):
        code = var + "before=nodeOrder(a0);"
        if n == 21:
            code += (
                "before.addAll(nodeOrder(a1));"
                if j
                else "for(auto p:nodeOrder(a1))before.push_back(p);"
            )
        code += var + "head=" + call + ";" + var + "after=nodeOrder(head);"
        if n == 21:
            code += (
                "Set<ListNode> ids=Collections.newSetFromMap(new IdentityHashMap<>());ids.addAll(before);for(var p:after)ensure(ids.remove(p));"
                if j
                else "unordered_set<ListNode*> ids(before.begin(),before.end());for(auto p:after)ensure(ids.erase(p)==1);"
            )
            code += "ensure(after.size()==before.size());"
        else:
            code += "ensure(after.size()+" + str(int(n == 19)) + "==before.size());"
            pos = {
                19: "i+(i>=length-a1?1:0)",
                206: "length-1-i",
                24: "((i^1)<length?(i^1):i)",
            }[n]
            code += (
                "int length=(int)before.size();for(int i=0;i<after.size();i++){int k="
                + pos
                + ";"
            )
            code += (
                "ensure(after.get(i)==before.get(k));"
                if j
                else "ensure(after[i]==before[k]);"
            ) + "}"
        return code + "emit(listData(head));"
    if n in (114, 226):
        if j:
            code = """
            ArrayList<TreeNode> order=new ArrayList<>(),left=new ArrayList<>(),right=new ArrayList<>();
            Deque<TreeNode> stack=new ArrayDeque<>();
            if(a0!=null)stack.push(a0);
            while(!stack.isEmpty()){
                TreeNode x=stack.pop();order.add(x);left.add(x.left);right.add(x.right);
                if(x.right!=null)stack.push(x.right);if(x.left!=null)stack.push(x.left);
            }"""
            if n == 114:
                code += (
                    call
                    + ";var p=a0;for(var x:order){ensure(p==x&&p.left==null);p=p.right;}ensure(p==null);"
                )
            else:
                code += (
                    "ensure("
                    + call
                    + "==a0);for(int i=0;i<order.size();i++)ensure(order.get(i).left==right.get(i)&&order.get(i).right==left.get(i));"
                )
        else:
            code = """
            vector<TreeNode*> order,left,right,stack;
            if(a0)stack.push_back(a0);
            while(!stack.empty()){
                auto x=stack.back();stack.pop_back();order.push_back(x);left.push_back(x->left);right.push_back(x->right);
                if(x->right)stack.push_back(x->right);if(x->left)stack.push_back(x->left);
            }"""
            if n == 114:
                code += (
                    call
                    + ";auto p=a0;for(auto x:order){ensure(p==x&&!p->left);p=p->right;}ensure(!p);"
                )
            else:
                code += (
                    "ensure("
                    + call
                    + "==a0);for(int i=0;i<order.size();i++)ensure(order[i]->left==right[i]&&order[i]->right==left[i]);"
                )
        return code + "emit(treeData(a0));"
    if n in (105, 108):
        return "emit(treeData(" + call + "));"
    return (
        var
        + "before=treeData(a0);emit("
        + call
        + ");ensure("
        + ("before.equals(treeData(a0))" if j else "before==treeData(a0)")
        + ");"
    )


def body(n, api, size, j):
    if j:
        s = f'try(BufferedReader f=new BufferedReader(new FileReader("{n}.txt"))){{for(int tc=0;tc<{size};tc++){{StringTokenizer in=new StringTokenizer(f.readLine());Solution solution=new Solution();'
    else:
        s = f'ifstream f("{n}.txt");auto read=[&](){{string w;ensure(bool(f>>w));return w;}};for(int tc=0;tc<{size};tc++){{Solution solution;'
    names = []
    for i, param in enumerate(api["params"]):
        names.append("a" + str(i))
        s += reader(param["type"], names[-1], j)
    call = "solution." + api["name"].strip() + "(" + ",".join(names) + ")"
    if n in OBJECT:
        s += object_call(n, call, j)
    elif n in (48, 73):
        s += call + ";emit(a0);"
    elif n == 79:
        s += "var before=Arrays.deepToString(a0);" if j else "auto before=a0;"
        s += "emit(" + call + ");"
        s += (
            "ensure(before.equals(Arrays.deepToString(a0)));"
            if j
            else "ensure(before==a0);"
        )
    else:
        s += "emit(" + call + ");"
    if j:
        s += "ensure(!in.hasMoreTokens());}ensure(f.readLine()==null);}catch(IOException ex){throw new RuntimeException(ex);}"
    else:
        s += "}string extra;ensure(!(f>>extra));"
    return s


def compare_native(lang, items, db, rows, options, versions):
    tests = {}
    streams = {}
    for n, cases in rows.items():
        api = db[str(n)]["api"]
        kinds = [p["type"] for p in api["params"]]
        tests[n] = body(n, api, len(cases), lang == "java")
        streams[n] = "".join(
            " ".join(
                word
                for kind, x in zip(kinds, args, strict=True)
                for word in tokens(kind, x)
            )
            + "\n"
            for args, w in cases
        )

    def compare(units, raw):
        lines = iter(raw.splitlines())
        for n, name in units:
            for i, (args, want) in enumerate(rows[n]):
                got = json.loads(next(lines))
                assert native.valid(n, args, got, want), (
                    n,
                    name,
                    i,
                    str(args)[:120],
                    str(got)[:100],
                    str(want)[:100],
                )
        assert next(lines, None) is None

    assert (
        check_large.exercise(lang, items, options, tests, streams, compare) == versions
    )


if __name__ == "__main__":
    execute()
