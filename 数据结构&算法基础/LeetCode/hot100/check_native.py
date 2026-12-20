"""Compile and run self-contained C++17 and Java 21 tests. Only temporary files are built."""

from pathlib import Path
from hashlib import sha256
import argparse, collections, itertools, json, math, os, re, shutil, subprocess, tempfile, sys

BASE = Path(__file__).resolve().parent
SUFFIX = {"java": "Solution.java", "cpp": "solution.cpp"}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def compact(a):
    return json.dumps(a, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def brace(v):
    return "{" + ",".join(v) + "}"


def atom(typ, val, java):
    if val is None:
        return "null" if java else "nullopt"
    if typ == "character":
        return "'" + str(val).replace("\\", "\\\\").replace("'", "\\'") + "'"
    if typ == "integer" and val == -2147483648:
        return "Integer.MIN_VALUE" if java else "INT_MIN"
    if typ == "integer" and val > 2147483647:
        return "(int)" + str(val) + "L" if java else str(val) + "u"
    if typ == "double":
        return str(float(val))
    if typ == "ListNode":
        return "listOf(" + expr("integer[]", val, java) + ")"
    if typ == "TreeNode":
        return "treeOf(" + expr("integer?[]", val, java) + ")"
    if typ == "string":
        return ("" if java else "string(") + compact(val) + ("" if java else ")")
    return compact(val)


def nameof(typ, java, boxed=False):
    if typ.endswith("[]"):
        item = nameof(typ[:-2], java)
        return item + "[]" if java else "vector<" + item + ">"
    if typ.startswith("list<"):
        item = nameof(typ[5:-1], java, True)
        return ("List<" if java else "vector<") + item + ">"
    if typ == "ListNode" or typ == "TreeNode":
        return typ + ("" if java else "*")
    return {
        "integer": "Integer" if java and boxed else "int",
        "character": "char",
        "integer?": "Integer" if java else "optional<int>",
        "string": "String" if java else "string",
        "boolean": "boolean" if java else "bool",
        "double": "Double" if java and boxed else "double",
    }.get(typ, typ)


def expr(typ, val, java):
    if typ.startswith("list<") and not java:
        typ = typ[5:-1] + "[]"
    if typ.endswith("[]"):
        return (
            ("new " if java else "")
            + nameof(typ, java)
            + brace(expr(typ[:-2], x, java) for x in val)
        )
    if typ.startswith("list<"):
        subs = [expr(typ[5:-1], v, java) for v in val]
        if java:
            return (
                "new ArrayList<"
                + nameof(typ[5:-1], True, True)
                + ">(Arrays.asList("
                + ",".join(subs)
                + "))"
            )
        return nameof(typ, False) + brace(subs)
    return atom(typ, val, java)


def variable(key, right, java):
    return ("var " if java else "auto ") + key + "=" + right + ";"


def declare(params, args, java, prefix="a"):
    params = [
        p
        for p in params
        if "lang" not in p or p["lang"] in ("java" if java else "cpp",)
    ]
    assert len(params) == len(args), (params, args)
    keys = [prefix + str(i) for i in range(len(args))]
    code = []
    for key, p, v in zip(keys, params, args):
        typ = p["type"]
        code.append(nameof(typ, java) + " " + key + "=" + expr(typ, v, java) + ";")
    return code, keys


def design(n, api, args, java):
    names, values = args
    assert len(names) == len(values)
    cls = api["classname"]
    init, params = declare(api["constructor"]["params"], values[0], java)
    if java:
        init.append(cls + " obj=new " + cls + "(" + ",".join(params) + ");")
    else:
        init.append(cls + " obj" + brace(params) + ";")
    actions = {m["name"]: m for m in api["methods"]}
    for name, args in zip(names[1:], values[1:]):
        method = actions[name]
        setup, params = declare(method.get("params", []), args, java, "v")
        call = "obj." + name + "(" + ",".join(params) + ")"
        run = (
            call + ";emitNull();"
            if method["return"]["type"] == "void"
            else "emit(" + call + ");"
        )
        init.append("{" + "".join(setup) + run + "}")
    return "\n".join(init)


def render_case(n, api, args, java):
    if "classname" in api:
        return design(n, api, args, java)
    prefix = "new " if java else ""
    call = prefix + "Solution()."

    def decl(k, v):
        return variable(k, v, java)

    def val(typ, v):
        return expr(typ, v, java)

    def emit(v):
        return "emit(" + v + ");"

    if n in (141, 142):
        pt = "." if java else "->"
        s = decl("p", val("ListNode", args[0])) + decl(
            "target", "advanceNode(p," + str(args[1]) + ")"
        )
        if args[0]:
            s += "advanceNode(p," + str(len(args[0]) - 1) + ")" + pt + "next=target;"
        if n == 141:
            return s + emit(call + "hasCycle(p)")
        return s + emit("(" + call + "detectCycle(p)==target?" + str(args[1]) + ":-2)")
    if n == 160:
        _, a, b, i, j = args
        s = decl("target", val("ListNode", a[i:]))
        s += decl("x", "listOf(" + val("integer[]", a[:i]) + ",target)") + decl(
            "y", "listOf(" + val("integer[]", b[:j]) + ",target)"
        )
        return s + emit(call + "getIntersectionNode(x,y)==target")

    if n == 236:
        return (
            decl("p", val("TreeNode", args[0]))
            + decl(
                "found",
                call
                + "lowestCommonAncestor(p,lookupNode(p,"
                + str(args[1])
                + "),lookupNode(p,"
                + str(args[2])
                + "))",
            )
            + "ensure(found!= "
            + ("null" if java else "nullptr")
            + ");"
            + "ensure(found==lookupNode(p,found"
            + (".val" if java else "->val")
            + "));"
            + emit("found" + (".val" if java else "->val"))
        )
    if n == 138:
        return copy_random_case(args, java)
    init, params = declare(api["params"], args, java)
    target = call + api["name"].strip() + "(" + ",".join(params) + ")"
    kind = api.get("return", {}).get("type")
    # Some questions require rewiring the exact input nodes, not copying values.
    if n in (19, 24, 25, 206):
        order = list(range(len(args[0])))
        if n == 19:
            del order[-args[1]]
        elif n == 206:
            order.reverse()
        else:
            step = 2 if n == 24 else args[1]
            for i in range(0, len(order) - step + 1, step):
                order[i : i + step] = order[i : i + step][::-1]
        init.append(decl("before", "nodeOrder(a0)"))
        init.append(decl("head", target))
        init.append(decl("after", "nodeOrder(head)"))
        init.append(f"ensure(after.size()=={len(order)});")

        def at(obj, i):
            return f"{obj}.get({i})" if java else f"{obj}[{i}]"

        for i, idx in enumerate(order):
            init.append("ensure(" + at("before", idx) + "==" + at("after", i) + ");")
        target = "listData(head)"
    elif n in (21, 23, 148):
        init.append(
            "Set<ListNode> before=Collections.newSetFromMap(new IdentityHashMap<>());"
            if java
            else "unordered_set<ListNode*> before;"
        )
        for key in (["a0", "a1"] if n == 21 else ["p"] if n == 23 else ["a0"]):
            if n == 23:
                init.append("for(ListNode p:a0){" if java else "for(auto p:a0){")
            init.append(
                f"before.addAll(nodeOrder({key}));"
                if java
                else f"for(auto nd:nodeOrder({key}))before.insert(nd);"
            )
            if n == 23:
                init.append("}")
        init.append(decl("head", target))
        init.append(
            "for(ListNode nd:nodeOrder(head))ensure(before.remove(nd));ensure(before.isEmpty());"
            if java
            else "for(auto nd:nodeOrder(head))ensure(before.erase(nd)==1);ensure(before.empty());"
        )
        target = "listData(head)"
    elif n == 234:
        init.extend(
            [
                decl("nodes", "nodeOrder(a0)"),
                decl("values", "listData(a0)"),
                decl("ans", target),
                (
                    "ensure(nodes.equals(nodeOrder(a0)) && values.equals(listData(a0)));"
                    if java
                    else "ensure(nodes==nodeOrder(a0) && values==listData(a0));"
                ),
            ]
        )
        target = "ans"
    elif n in (79, 287):
        init.extend(
            [
                decl("original", val(api["params"][0]["type"], args[0])),
                decl("ans", target),
            ]
        )
        check = (
            (
                "Arrays.deepEquals(original,a0)"
                if n == 79
                else "Arrays.equals(original,a0)"
            )
            if java
            else "original==a0"
        )
        init.append(f"ensure({check});")
        target = "ans"
    elif n in (94, 98, 101, 102, 104, 124, 199, 230, 437, 543):
        init.extend(
            [
                decl("before", "treeData(a0)"),
                decl("ans", target),
                (
                    "ensure(before.equals(treeData(a0)));"
                    if java
                    else "ensure(before==treeData(a0));"
                ),
            ]
        )
        target = "ans"
    elif kind == "void":
        init.append(target + ";")
        target = "treeData(a0)" if n == 114 else "a0"
    elif kind == "TreeNode":
        target = "treeData(" + target + ")"
    elif kind == "ListNode":
        target = "listData(" + target + ")"
    init.append(emit(target))
    return "\n".join(init)


def copy_random_case(args, java):
    dot = "." if java else "->"
    null = "null" if java else "nullptr"
    kind = "Node" if java else "Node*"
    solve = ("new " if java else "") + "Solution()."
    if args:
        size = len(args[0])
        s = [
            (
                f"Node[] a=new Node[{size}],b=new Node[{size}];"
                if java
                else f"vector<Node*> a({size}),b({size});"
            )
        ]

        def ref(key, i):
            return null if i is None or i >= size else f"{key}[{i}]"

        for i, (v, r) in enumerate(args[0]):
            s.append(f"a[{i}]=new Node({v});")
        for i, (_, r) in enumerate(args[0]):
            s.append(f"a[{i}]{dot}next={ref('a',i+1)};a[{i}]{dot}random={ref('a',r)};")
        s.append(f"{kind} p={solve}copyRandomList({ref('a',0)});")
        s.append(("boolean" if java else "bool") + " ok=true;")
        s.append(
            f"for(int i=0;i<{size};i++){{if(p=={null}){{ok=false;break;}}for({kind} x:a)if(x==p)ok=false;b[i]=p;p=p{dot}next;}}"
        )
        s.append(f"ok=ok&&p=={null};")
        for i, (v, r) in enumerate(args[0]):
            s.append(
                f"ok=ok&&b[{i}]{dot}val=={v}&&b[{i}]{dot}random=={ref('b',r)}&&a[{i}]{dot}val=={v}&&a[{i}]{dot}next=={ref('a',i+1)}&&a[{i}]{dot}random=={ref('a',r)};"
            )
        return "".join(s) + "emit(ok);"


def valid(n, args, got, want):
    if n == 108:
        # Any balanced BST with this inorder sequence is valid, even if
        # a different median was used for an even-length interval.
        if not isinstance(got, list):
            return False
        if not args[0]:
            return not got
        if not got or got[0] is None:
            return False
        if any(type(x) is not int for x in got if x is not None):
            return False
        if sorted(x for x in got if x is not None) != args[0]:
            return False
        holes = collections.deque([(-1, -math.inf, math.inf)])
        children = []
        for x in got:
            if not holes:
                return False
            parent, lo, hi = holes.popleft()
            if x is None:
                continue
            if not lo < x < hi:
                return False
            pos = len(children)
            if parent >= 0:
                children[parent].append(pos)
            children.append([])
            holes.extend([(pos, lo, x), (pos, x, hi)])
        heights = [0] * len(children)
        for i in reversed(range(len(children))):
            left, right = ([heights[x] for x in children[i]] + [0, 0])[:2]
            if abs(left - right) > 1:
                return False
            heights[i] = 1 + max(left, right)
        return True

    if n == 1:
        return (
            isinstance(got, list)
            and len(got) == 2
            and all(type(i) == int and 0 <= i < len(args[0]) for i in got)
            and got[0] != got[1]
            and sum(args[0][j] for j in got) == args[1]
        )
    if n == 5:
        return len(got) == len(want) and got == got[::-1] and got in args[0]
    if n in (15, 39, 49, 78):
        return sorted(sorted(row) for row in got) == sorted(sorted(row) for row in want)
    if n in (17, 22, 46, 51, 131):
        return sorted(got, key=repr) == sorted(want, key=repr)
    if n == 347:
        counts = collections.Counter(args[0])
        return (
            len(set(got)) == len(got) == args[1]
            and all(x in counts for x in got)
            and sorted(counts[x] for x in got)
            == sorted(counts.values(), reverse=True)[: args[1]][::-1]
        )

    def match(a, b):
        if isinstance(b, float):
            return isinstance(a, (float, int)) and math.isclose(
                a, b, rel_tol=1e-6, abs_tol=1e-5
            )
        if isinstance(b, list):
            return (
                isinstance(a, list)
                and len(a) == len(b)
                and all(match(x, y) for x, y in zip(a, b))
            )
        return a == b

    return match(got, want)


def compile_group(numbers, data, lang, work, sources=None):
    java = lang == "java"
    tmp = Path(work)
    batches = []
    items = []
    calls = []
    for n in numbers:
        detail = data[str(n)]
        source = sources[n] if sources is not None else BASE / str(n) / SUFFIX[lang]
        raw = source.read_text()
        if java:
            raw = re.sub(r"(?m)^(?:public )?(?:final )?class ", "static class ", raw)
            raw = re.sub(r"(?m)^import .*;\s*", "", raw)
        prefix = "P" + str(n)
        block = [("static class " if java else "namespace ") + prefix + " {", raw]
        for i, row in enumerate(detail["cases"]):
            name = "test_" + str(i)
            args = row["args"]
            statements = render_case(n, detail["api"], args, java)
            block.append("static void " + name + "(){\n" + statements + "\n}")
            calls.append(prefix + ("." if java else "::") + name + "();")
            size = len(args[0]) - 1 if detail["api"].get("classname") else 1
            items.append((n, i, row, size))
        block.append("}")
        batches.extend(block)
    if java:
        code = (
            (BASE / "NativeRuntime.java").read_text()
            + "\nclass Runner extends NativeRuntime {\n"
            + "\n".join(batches)
            + "\npublic static void main(String[] input){\n"
            + "\n".join(calls)
            + "\n}\n}\n"
        )
        (tmp / "Runner.java").write_text(code)
        command = ["javac", "-encoding", "UTF-8", "-g:none", "-d", ".", "Runner.java"]
        run = ["java", "-Xmx768m", "-Xss8m", "-cp", ".", "Runner"]
    else:
        code = (
            (BASE / "native_runtime.hpp").read_text()
            + "\n"
            + "\n".join(batches)
            + "\nint main(){\n"
            + "\n".join(calls)
            + "\n}\n"
        )
        (tmp / "runner.cpp").write_text(code)
        command = [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O0",
            "-Werror=return-type",
            "runner.cpp",
            "-o",
            "runner",
        ]
        run = [str(tmp / "runner")]
    proc = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=work,
        timeout=420,
    )
    if proc.returncode:
        raise RuntimeError(
            lang + " compile " + str(numbers) + "\n" + proc.stdout[:3200]
        )
    proc = subprocess.run(
        run,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=work,
        timeout=130,
    )
    if proc.returncode:
        raise RuntimeError(
            lang
            + " runtime "
            + str(numbers)
            + str(proc.returncode)
            + "\n"
            + proc.stderr[:1300]
        )
    outputs = iter(proc.stdout.splitlines())
    errors = []
    for n, i, row, k in items:
        try:
            stream = [json.loads(next(outputs)) for _ in range(k)]
            got = stream if data[str(n)]["api"].get("classname") else stream[0]
        except Exception as exc:
            raise RuntimeError(f"{n} {lang} {i} unreadable output") from exc
        try:
            ok = valid(n, row["args"], got, row["want"])
        except (TypeError, IndexError, AttributeError, ValueError, KeyError):
            ok = False
        if not ok and n not in errors:
            print(
                "MISMATCH",
                n,
                lang,
                i,
                repr(row["args"])[:180],
                "got",
                repr(got)[:180],
                "expected",
                repr(row["want"])[:180],
                flush=True,
            )
            errors.append(n)
    if next(outputs, None) != None:
        raise RuntimeError("Unexpected extra output")
    if errors:
        raise AssertionError(errors)
    print(lang, "passed", len(numbers), "problems", len(items), "cases", flush=True)


def verify_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lang", choices=("cpp", "java", "both"), default="both")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()
    data = json.loads((BASE / "native_cases.json").read_text())
    book = json.loads((BASE / "index.json").read_text())
    index = {q["number"]: q["entries"] for q in book["questions"]}
    assert set(index) == set(map(int, data)) and len(index) == 100
    existing = sorted(
        int(p.parent.name)
        for p in BASE.glob("*/solution.cpp")
        if p.parent.name.isdigit()
    )
    assert set(existing) == set(index)
    selected = sorted(set(args.only)) if args.only else existing
    assert selected and set(selected) <= set(existing) and args.batch_size > 0
    out = args.output
    matches = json.loads(out.read_text()) if out and out.exists() and args.only else {}
    languages = list(SUFFIX) if args.lang == "both" else [args.lang]
    errors = []
    for start in range(0, len(selected), args.batch_size):
        group = selected[start : start + args.batch_size]
        for language in languages:
            try:
                digests = {n: digest(BASE / str(n) / SUFFIX[language]) for n in group}
                with tempfile.TemporaryDirectory(prefix="lc_native_") as work:
                    compile_group(group, data, language, work)
                for n in group:
                    key = str(n)
                    rows = data[key]["cases"]
                    assert digest(BASE / key / SUFFIX[language]) == digests[n]
                    report = matches.setdefault(key, {})
                    checksum = sha256(compact(data[key]).encode()).hexdigest()
                    (expected,) = [
                        v
                        for v in index[n]
                        if v["file"] == SUFFIX[language] and v["language"] == language
                    ]
                    assert (
                        expected["source_sha256"] == digests[n]
                        and expected["cases_sha256"] == checksum
                    )
                    assert expected["public"] == sum(
                        r["public"] for r in rows
                    ) and expected["extra"] == sum(not r["public"] for r in rows)
                    if checksum != report.get("cases_sha256"):
                        report.clear()
                    report.update(
                        public=sum(row["public"] for row in rows),
                        extra=sum(not row["public"] for row in rows),
                        cases_sha256=checksum,
                    )
                    report[language] = digests[n]
            except Exception as e:
                if not args.keep_going:
                    raise
                errors.append((group, language))
                print(str(e)[:3000], flush=True)
    if errors:
        raise RuntimeError(str(errors))
    print("Validated", len(selected), "questions", languages, flush=True)
    if out:
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(matches, indent=2) + "\n")
        os.replace(temp, out)


if __name__ == "__main__":
    verify_main()
