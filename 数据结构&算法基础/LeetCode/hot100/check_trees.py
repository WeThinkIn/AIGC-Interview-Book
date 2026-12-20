"""Check tree problems by enumerating small shapes and paths independently.

This is local. Each language receives the same inputs. Node numbers represent
construction order, not a complete binary-tree array. The last slot is null.
"""

import argparse
import collections
import functools
import itertools
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

import check_native as native
from check_python import hot

BASE = Path(__file__).resolve().parent
NUMBERS = (124, 230, 236, 437, 543)


@functools.cache
def shapes(size):
    if not size:
        return (None,)
    return tuple(
        (left, right)
        for k in range(size)
        for left in shapes(k)
        for right in shapes(size - k - 1)
    )


def paths(tree, size):
    """Build the tree and explicit root-to-vertex routes."""
    kids, routes = [], []

    def visit(sub, before):
        if sub is None:
            return size
        i = len(kids)
        routes.append(before + [i])
        kids.append(None)
        kids[i] = (visit(sub[0], routes[i]), visit(sub[1], routes[i]))
        return i

    assert visit(tree, []) == 0 and len(kids) == size
    return kids, routes


def fixtures(only):
    assert [len(shapes(n)) for n in range(1, 8)] == [1, 2, 5, 14, 42, 132, 429]
    for size in range(1, 8):
        ids = tuple((i * 7 + 4) % 13 - 6 for i in range(size))
        for k, shape in enumerate(shapes(size)):
            kids, routes = paths(shape, size)
            if 230 in only:
                # Every shape is a BST once its in-order positions are assigned
                # strictly increasing labels. Avoid using the rank as the label.
                keys = tuple(i * 997 for i in range(size))
                order = []

                def inorder(node):
                    if node == size:
                        return
                    inorder(kids[node][0])
                    order.append(node)
                    inorder(kids[node][1])

                inorder(0)
                labels = [None] * size
                for i, key in zip(order, keys, strict=True):
                    labels[i] = key
                for rank, value in enumerate(keys, 1):
                    yield 230, kids, tuple(labels), rank, 0, value
                if only == {230}:
                    continue
            all_paths = []
            for i, a in enumerate(routes):
                for j in range(i, size):
                    b = routes[j]
                    # The last common element of two complete routes is the LCA.
                    fork = 0
                    while fork < min(len(a), len(b)) and a[fork] == b[fork]:
                        fork += 1
                    common = a[fork - 1]
                    path = a[fork:][::-1] + [common] + b[fork:]
                    all_paths.append(path)
                    if i != j and 236 in only:
                        yield 236, kids, ids, i, j, common
                        yield 236, kids, ids, j, i, common
            if 543 in only:
                yield 543, kids, ids, 0, 0, max(map(len, all_paths)) - 1
            if not (only & {124, 437}):
                continue
            # Through size 5 check every assignment from three values. Include
            # negative, mixed and maximal sums on the two larger sizes.
            weights = (
                itertools.product((-2, 0, 3), repeat=size)
                if size <= 5
                else [
                    (-1000,) * size,
                    (1000,) * size,
                    ids,
                    tuple((-3, 0, 3)[(i + k) % 3] for i in range(size)),
                ]
            )
            descending = [path[p:] for path in routes for p in range(len(path))]
            for vals in weights:
                if 124 in only:
                    best = max(sum(vals[x] for x in path) for path in all_paths)
                    yield 124, kids, vals, 0, 0, best
                if 437 in only:
                    sums = collections.Counter(
                        sum(vals[x] for x in path) for path in descending
                    )
                    for target in (-2, 0, 3):
                        yield 437, kids, vals, target, 0, sums[target]


def python_suite(cases, sources):
    funcs = collections.defaultdict(list)
    for n, path in sources:
        module = runpy.run_path(str(path), init_globals=dict(TreeNode=hot.TreeNode))
        funcs[n].append((path, module["Solution"]))
    count = 0
    for n, kids, vals, a, b, want in cases:
        nodes = [hot.TreeNode(v) for v in vals] + [None]
        for node, (l, r) in zip(nodes[:-1], kids, strict=True):
            node.left, node.right = nodes[l], nodes[r]
        for path, cls in funcs[n]:
            s = cls()
            if n == 236:
                assert (
                    s.lowestCommonAncestor(nodes[0], nodes[a], nodes[b]) is nodes[want]
                ), (path, kids, a, b)
            elif n == 124:
                assert s.maxPathSum(nodes[0]) == want, (path, kids, vals)
            elif n == 230:
                assert s.kthSmallest(nodes[0], a) == want, (path, kids, vals, a)
            elif n == 437:
                assert s.pathSum(nodes[0], a) == want, (path, kids, vals, a)
            else:
                assert s.diameterOfBinaryTree(nodes[0]) == want, (path, kids)
            for i, (l, r) in enumerate(kids):
                node = nodes[i]
                assert (
                    node.val == vals[i]
                    and node.left is nodes[l]
                    and node.right is nodes[r]
                ), path
            count += 1
    return count


CPP_MAIN = r"""
int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int id,m,a,b,expected;
    long long checks=0;
    while(cin >> id >> m >> a >> b >> expected){
        vector<int> val(m), l(m), r(m);
        vector<TreeNode> arena(m);
        vector<TreeNode*> nodes(m+1);
        for(int i=0;i<m;++i) nodes[i]=&arena[i];
        for(int i=0;i<m;++i){
            cin>>val[i]>>l[i]>>r[i];
            nodes[i]->val=val[i];
            nodes[i]->left=nodes[l[i]];
            nodes[i]->right=nodes[r[i]];
        }
        CALLS
    }
    cout << checks << endl;
}
"""

JAVA_MAIN = r"""
static StreamTokenizer in = new StreamTokenizer(new BufferedReader(new InputStreamReader(System.in)));
static int get() throws IOException {
    if(in.nextToken()!=StreamTokenizer.TT_NUMBER) throw new EOFException();
    return (int)in.nval;
}
public static void main(String[] argv) throws IOException{
    long checks=0;
    while(in.nextToken()!=StreamTokenizer.TT_EOF){
        int id=(int)in.nval, m=get(), a=get(), b=get(), expected=get();
        int[] val=new int[m], l=new int[m], r=new int[m];
        TreeNode[] nodes=new TreeNode[m+1];
        for(int i=0;i<m;++i) nodes[i]=new TreeNode(0);
        for(int i=0;i<m;++i){
            val[i]=get();l[i]=get();r[i]=get();
            nodes[i].val=val[i];
            nodes[i].left=nodes[l[i]];
            nodes[i].right=nodes[r[i]];
        }
        CALLS
    }
    System.out.println(checks);
}
"""


def native_suite(stream, sources, lang, expected, sanitize):
    java = lang == "java"
    parts = [
        (BASE / ("NativeRuntime.java" if java else "native_runtime.hpp")).read_text()
    ]
    if java:
        parts.append("class ShapeTest extends NativeRuntime {")
    calls = []
    verify = """for (int i=0;i<m;i++)
        ensure(nodes[i]->val==val[i] && nodes[i]->left==nodes[l[i]] && nodes[i]->right==nodes[r[i]]);"""
    if java:
        verify = verify.replace("->", ".")
    for index, (n, path) in enumerate(sources):
        name = f"Q{n}v{index}"
        body = path.read_text()
        if java:
            body = re.sub(r"(?m)^import .*;\s*", "", body)
            body = re.sub(r"(?m)^(?:public )?(?:final )?class ", "static class ", body)
        parts.extend(
            [("static class " if java else "namespace ") + name + "{", body, "}"]
        )
        test = {
            230: "kthSmallest(nodes[0],a)==expected",
            236: "lowestCommonAncestor(nodes[0],nodes[a],nodes[b])==nodes[expected]",
            124: "maxPathSum(nodes[0])==expected",
            437: "pathSum(nodes[0],a)==expected",
            543: "diameterOfBinaryTree(nodes[0])==expected",
        }[n]
        start = f"new {name}.Solution()" if java else f"{name}::Solution()"
        calls.append(f"if(id=={n}){{ensure({start}.{test});{verify}++checks;}}")
    main = JAVA_MAIN + "}" if java else CPP_MAIN
    parts.append(main.replace("CALLS", "\n".join(calls)))
    with tempfile.TemporaryDirectory(prefix="hot_shape_") as d:
        file = "ShapeTest.java" if java else "shape.cpp"
        (Path(d) / file).write_text("\n".join(parts))
        if java:
            build = ["javac", "-encoding", "UTF-8", file]
            run = ["java", "-Xmx512m", "-cp", ".", "ShapeTest"]
        else:
            build = [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O1",
                file,
                "-o",
                "shape",
            ]
            if sanitize:
                build += ["-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
            run = ["./shape"]
        subprocess.run(build, cwd=d, check=True, timeout=300)
        p = subprocess.run(
            run,
            cwd=d,
            input=stream,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=210,
        )
        assert int(p.stdout.strip()) == expected, (p.stdout, expected)
        return expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lang", choices=("python3", "cpp", "java", "all"), default="all"
    )
    parser.add_argument("--only", nargs="+", type=int, choices=NUMBERS)
    parser.add_argument("--ubsan", action="store_true")
    a = parser.parse_args()
    assert __debug__, "Run without -O"
    ids = set(a.only or NUMBERS)
    sources = collections.defaultdict(list)
    for q in json.loads((BASE / "index.json").read_text())["questions"]:
        n = q["number"]
        if n not in ids:
            continue
        for entry in q["entries"]:
            lang = entry["language"]
            if a.lang not in ("all", lang):
                continue
            path = BASE / str(n) / entry["file"]
            assert (
                path.parent == BASE / str(n)
                and not path.is_symlink()
                and native.digest(path) == entry["source_sha256"]
            )
            sources[lang].append((n, path))
    data = list(fixtures(ids))
    sizes = collections.Counter(row[0] for row in data)
    assert set(sizes) == ids and sources
    stream = None
    results = {}
    for lang, group in sources.items():
        assert {n for n, _ in group} == ids
        total = sum(sizes[n] for n, path in group)
        if lang == "python3":
            results[lang] = python_suite(data, group)
        else:
            if stream is None:
                stream = "".join(
                    " ".join(
                        map(
                            str,
                            [
                                n,
                                len(v),
                                a,
                                b,
                                want,
                                *itertools.chain.from_iterable(
                                    (val, l, r)
                                    for val, (l, r) in zip(v, kids, strict=True)
                                ),
                            ],
                        )
                    )
                    + "\n"
                    for n, kids, v, a, b, want in data
                )
            results[lang] = native_suite(stream, group, lang, total, a.ubsan)
        assert results[lang] == total
    print(
        json.dumps(
            dict(
                shapes=sum(len(shapes(n)) for n in range(1, 8)),
                inputs=sizes,
                checks=results,
            )
        )
    )


if __name__ == "__main__":
    main()
