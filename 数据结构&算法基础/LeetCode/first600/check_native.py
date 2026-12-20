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
    if typ == "NestedInteger":
        if isinstance(val, int):
            return ("new " if java else "") + "NestedInteger(" + str(val) + ")"
        return "nestedOf(" + expr("list<NestedInteger>", val, java) + ")"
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
    if typ.startswith("list<") and not java and typ != "list<NestedInteger>":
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

    if n in (157, 158):
        start = "fileData=" + val("string", args[0]) + ";fileIndex=0;"
        if java:
            return (
                start
                + "Solution obj=new Solution();List<String> ans=new ArrayList<>();for(int k:"
                + val("integer[]", args[1])
                + "){char[] buf=new char[k];int len=obj.read(buf,k);ans.add(new String(buf,0,len));}emit(ans);"
            )
        return (
            start
            + "Solution obj;vector<string> ans;for(int k:"
            + val("integer[]", args[1])
            + '){vector<char> buf(k);int len=obj.read(buf.data(),k);if(len<0||len>k)throw runtime_error("bad read");ans.emplace_back(buf.data(),len);}emit(ans);'
        )
    if n == 271:
        return decl("a", val("list<string>" if java else "string[]", args[0])) + emit(
            prefix + "Codec().decode(" + prefix + "Codec().encode(a))"
        )
    if n == 277:
        return (
            "relations="
            + val("integer[][]", args[0])
            + ";"
            + emit(call + "findCelebrity(" + str(len(args[0])) + ")")
        )
    if n == 285:
        return (
            decl("p", val("TreeNode", args[0]))
            + decl(
                "result",
                call + "inorderSuccessor(p,lookupNode(p," + str(args[1]) + "))",
            )
            + (
                "emit(result==null?null:result.val);"
                if java
                else "if(result)emit(result->val);else emitNull();"
            )
        )
    if n in (426, 510, 428, 431, 489):
        return member_custom(n, args, java)
    if java and n in (422, 444, 469, 527, 582):
        variants = {
            422: ["list<string>"],
            444: ["integer[]", "list<list<integer>>"],
            469: ["list<list<integer>>"],
            527: ["list<string>"],
            582: ["list<integer>", "list<integer>", "integer"],
        }
        return emit(
            call
            + api["name"]
            + "("
            + ",".join(val(t, v) for t, v in zip(variants[n], args, strict=True))
            + ")"
        )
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
    if n in (235, 236):
        return decl("p", val("TreeNode", args[0])) + emit(
            call
            + "lowestCommonAncestor(p,lookupNode(p,"
            + str(args[1])
            + "),lookupNode(p,"
            + str(args[2])
            + "))"
            + (".val" if java else "->val")
        )
    if n == 237:
        return (
            decl("p", val("ListNode", args[0]))
            + call
            + "deleteNode(advanceNode(p,"
            + str(args[0].index(args[1]))
            + "));"
            + emit("listData(p)")
        )
    if n in (297, 449):
        return decl("p", val("TreeNode", args[0])) + emit(
            "treeData("
            + prefix
            + "Codec().deserialize("
            + prefix
            + "Codec().serialize(p)))"
        )
    if n == 535:
        return (
            decl("url", val("string", args[0]))
            + ("Codec obj=new Codec();" if java else "Solution obj;")
            + emit("obj.decode(obj.encode(url))")
        )
    if n in (278, 374):
        return (
            "fixtureTarget="
            + str(args[1])
            + ";"
            + emit(call + api["name"] + "(" + str(args[0]) + ")")
        )
    if n == 470:
        return (
            (
                "Solution obj=new Solution();int[] values=new int["
                if java
                else "Solution obj;vector<int> values("
            )
            + str(args[0])
            + ("];" if java else ");")
            + "for(int i=0;i<"
            + str(args[0])
            + ";i++)values[i]=obj.rand10();emit(values);"
        )
    if n == 341:
        return (
            decl("data", val("list<NestedInteger>", args[0]))
            + (
                "NestedIterator it=new NestedIterator(data);List<Integer> out=new ArrayList<>();while(it.hasNext())out.add(it.next());"
                if java
                else "NestedIterator it(data);vector<int> out;while(it.hasNext())out.push_back(it.next());"
            )
            + emit("out")
        )
    if n == 284:
        return (
            decl("data", val("list<integer>", args[1][0][0]))
            + (
                "PeekingIterator it=new PeekingIterator(data.iterator());"
                if java
                else "PeekingIterator it(data);"
            )
            + "".join(emit("it." + k + "()") for k in args[0][1:])
        )
    if n in (116, 117, 133, 138, 427, 429, 430, 558, 559, 589, 590):
        return custom(n, api, args, java)
    init, params = declare(api["params"], args, java)
    target = call + api["name"].strip() + "(" + ",".join(params) + ")"
    kind = api.get("return", {}).get("type")
    if kind == "void":
        init.append(target + ";")
        target = (
            "treeData(a0)" if n in (99, 114) else "listData(a0)" if n == 143 else "a0"
        )
    elif n in (26, 27, 80, 443):
        init.append("int len=" + target + ";")
        init.append(
            "if(len<0||len>"
            + ("a0.length" if java else "a0.size()")
            + ")"
            + (
                "throw new AssertionError();"
                if java
                else 'throw runtime_error("length");'
            )
        )
        target = (
            "Arrays.copyOf(a0,len)"
            if java
            else "decltype(a0)(a0.begin(),a0.begin()+len)"
        )
    elif kind == "TreeNode":
        target = "treeData(" + target + ")"
    elif kind == "ListNode":
        target = "listData(" + target + ")"
    init.append(emit(target))
    return "\n".join(init)


def member_custom(n, args, java):
    prefix = "new " if java else ""
    kind = "Node" if java else "Node*"
    null = "null" if java else "nullptr"
    dot = "." if java else "->"
    error = (
        "throw new AssertionError();"
        if java
        else 'throw runtime_error("unexpected output structure");'
    )
    if n == 489:
        grid, r, c = args
        total = sum(map(sum, grid))
        return (
            ("Robot robot=new Robot(" if java else "Robot robot(")
            + expr("integer[][]", grid, java)
            + f",{r},{c});"
            + prefix
            + f"Solution().cleanRoom(robot);emit(robot.cleaned({total}));"
        )
    a = args[0]
    code = [f"Node[] a=new Node[{len(a)}];" if java else f"vector<Node*> a({len(a)});"]
    for i, v in enumerate(a):
        if v is not None:
            code.append(f"a[{i}]=new Node({v});")
    root = "a[0]" if a else null
    q = collections.deque([0] if a else [])
    if n in (426, 510):
        k = 1
        while q:
            p = q.popleft()
            for field in ("left", "right"):
                if k < len(a) and a[k] is not None:
                    code.append(f"a[{p}]{dot}{field}=a[{k}];a[{k}]{dot}parent=a[{p}];")
                    q.append(k)
                k += 1
        order = sorted((v, i) for i, v in enumerate(a) if v is not None)
        if n == 510:
            i = a.index(args[1])
            j = order.index((args[1], i)) + 1
            expect = f"a[{order[j][1]}]" if j < len(order) else null
            code.append(
                f"{kind} got={prefix}Solution().inorderSuccessor(a[{i}]);if(got!={expect}){error}"
            )
            code.append(
                "emit(got==null?null:got.val);"
                if java
                else "if(got)emit(got->val);else emitNull();"
            )
        else:
            code.append(f"{kind} p={prefix}Solution().treeToDoublyList({root});")
            code.append(
                "List<Integer> out=new ArrayList<>();" if java else "vector<int> out;"
            )
            for j, (v, i) in enumerate(order):
                before = order[j - 1][1]
                after = order[(j + 1) % len(order)][1]
                code.append(
                    f"if(p!=a[{i}]||p{dot}left!=a[{before}]||p{dot}right!=a[{after}]){error}"
                )
                code.append(
                    "out."
                    + ("add" if java else "push_back")
                    + f"(p{dot}val);p=p{dot}right;"
                )
            if not a:
                code.append("if(p!=" + null + ")" + error)
            code.append("emit(out);")
    else:
        i = 1
        while i < len(a):
            assert a[i] is None
            p = q.popleft()
            i += 1
            while i < len(a) and a[i] is not None:
                code.append(
                    f"a[{p}]{dot}children."
                    + ("add" if java else "push_back")
                    + f"(a[{i}]);"
                )
                q.append(i)
                i += 1
        enc, dec = ("serialize", "deserialize") if n == 428 else ("encode", "decode")
        code.append(
            f"{kind} restored={prefix}Codec().{dec}({prefix}Codec().{enc}({root}));"
        )
        if java:
            code.append("""
            List<Integer> vals=new ArrayList<>();
            Deque<Node> q=new ArrayDeque<>();
            if(restored!=null){q.add(restored);vals.add(restored.val);}
            while(!q.isEmpty()){
                Node p=q.remove();vals.add(null);
                if(p.children!=null)for(Node child:p.children){q.add(child);vals.add(child.val);}
                if(vals.size()>10000)throw new AssertionError();
            }
            while(!vals.isEmpty()&&vals.get(vals.size()-1)==null)vals.remove(vals.size()-1);
            emit(vals);""")
        else:
            code.append("""
            vector<optional<int>> vals;queue<Node*> q;
            if(restored){q.push(restored);vals.push_back(restored->val);}
            while(!q.empty()){
                auto p=q.front();q.pop();vals.push_back(nullopt);
                for(auto child:p->children){q.push(child);vals.push_back(child->val);}
                if(vals.size()>10000)throw runtime_error("cycle");
            }
            while(!vals.empty()&&!vals.back())vals.pop_back();
            emit(vals);""")
    return "".join(code)


def custom(n, api, args, java):
    dot = "." if java else "->"
    null = "null" if java else "nullptr"
    kind = "Node" if java else "Node*"
    solve = ("new " if java else "") + "Solution()."
    if n in (116, 117):
        a = args[0]
        if not a:
            return "emit(" + solve + "connect(" + null + ")==" + null + ");"
        levels = [[0]]
        i = 1
        s = [f"Node[] a=new Node[{len(a)}];" if java else f"vector<Node*> a({len(a)});"]
        for j, x in enumerate(a):
            if x is not None:
                s.append(f"a[{j}]=new Node({x});")
        while i < len(a):
            nxt = []
            for p in levels[-1]:
                for field in ("left", "right"):
                    if i < len(a) and a[i] is not None:
                        nxt.append(i)
                        s.append(f"a[{p}]{dot}{field}=a[{i}];")
                    i += 1
            if not nxt:
                break
            levels.append(nxt)
        s.append(
            ("boolean" if java else "bool") + " ok=" + solve + "connect(a[0])==a[0];"
        )
        for level in levels:
            for idx, x in enumerate(level):
                ref = f"a[{level[idx+1]}]" if idx + 1 < len(level) else null
                s.append(f"ok=ok&&a[{x}]{dot}next=={ref};")
        return "".join(s) + "emit(ok);"
    if n == 133:
        a = args[0]
        size = len(a)
        if not size:
            return "emit(" + solve + "cloneGraph(" + null + ")==" + null + ");"
        s = [f"Node[] x=new Node[{size}];" if java else f"vector<Node*> x({size});"]
        for i in range(size):
            s.append(f"x[{i}]=new Node({i+1});")
        for i, row in enumerate(a):
            for j in row:
                s.append(
                    f"x[{i}]{dot}neighbors."
                    + ("add" if java else "push_back")
                    + f"(x[{j-1}]);"
                )
        s.append(f"{kind} root={solve}cloneGraph(x[0]);")
        if java:
            s.append(
                "Map<Integer,Node> ids=new HashMap<>();Deque<Node> q=new ArrayDeque<>();q.add(root);boolean ok=true;while(!q.isEmpty()){Node p=q.remove();if(ids.containsKey(p.val)){if(ids.get(p.val)!=p)ok=false;continue;}ids.put(p.val,p);for(Node w:x)if(p==w)ok=false;for(Node c:p.neighbors)q.add(c);}"
            )
        else:
            s.append(
                "map<int,Node*> ids;queue<Node*> q;q.push(root);bool ok=true;while(!q.empty()){auto p=q.front();q.pop();if(ids.count(p->val)){if(ids[p->val]!=p)ok=false;continue;}ids[p->val]=p;for(auto w:x)if(p==w)ok=false;for(auto c:p->neighbors)q.push(c);}"
            )
        s.append(f"ok=ok&&ids.size()=={size};")
        for i, row in enumerate(a):
            q = f"ids.get({i+1}).neighbors" if java else f"ids.at({i+1})->neighbors"
            s.append(f"ok=ok&&{q}.size()=={len(row)};")
            for j in row:
                if java:
                    s.append(f"ok=ok&&{q}.contains(ids.get({j}));")
                else:
                    s.append(
                        f"ok=ok&&find({q}.begin(),{q}.end(),ids.at({j}))!={q}.end();"
                    )
        return "".join(s) + "emit(ok);"
    if n == 138:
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
    if n in (429, 559, 589, 590):
        data = args[0]
        method = api["name"]
        if not data:
            return "emit(" + solve + method + "(" + null + "));"
        code = [
            (
                f"Node[] a=new Node[{len(data)}];"
                if java
                else f"vector<Node*> a({len(data)});"
            )
        ]
        for i, v in enumerate(data):
            if v is not None:
                code.append(f"a[{i}]=new Node({v});")
        q = collections.deque([0])
        i = 1
        while i < len(data):
            assert data[i] is None
            p = q.popleft()
            i += 1
            while i < len(data) and data[i] is not None:
                code.append(
                    f"a[{p}]{dot}children."
                    + ("add" if java else "push_back")
                    + f"(a[{i}]);"
                )
                q.append(i)
                i += 1
        return "".join(code) + "emit(" + solve + method + "(a[0]));"
    if n == 430:
        vals = args[0]
        if not vals:
            return (
                "if("
                + solve
                + "flatten("
                + null
                + ")!="
                + null
                + ")"
                + (
                    "throw new AssertionError();"
                    if java
                    else 'throw runtime_error("nonempty");'
                )
                + ("emit(new int[0]);" if java else "emit(vector<int>{});")
            )
        code = [
            (
                f"Node[] a=new Node[{len(vals)}];"
                if java
                else f"vector<Node*> a({len(vals)});"
            )
        ]
        old = []
        order = []
        i = 0
        while i < len(vals):
            start = i
            while vals[i] is None:
                i += 1
            skip = i - start
            group = []
            while i < len(vals) and vals[i] is not None:
                code.append(f"a[{i}]=new Node({vals[i]});")
                if group:
                    code.append(f"a[{i}]{dot}prev=a[{i-1}];a[{i-1}]{dot}next=a[{i}];")
                group.append(i)
                i += 1
            if old:
                p = old[skip - 1]
                k = order.index(p) + 1
                code.append(f"a[{p}]{dot}child=a[{group[0]}];")
                order[k:k] = group
            else:
                order = group[:]
            old = group
        code.append(
            kind + " p=" + solve + "flatten(a[0]);" + kind + " prev=" + null + ";"
        )
        code.append(
            "List<Integer> out=new ArrayList<>();" if java else "vector<int> out;"
        )
        error = (
            "throw new AssertionError();"
            if java
            else 'throw runtime_error("broken multilevel links");'
        )
        for j in order:
            code.append(
                f"if(p!=a[{j}]||p{dot}child!={null}||p{dot}prev!=prev){error}out."
                + ("add" if java else "push_back")
                + f"(p{dot}val);prev=p;p=p{dot}next;"
            )
        return "".join(code) + "if(p!=" + null + ")" + error + "emit(out);"
    if n in (427, 558):

        def decode(data):
            kids = collections.defaultdict(list)
            q = collections.deque([0])
            i = 1
            while q:
                p = q.popleft()
                for _ in range(4):
                    if i < len(data) and data[i] is not None:
                        kids[p].append(i)
                        q.append(i)
                    i += 1

            def node(k):
                leaf, v = data[k]
                if leaf:
                    return (
                        "new Node("
                        + compact(bool(v))
                        + ",true,"
                        + ",".join([null] * 4)
                        + ")",
                        1,
                    )
                assert len(kids[k]) == 4
                entries = [node(t) for t in kids[k]]
                return "new Node(" + compact(bool(v)) + ",false," + ",".join(
                    t for t, _ in entries
                ) + ")", 2 * max(size for _, size in entries)

            return node(0)

        if n == 427:
            size = len(args[0])
            start = variable("grid", expr("integer[][]", args[0], java), java)
            result = solve + "construct(grid)"
        else:
            x, n1 = decode(args[0])
            y, n2 = decode(args[1])
            size = max(n1, n2)
            start = ""
            result = solve + "intersect(" + x + "," + y + ")"
        return start + "emit(drawQuad(" + result + "," + str(size) + "));"
    raise NotImplementedError(n)


def quad_helpers(java):
    if java:
        return """
        static class Node {
            boolean val,isLeaf;
            Node topLeft, topRight, bottomLeft, bottomRight;
            Node(){}
            Node(boolean v,boolean leaf){val=v;isLeaf=leaf;}
            Node(boolean v,boolean leaf,Node a,Node b,Node c,Node d){
                this(v,leaf);topLeft=a;topRight=b;bottomLeft=c;bottomRight=d;
            }
        }
        static int[][] drawQuad(Node t,int n){
            int[][] data=new int[n][n];paint(t,data,0,0,n);return data;
        }
        static void paint(Node t,int[][] data,int r,int c,int n){
            if(t==null||n<1)throw new AssertionError();
            Node[] children={t.topLeft,t.topRight,t.bottomLeft,t.bottomRight};
            if(t.isLeaf){
                for(Node child:children)if(child!=null)throw new AssertionError();
                for(int i=r;i<r+n;i++)Arrays.fill(data[i],c,c+n,t.val?1:0);
                return;
            }
            int half=n/2;boolean merged=true;
            for(int i=0;i<4;i++){
                Node child=children[i];
                paint(child,data,r+(i/2)*half,c+(i%2)*half,half);
                merged&=child.isLeaf&&child.val==children[0].val;
            }
            if(merged)throw new AssertionError("uncompressed subtrees");
        }
        """
    return """
    void paint(Node* t,vector<vector<int>>& data,int r,int c,int n){
        if(!t||n<1)throw runtime_error("invalid child");
        Node* children[]={t->topLeft,t->topRight,t->bottomLeft,t->bottomRight};
        if(t->isLeaf){
            for(auto p:children)if(p)throw runtime_error("nonempty leaf");
            for(int i=r;i<r+n;i++)fill_n(data[i].begin()+c,n,t->val);
            return;
        }
        int h=n/2;bool merged=true;
        for(int i=0;i<4;i++){
            auto p=children[i];
            paint(p,data,r+(i/2)*h,c+(i%2)*h,h);
            merged&=p->isLeaf&&p->val==children[0]->val;
        }
        if(merged)throw runtime_error("uncompressed subtrees");
    }
    vector<vector<int>> drawQuad(Node* t,int n){
        vector<vector<int>> data(n,vector<int>(n));paint(t,data,0,0,n);return data;
    }
    """


def valid(n, args, got, want):
    if n in (247, 254, 267, 272, 293, 320, 425, 582):
        return sorted(got) == sorted(want)
    if n == 249:
        return sorted(sorted(row) for row in got) == sorted(sorted(row) for row in want)
    if n == 366:
        return list(map(sorted, got)) == list(map(sorted, want))
    if n == 280:
        return sorted(got) == sorted(args[0]) and all(
            (a <= b if i % 2 == 0 else a >= b)
            for i, (a, b) in enumerate(zip(got, got[1:]))
        )
    if n == 269:
        if not want:
            return got == ""
        if sorted(got) != sorted(set("".join(args[0]))):
            return False
        order = {v: i for i, v in enumerate(got)}
        rows = [[order[c] for c in s] for s in args[0]]
        return rows == sorted(rows)
    if n == 358:
        if not got:
            return got == want
        if sorted(got) != sorted(args[0]):
            return False
        last = {}
        for i, v in enumerate(got):
            if i - last.get(v, -math.inf) < args[1]:
                return False
            last[v] = i
        return True
    if n == 411:

        def split(t):
            return re.findall(r"[a-z]|[1-9][0-9]*", t)

        tokens = split(got)
        if "".join(tokens) != got or len(tokens) != len(split(want)):
            return False

        def fits(word):
            i = 0
            for s in tokens:
                if s.isdigit():
                    i += int(s)
                elif i >= len(word) or word[i] != s:
                    return False
                else:
                    i += 1
            return i == len(word)

        return fits(args[0]) and not any(map(fits, args[1]))
    if n == 471:
        if len(got) != len(want):
            return False
        stack = []
        count = 0
        out = ""
        for c in got:
            if c.isdigit():
                count = count * 10 + int(c)
            elif c == "[":
                if count < 2 or count > len(args[0]):
                    return False
                stack.append((out, count))
                out = ""
                count = 0
            elif c == "]":
                if not out or not stack or count:
                    return False
                text, k = stack.pop()
                out = text + out * k
            elif c.islower() and not count:
                out += c
            else:
                return False
            if len(out) > len(args[0]):
                return False
        return not stack and not count and out == args[0]
    if n == 324:
        return sorted(got) == sorted(args[0]) and all(
            (a < b if i % 2 == 0 else a > b)
            for i, (a, b) in enumerate(zip(got, got[1:]))
        )
    if n == 368:
        v = sorted(got)
        return (
            len(v) == len(want)
            and not (collections.Counter(v) - collections.Counter(args[0]))
            and all(b % a == 0 for a, b in zip(v, v[1:]))
        )
    if n == 373:
        a, b, k = args
        count = collections.Counter(map(tuple, got))
        left = collections.Counter(a)
        right = collections.Counter(b)
        return (
            len(got) == min(k, len(a) * len(b))
            and all(cnt <= left[x] * right[y] for (x, y), cnt in count.items())
            and sorted(map(sum, got)) == sorted(map(sum, want))
        )
    if n == 406:
        return sorted(got) == sorted(args[0]) and all(
            sum(h >= x for h, _ in got[:i]) == k for i, (x, k) in enumerate(got)
        )
    if n == 451:
        groups = [(k, len(list(v))) for k, v in itertools.groupby(got)]
        return (
            sorted(got) == sorted(args[0])
            and len(groups) == len(set(got))
            and all(a[1] >= b[1] for a, b in zip(groups, groups[1:]))
        )
    if n == 470:
        return (
            len(got) == args[0]
            and all(type(x) == int and 1 <= x <= 10 for x in got)
            and (len(got) < 1000 or len(set(got)) == 10)
        )
    if n in (472, 587):
        return sorted(got) == sorted(want)
    if n == 450:
        if not isinstance(got, list):
            return False
        expected = sorted(x for x in args[0] if x is not None and x != args[1])
        if not expected:
            return not got
        if not got or sorted(x for x in got if x is not None) != expected:
            return False
        q = collections.deque([(-math.inf, math.inf)])
        for x in got:
            if not q:
                return False
            lo, hi = q.popleft()
            if x is None:
                continue
            if not lo < x < hi:
                return False
            q.extend([(lo, x), (x, hi)])
        return True
    if n in (380, 381, 382, 384, 398, 432, 478, 497, 519, 528):
        names, params = args
        init = params[0]
        counts = collections.Counter()
        used = set()
        for op, a, x in zip(names[1:], params[1:], got, strict=True):
            if n in (380, 381):
                if op == "getRandom":
                    if counts[x] <= 0:
                        return False
                elif op == "insert":
                    if x is not (counts[a[0]] == 0):
                        return False
                    if n == 381 or x:
                        counts[a[0]] += 1
                elif op == "remove":
                    if x is not (counts[a[0]] > 0):
                        return False
                    if x:
                        counts[a[0]] -= 1
                else:
                    return False
            elif n == 382:
                if x not in init[0]:
                    return False
            elif n == 384:
                if (op == "reset" and x != init[0]) or sorted(x) != sorted(init[0]):
                    return False
            elif n == 398:
                if not 0 <= x < len(init[0]) or init[0][x] != a[0]:
                    return False
            elif n == 432:
                if op in ("inc", "dec"):
                    if x is not None:
                        return False
                    counts[a[0]] += 1 if op == "inc" else -1
                    if counts[a[0]] == 0:
                        del counts[a[0]]
                elif counts:
                    fn = min if op == "getMinKey" else max
                    if x not in counts or counts[x] != fn(counts.values()):
                        return False
                elif x != "":
                    return False
            elif n == 478:
                radius, cx, cy = init
                if len(x) != 2 or not math.hypot(x[0] - cx, x[1] - cy) <= radius + 1e-8:
                    return False
            elif n == 497:
                if (
                    len(x) != 2
                    or not all(type(i) == int for i in x)
                    or not any(
                        a0 <= x[0] <= a1 and b0 <= x[1] <= b1
                        for a0, b0, a1, b1 in init[0]
                    )
                ):
                    return False
            elif n == 519:
                if op == "reset":
                    if x is not None:
                        return False
                    used.clear()
                else:
                    if (
                        len(x) != 2
                        or tuple(x) in used
                        or not all(0 <= i < m for i, m in zip(x, init))
                    ):
                        return False
                    used.add(tuple(x))
            elif n == 528:
                if not 0 <= x < len(init[0]) or init[0][x] <= 0:
                    return False
        return True
    if n in (1, 167):
        if not (isinstance(got, list) and len(got) == 2):
            return False
        i, j = [k - (n == 167) for k in got]
        return (
            0 <= i < len(args[0])
            and 0 <= j < len(args[0])
            and i != j
            and (n == 1 or i < j)
            and args[0][i] + args[0][j] == args[1]
        )
    if n == 162:
        a = args[0]
        return (
            type(got) == int
            and 0 <= got < len(a)
            and (not got or a[got] > a[got - 1])
            and (got + 1 == len(a) or a[got] > a[got + 1])
        )
    if n == 210:
        if not want:
            return got == []
        if sorted(got) != list(range(args[0])):
            return False
        pos = {v: i for i, v in enumerate(got)}
        return all(pos[b] < pos[a] for a, b in args[1])
    if n == 89:
        return (
            len(got) == 1 << args[0]
            and got[0] == 0
            and set(got) == set(range(len(got)))
            and all((x ^ y).bit_count() == 1 for x, y in zip(got, got[1:] + got[:1]))
        )
    if n == 5:
        return len(got) == len(want) and got == got[::-1] and got in args[0]
    if n in (15, 18, 39, 40, 49, 78, 90, 216):

        def grouped(x):
            return sorted([sorted(row) for row in x])

        return grouped(got) == grouped(want)
    if n in (
        17,
        22,
        27,
        30,
        46,
        47,
        51,
        77,
        89,
        93,
        95,
        113,
        126,
        131,
        140,
        187,
        212,
        229,
        241,
        260,
        282,
        301,
        310,
        336,
        349,
        350,
        401,
        417,
        442,
        448,
        491,
        500,
        501,
        508,
        575,
        599,
    ) and isinstance(want, list):
        return sorted(got, key=repr) == sorted(want, key=repr)
    if n == 347:
        counts = collections.Counter(args[0])
        return (
            len(set(got)) == len(got) == args[1]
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
        if n in (427, 558):
            block.append(quad_helpers(java))
        for i, row in enumerate(detail["cases"]):
            name = "test_" + str(i)
            args = row["args"]
            statements = render_case(n, detail["api"], args, java)
            block.append("static void " + name + "(){\n" + statements + "\n}")
            calls.append(prefix + ("." if java else "::") + name + "();")
            size = len(args[0]) - 1 if detail["api"].get("classname") or n == 284 else 1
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
            got = (
                stream
                if data[str(n)]["api"].get("classname") or n == 284
                else stream[0]
            )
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
    more = BASE / "native_members.json"
    if more.exists():
        local = json.loads(more.read_text())
        assert not (set(data) & set(local))
        data.update(local)
    existing = sorted(
        int(p.parent.name)
        for p in BASE.glob("*/solution.cpp")
        if p.parent.name.isdigit()
    )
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
