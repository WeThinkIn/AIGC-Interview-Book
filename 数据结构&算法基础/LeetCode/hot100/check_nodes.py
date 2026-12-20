"""Enumerate short node topologies and verify identity, edges and values."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import check_large
import check_native
from check_limits import bind
from check_python import hot

BASE = Path(__file__).resolve().parent
COUNT = {
    2: 100**2 + 2 * 100,
    23: sum(8**n for n in range(5)),
    25: sum(range(1, 28)),
    138: sum((n + 1) ** n for n in range(6)),
    141: sum(range(1, 66)),
    142: sum(range(1, 66)),
    148: sum(5**n for n in range(7)),
    160: 7 * 7 * 6 + 6 * 6,
    234: sum(2**n for n in range(1, 10)),
}


def python_test(n, fn):
    count = 0
    if n == 2:

        def digits(value):
            return [int(c) for c in str(value)[::-1]]

        def check_addition(a, b):
            left, x = hot.linked(digits(a))
            right, y = hot.linked(digits(b))
            result = hot.collect(fn(left, right))
            assert not set(result).intersection(x + y)
            assert [p.val for p in result] == digits(a + b)
            assert hot.collect(left) == x and hot.collect(right) == y
            assert [p.val for p in x] == digits(a) and [p.val for p in y] == digits(b)

        for a, b in product(range(100), repeat=2):
            check_addition(a, b)
            count += 1
        for width in range(1, 101):
            check_addition(10**width - 1, 1)
            check_addition(1, 10**width - 1)
            count += 2
    elif n == 23:
        for k in range(5):
            for masks in product(range(8), repeat=k):
                # Each list is empty or a sorted subset of {-10000, 0, 10000}.
                heads = []
                saved = {}
                for mask in masks:
                    seq = [10000 * (i - 1) for i in range(3) if mask >> i & 1]
                    first, nodes = hot.linked(seq)
                    heads.append(first)
                    saved.update(zip(nodes, seq, strict=True))
                ordered = hot.collect(fn(heads))
                assert len(ordered) == len(saved) and set(ordered) == set(saved)
                assert [node.val for node in ordered] == sorted(saved.values())
                assert all(node.val == val for node, val in saved.items())
                count += 1
    elif n == 138:
        for m in range(6):
            for links in product(range(m + 1), repeat=m):
                first, nodes = hot.linked([i % 2 for i in range(m)])
                pointers = nodes + [None]
                for i, j in enumerate(links):
                    nodes[i].random = pointers[j]
                copied = hot.collect(fn(first))
                assert len(copied) == m and not set(nodes).intersection(copied)
                assert hot.collect(first) == nodes
                new = copied + [None]
                for i, j in enumerate(links):
                    assert nodes[i].random is pointers[j] and copied[i].random is new[j]
                    assert nodes[i].val == copied[i].val == i % 2
                count += 1
    elif n in (141, 142):
        for m in range(65):
            for pos in range(-1, m):
                head, nodes = hot.linked([1] * m)
                entry = nodes[pos] if pos >= 0 else None
                if m:
                    nodes[-1].next = entry
                expected = entry if n == 142 else pos >= 0
                assert fn(head) is expected
                assert all(
                    x.val == 1 and x.next is y
                    for x, y in zip(nodes, nodes[1:] + [entry])
                )
                count += 1
    elif n == 148:
        for size in range(7):
            for values in product((-100000, -99936, -1, 0, 100000), repeat=size):
                head, nodes = hot.linked(values)
                result = hot.collect(fn(head))
                assert result == [
                    p for _, p in sorted(zip(values, nodes), key=lambda pair: pair[0])
                ]
                assert tuple(node.val for node in nodes) == values
                count += 1
    elif n == 160:
        for i, j, k in product(range(7), repeat=3):
            if not k and (not i or not j):
                continue
            common, c = hot.linked([7] * k)
            a, x = hot.linked([7] * i, common)
            b, y = hot.linked([7] * j, common)
            assert fn(a, b) is common
            assert hot.collect(a) == x + c and hot.collect(b) == y + c
            assert all(node.val == 7 for node in x + y + c)
            count += 1
    elif n == 234:
        for m in range(1, 10):
            for chars in product(range(2), repeat=m):
                head, nodes = hot.linked(chars)
                assert fn(head) is (chars == chars[::-1])
                assert (
                    hot.collect(head) == nodes and tuple(x.val for x in nodes) == chars
                )
                count += 1
    elif n == 25:
        for m in range(1, 28):
            for k in range(1, m + 1):
                head, nodes = hot.linked([i % 3 for i in range(m)])
                want = []
                for i in range(0, m, k):
                    part = nodes[i : i + k]
                    want.extend(part[::-1] if len(part) == k else part)
                assert hot.collect(fn(head, k)) == want
                assert all(x.val == i % 3 for i, x in enumerate(nodes))
                count += 1
    assert count == COUNT[n]


def native_tests(java):
    def array(name, size, cls="ListNode"):
        return (
            f"{cls}[] {name}=new {cls}[({size})+1];"
            if java
            else f"vector<{cls}*> {name}(({size})+1);"
        )

    def linked(name, size, expr, tail="nullptr"):
        return array(name, size) + f"""
        {name}[{size}]={tail};
        for(int i={size}-1;i>=0;i--){name}[i]=new ListNode({expr},{name}[i+1]);
        """

    def verify(name, size, expr):
        return f"""for(int i=0;i<{size};i++)
                ensure({name}[i]->val==({expr})&&{name}[i]->next=={name}[i+1]);"""

    def clean(name, size):
        return "" if java else f"for(int i=0;i<{size};i++)delete {name}[i];"

    bodies = {}
    bodies[148] = (
        (
            "int[] values={-100000,-99936,-1,0,100000};"
            if java
            else "int values[5]={-100000,-99936,-1,0,100000};"
        )
        + """
        int count=1;
        for(int m=0;m<=6;m++,count*=5){
          for(int mask=0;mask<count;++mask){
              int value=mask;
          """
        + array("a", "m")
        + ("int[] seq=new int[m];" if java else "vector<int> seq(m);")
        + """
          for(int i=0;i<m;i++){
              seq[i]=values[value%5];value/=5;
              a[i]=new ListNode(seq[i]);
              if(i>0)a[i-1]->next=a[i];
          }
          VAR cur=s.sortList(a[0]);
          for(int j=0;j<5;++j)for(int i=0;i<m;++i)if(seq[i]==values[j]){
              ensure(cur==a[i]&&cur->val==seq[i]);
              cur=cur->next;
          }
          ensure(cur==nullptr);
        """
        + clean("a", "m")
        + "++runs;}}"
    )
    bodies[23] = (
        """
        for(int k=0;k<=4;++k){
            for(int mask=0;mask<(1<<(3*k));++mask){
        """
        + (
            "ListNode[] heads=new ListNode[k];"
            if java
            else "vector<ListNode*> heads(k);"
        )
        + array("original", "12")
        + ("int[] values=new int[12];" if java else "int values[12];")
        + """
                int total=0;
                for(int i=0;i<k;i++){
                    for(int bit=2;bit>=0;--bit)if(((mask>>(3*i+bit))&1)!=0){
                        int v=(bit-1)*10000;
                        heads[i]=new ListNode(v,heads[i]);
                        values[total]=v;
                        original[total++]=heads[i];
                    }
                }
                VAR current=s.mergeKLists(heads);
                int flags=0,prev=-10001;
                for(int j=0;j<total;j++){
                    ensure(current!=nullptr && current->val>=prev);
                    int index=0;
                    while(index<total&&original[index]!=current)++index;
                    ensure(index<total && (flags&(1<<index))==0);
                    ensure(values[index]==current->val);
                    flags|=1<<index;
                    prev=current->val;
                    current=current->next;
                }
                ensure(current==nullptr && flags==(1<<total)-1);
        """
        + clean("original", "total")
        + "++runs;}}"
    )
    # Two small numbers are checked by their integer sum. Long carries have
    # a closed-form result and never require native integer conversion.
    left_digit = "small ? (i==0 ? x%10 : x/10) : (rightLong ? 1 : 9)"
    right_digit = "small ? (i==0 ? y%10 : y/10) : (rightLong ? 9 : 1)"
    bodies[2] = (
        """
        for(int caseId=0;caseId<10200;caseId++){
            BOOL small=caseId<10000,rightLong=caseId>=10100;
            int x=caseId/100,y=caseId%100,width=caseId%100+1;
            int m=small?(x<10?1:2):(rightLong?1:width);
            int n=small?(y<10?1:2):(rightLong?width:1);
            int z=x+y;
            int size=small?(z<10?1:(z<100?2:3)):width+1;
        """
        + linked("a", "m", left_digit)
        + linked("b", "n", right_digit)
        + array("c", "size")
        + """
            VAR p=s.addTwoNumbers(a[0],b[0]);
            for(int i=0;i<size;i++){
                ensure(p!=nullptr);
                for(int j=0;j<m;j++)ensure(a[j]!=p);
                for(int j=0;j<n;j++)ensure(b[j]!=p);
                ensure(p->val==(small?z%10:(i==width?1:0)));
                c[i]=p;
                p=p->next;
                z/=10;
            }
            ensure(p==nullptr);
        """
        + verify("a", "m", left_digit)
        + verify("b", "n", right_digit)
        + clean("a", "m")
        + clean("b", "n")
        + clean("c", "size")
        + "++runs;}"
    )
    for n in (141, 142):
        test = (
            "s.hasCycle(a[0])==(pos>=0)" if n == 141 else "s.detectCycle(a[0])==target"
        )
        # Position m is a guard slot that can point into the cycle.
        bodies[n] = (
            """
        for(int m=0;m<=64;++m)for(int pos=-1;pos<m;++pos){
        """
            + linked("a", "m", "1")
            + """
            if(pos>=0)a[m-1]->next=a[m]=a[pos];
            VAR target=a[m];
            ensure("""
            + test
            + ");"
            + verify("a", "m", "1")
            + clean("a", "m")
            + "++runs;}"
        )
    bodies[160] = (
        """
    for(int x=0;x<=6;x++)for(int y=0;y<=6;y++)for(int z=0;z<=6;z++){
        if(z==0&&(x==0||y==0))continue;
    """
        + linked("c", "z", "7")
        + linked("a", "x", "7", "c[0]")
        + linked("b", "y", "7", "c[0]")
        + """
        ensure(s.getIntersectionNode(a[0],b[0])==c[0]);
    """
        + verify("a", "x", "7")
        + verify("b", "y", "7")
        + verify("c", "z", "7")
        + clean("a", "x")
        + clean("b", "y")
        + clean("c", "z")
        + "++runs;}"
    )
    bodies[234] = (
        """
    for(int m=1;m<=9;++m)for(int mask=0;mask<(1<<m);mask++){
    """
        + linked("a", "m", "(mask>>i)&1")
        + """
        BOOL yes=true;
        for(int i=0;i<m/2;i++)if(a[i]->val!=a[m-1-i]->val)yes=false;
        ensure(s.isPalindrome(a[0])==yes);
    """
        + verify("a", "m", "(mask>>i)&1")
        + clean("a", "m")
        + "++runs;}"
    )
    bodies[25] = (
        """
    for(int m=1;m<=27;m++)for(int k=1;k<=m;k++){
    """
        + linked("a", "m", "i%3")
        + """
        VAR node=s.reverseKGroup(a[0],k);
        for(int i=0;i<m;i++){
            int start=(i/k)*k;
            int old=start+k<=m?start+k-1-i%k:i;
            ensure(node==a[old]&&node->val==old%3);
            node=node->next;
        }
        ensure(node==nullptr);
    """
        + clean("a", "m")
        + "++runs;}"
    )
    bodies[138] = (
        """
    for(int m=0;m<=5;++m){
        int count=1;
        for(int i=0;i<m;++i)count*=m+1;
        for(int mask=0;mask<count;mask++){
    """
        + array("a", "m", "Node")
        + array("b", "m", "Node")
        + """
            int value=mask;
            for(int i=0;i<m;++i)a[i]=new Node(i%2);
            for(int i=0;i<m;++i){
                a[i]->next=a[i+1];
                a[i]->random=a[value%(m+1)];
                value/=m+1;
            }
            VAR copy=s.copyRandomList(a[0]);
            for(int i=0;i<m;++i){
                ensure(copy!=nullptr);
                for(int j=0;j<m;++j)ensure(copy!=a[j]);
                for(int j=0;j<i;++j)ensure(copy!=b[j]);
                b[i]=copy;
                copy=copy->next;
            }
            ensure(copy==nullptr);
            value=mask;
            for(int i=0;i<m;++i){
                int j=value%(m+1);
                ensure(a[i]->val==i%2&&b[i]->val==i%2);
                ensure(a[i]->next==a[i+1]&&a[i]->random==a[j]&&b[i]->random==b[j]);
                value/=m+1;
            }
    """
        + clean("a", "m")
        + clean("b", "m")
        + "++runs;}}"
    )
    return {
        n: "int runs=0;\n"
        + v.replace("VAR ", "var " if java else "auto ")
        .replace("BOOL ", "boolean " if java else "bool ")
        .replace("->", "." if java else "->")
        .replace("nullptr", "null" if java else "nullptr")
        + f"\nensure(runs=={COUNT[n]});"
        for n, v in bodies.items()
    }


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", choices=("python3", "cpp", "java", "all"), default="all")
    p.add_argument("--only", type=int, choices=sorted(COUNT), nargs="+")
    p.add_argument("--ubsan", action="store_true")
    args = p.parse_args()
    assert __debug__, "Run without -O"
    args.batch_size = 40
    data = json.loads((BASE / "index.json").read_text())["questions"]
    methods = json.loads((BASE / "python_cases.json").read_text())
    items = [q for q in data if q["number"] in COUNT]
    assert len(items) == len(COUNT)
    results = Counter()
    counts = Counter()
    for p in items:
        n = p["number"]
        if args.only and n not in args.only:
            continue
        for row in p["entries"]:
            lang = row["language"]
            if args.lang not in ("all", lang):
                continue
            if lang == "python3":
                path = BASE / str(n) / row["file"]
                assert (
                    not path.is_symlink()
                    and path.parent == BASE / str(n)
                    and check_native.digest(path) == row["source_sha256"]
                )
                python_test(n, bind(path, methods[str(n)], n))
            counts[lang] += 1
            results[lang] += COUNT[n]
    for lang in ("cpp", "java"):
        if lang in counts:
            total = check_large.exercise(
                lang, items, args, native_tests(lang == "java")
            )
            assert total == counts[lang]
    print(
        json.dumps(
            dict(
                inputs={
                    n: v for n, v in COUNT.items() if not args.only or n in args.only
                },
                versions=counts,
                checks=results,
            )
        )
    )


if __name__ == "__main__":
    run()
