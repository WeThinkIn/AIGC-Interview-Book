"""Exercise large and adversarial inputs for the Hot 100 C++ and Java files.

Test bodies build their inputs at runtime, avoiding huge Java methods or literals.
Only the compiler outputs in a temporary directory are executed.
"""

import argparse, collections, json, os, re, subprocess, tempfile
from pathlib import Path
import check_native as native

BASE = Path(__file__).resolve().parent


def cases(j):
    def choose(cpp, java):
        return java if j else cpp

    def arr(length, expr="i", name="a"):
        init = choose(
            f"vector<int> {name}({length});", f"int[] {name}=new int[{length}];"
        )
        return init + f"for(int i=0;i<{length};i++){name}[i]={expr};"

    def grid(r, c, expr, t="int"):
        init = choose(
            f"vector<vector<{t}>> a({r},vector<{t}>({c}));",
            f"{t}[][] a=new {t}[{r}][{c}];",
        )
        return init + f"for(int r=0;r<{r};r++)for(int c=0;c<{c};c++)a[r][c]={expr};"

    def repeated(c, n):
        return choose(f"string({n},'{c}')", f'"{c}".repeat({n})')

    def linked(length, expr="i"):
        return arr(length, expr) + choose("auto", "var") + " head=listOf(a);"

    def tree(length, expr):
        return (
            choose("TreeNode* root=nullptr;", "TreeNode root=null;")
            + f"for(int i={length}-1;i>=0;--i)root=new TreeNode({expr},"
            + choose("nullptr", "null")
            + ",root);"
        )

    def cond(test):
        return "ensure(" + test + ");"

    def run(pre, check):
        return pre + cond(check)

    code = {}
    code[1] = (
        arr(10000, "i==9999?-1000000000:i")
        + "VAR pair=s.twoSum(a,-999990002);ensure(pair[0]+pair[1]==19997);"
    )
    code[49] = (
        choose("vector<string> a(10000);", "String[] a=new String[10000];")
        + """for(int i=0;i<10000;i++)a[i]=i%2==0?"abc":"bca";VAR groups=s.groupAnagrams(a);ensure(groups.size()==1&&"""
        + choose("groups[0]", "groups.get(0)")
        + ".size()==10000);"
    )
    code[128] = run(arr(100000, "49999-i"), "s.longestConsecutive(a)==100000")
    code[283] = (
        arr(10000, "i%2==0?0:i")
        + "s.moveZeroes(a);for(int i=0;i<10000;i++)ensure(a[i]==(i<5000?2*i+1:0));"
    )
    code[11] = run(arr(100000, "i==0||i==99999?10000:0"), "s.maxArea(a)==999990000")
    code[15] = run(arr(3000, "0"), "s.threeSum(a).size()==1")
    code[42] = run(arr(20000, "i==0||i==19999?100000:0"), "s.trap(a)==1999800000")
    code[3] = cond("s.lengthOfLongestSubstring(" + repeated("z", 49996) + '+"a1 ?")==5')
    code[438] = cond("s.findAnagrams(" + repeated("a", 30000) + ',"aa").size()==29999')
    code[560] = run(arr(20000, "0"), "s.subarraySum(a,0)==200010000")
    code[239] = (
        arr(100000, "i%500==499?1:0")
        + "VAR out=s.maxSlidingWindow(a,500);ensure(out.LEN==99501);for(int x:out)ensure(x==1);"
    )
    code[76] = (
        "VAR ans=s.minWindow("
        + repeated("z", 99995)
        + '+"ACzCB","BCCA");'
        + cond(choose('ans=="ACzCB"', 'ans.equals("ACzCB")'))
    )
    code[53] = run(arr(100000, "10000"), "s.maxSubArray(a)==1000000000")
    code[56] = (
        grid(10000, 2, "r+c")
        + "VAR merged=s.merge(a);ensure(merged.LEN==1&&merged[0][0]==0&&merged[0][1]==10000);"
    )
    code[189] = (
        arr(100000)
        + "s.rotate(a,40000);for(int i=0;i<100000;++i)ensure(a[i]==(i+60000)%100000);"
    )
    code[238] = (
        arr(100000, "i==99999?0:1")
        + "VAR out=s.productExceptSelf(a);for(int i=0;i<100000;++i)ensure(out[i]==(i==99999?1:0));"
    )
    code[41] = run(arr(100000, "100000-i"), "s.firstMissingPositive(a)==100001")
    code[73] = (
        grid(200, 200, "r==c?0:1")
        + "s.setZeroes(a);for(int i=0;i<200;i++)for(int k=0;k<200;k++)ensure(a[i][k]==0);"
    )
    code[54] = (
        grid(10, 10, "r*10+c")
        + "VAR out=s.spiralOrder(a);ensure(out.size()==100&&"
        + choose("out.back()", "out.get(99)")
        + "==54);"
    )
    code[48] = (
        grid(20, 20, "20*r+c")
        + "s.rotate(a);for(int r=0;r<20;r++)for(int c=0;c<20;c++)ensure(a[r][c]==20*(19-c)+r);"
    )
    code[240] = run(
        grid(300, 300, "2*(r+c)"), "!s.searchMatrix(a,599)&&s.searchMatrix(a,600)"
    )
    code[160] = (
        choose("ListNode* common=new ListNode(7);", "ListNode common=new ListNode(7);")
        + arr(15000, "7")
        + arr(20000, "7", "b")
        + "VAR x=listOf(a,common);VAR y=listOf(b,common);ensure(s.getIntersectionNode(x,y)==common);"
    )
    code[206] = (
        linked(5000)
        + "VAR p=s.reverseList(head);for(int i=4999;i>=0;--i){ensure(p->val==i);p=p->next;}ensure(p==nullptr);"
    )
    code[234] = (
        linked(100000, "i<50000?i%9:(99999-i)%9")
        + "VAR before=nodeOrder(head);ensure(s.isPalindrome(head));ensure("
        + choose("nodeOrder(head)==before", "nodeOrder(head).equals(before)")
        + ");"
    )
    for n in (141, 142):
        code[n] = (
            linked(10000, "1")
            + "VAR ring=advanceNode(head,9998);ring->next->next=ring;"
            + cond("s.hasCycle(head)" if n == 141 else "s.detectCycle(head)==ring")
        )
    code[21] = (
        arr(50, "i*2")
        + arr(50, "i*2+1", "b")
        + "VAR p=s.mergeTwoLists(listOf(a),listOf(b));for(int i=0;i<100;i++){ensure(p->val==i);p=p->next;}ensure(p==nullptr);"
    )
    code[2] = (
        linked(100, "9")
        + "VAR p=s.addTwoNumbers(head,new ListNode(1));for(int i=0;i<100;i++){ensure(p->val==0);p=p->next;}ensure(p->val==1&&p->next==nullptr);"
    )
    code[19] = linked(20) + "ensure(s.removeNthFromEnd(head,20)->val==1);"
    code[24] = (
        linked(100)
        + "VAR p=s.swapPairs(head);for(int i=0;i<100;i++){ensure(p->val==(i^1));p=p->next;}"
    )
    code[25] = (
        linked(5000, "i%100")
        + "VAR p=s.reverseKGroup(head,333);for(int i=0;i<5000;i++){int k=i<4995?i/333*333+332-i%333:i;ensure(p->val==k%100);p=p->next;}ensure(p==nullptr);"
    )
    code[138] = (
        choose(
            "vector<Node*> a(1000),b(1000);",
            "Node[] a=new Node[1000],b=new Node[1000];",
        )
        + """
        for(int i=0;i<1000;i++)a[i]=new Node(i%7);
        for(int i=0;i<1000;i++){if(i<999)a[i]->next=a[i+1];a[i]->random=a[999-i];}
        VAR p=s.copyRandomList(a[0]);
        for(int i=0;i<1000;i++){b[i]=p;ensure(p!=a[i]&&p->val==i%7);p=p->next;}
        ensure(p==nullptr);
        for(int i=0;i<1000;i++){
            ensure(b[i]->random==b[999-i]&&a[i]->random==a[999-i]);
            if(i<999)ensure(a[i]->next==a[i+1]);
        }"""
    )
    code[148] = (
        linked(50000, "49999-i")
        + "VAR p=s.sortList(head);for(int i=0;i<50000;i++){ensure(p->val==i);p=p->next;}ensure(p==nullptr);"
    )
    code[23] = (
        choose("vector<ListNode*> a(10000);", "ListNode[] a=new ListNode[10000];")
        + "for(int i=0;i<10000;i++)a[i]=new ListNode(9999-i);VAR p=s.mergeKLists(a);for(int i=0;i<10000;i++){ensure(p->val==i);p=p->next;}ensure(p==nullptr);"
    )
    code[146] = (
        choose("LRUCache cache(3000);", "LRUCache cache=new LRUCache(3000);")
        + "for(int i=0;i<10000;i++){cache.put(i,i);ensure(cache.get(i)==i);if(i>=3000)ensure(cache.get(i-3000)==-1);}"
    )
    code[94] = run(tree(100, "i"), "s.inorderTraversal(root).size()==100")
    code[104] = run(tree(10000, "i%10"), "s.maxDepth(root)==10000")
    code[226] = (
        tree(100, "i")
        + "VAR p=s.invertTree(root);for(int i=0;i<100;i++){ensure(p->val==i&&p->right==nullptr);p=p->left;}ensure(p==nullptr);"
    )
    code[101] = run(tree(1000, "1"), "!s.isSymmetric(root)")
    code[543] = run(tree(10000, "1"), "s.diameterOfBinaryTree(root)==9999")
    code[102] = run(tree(2000, "i%10"), "s.levelOrder(root).size()==2000")
    code[108] = (
        arr(10000, "i-5000")
        + "VAR p=s.sortedArrayToBST(a);int count=0;while(p!=nullptr){p=p->left;count++;}ensure(count==13||count==14);"
    )
    code[98] = run(tree(10000, "i"), "s.isValidBST(root)")
    code[230] = run(
        tree(10000, "i"), "s.kthSmallest(root,10000)==9999&&s.kthSmallest(root,1)==0"
    )
    code[199] = run(tree(100, "i"), "s.rightSideView(root).size()==100")
    code[114] = (
        tree(2000, "i%10")
        .replace("nullptr,root", "root,nullptr")
        .replace("null,root", "root,null")
        + "s.flatten(root);for(int i=0;i<2000;i++){ensure(root->val==i%10&&root->left==nullptr);root=root->right;}ensure(root==nullptr);"
    )
    code[105] = (
        arr(3000)
        + arr(3000, name="b")
        + "VAR p=s.buildTree(a,b);for(int i=0;i<3000;i++){ensure(p->left==nullptr&&p->val==i);p=p->right;}ensure(p==nullptr);"
    )
    # Reuse the solver for different paths. The third chain contains exactly
    # 250,000 nonempty even-length subarrays, all of which sum to zero.
    code[437] = "".join(
        "{" + run(tree(1000, values), "s.pathSum(root,0)==" + str(expected)) + "}"
        for values, expected in (
            ("0", 500500),
            ("1000000000", 0),
            ("i%2==0?1000000000:-1000000000", 250000),
        )
    )
    code[236] = (
        tree(100000, "i")
        + "VAR x=lookupNode(root,99999);VAR y=lookupNode(root,60000);ensure(s.lowestCommonAncestor(root,x,y)==y);"
    )
    code[124] = "".join(
        "{" + run(tree(30000, values), "s.maxPathSum(root)==" + str(expected)) + "}"
        for values, expected in (
            ("1000", 30000000),
            ("-1000", -1000),
            ("i%2==0?-1000:1000", 1000),
        )
    )
    code[200] = run(
        grid(300, 300, "(r+c)%2==0?'1':'0'", "char"), "s.numIslands(a)==45000"
    )
    code[994] = grid(10, 10, "1") + "a[0][0]=2;ensure(s.orangesRotting(a)==18);"
    code[207] = run(grid(1999, 2, "r+1-c"), "s.canFinish(2000,a)")
    code[208] = (
        choose("Trie t;", "Trie t=new Trie();")
        + "VAR x="
        + repeated("a", 2000)
        + ";VAR y="
        + repeated("a", 1999)
        + ";t.insert(x);ensure(t.search(x)&&!t.search(y)&&t.startsWith(y));"
        + 'VAR z=y+"b";t.insert(z);t.insert(x);ensure(t.search(x)&&t.search(z)&&!t.search(y));'
        + 'ensure(!t.search(y+"c")&&!t.startsWith(y+"c"));'
        + 't.insert(y);t.insert("a");ensure(t.search(y)&&t.search("a")&&t.search(z)&&t.search(x));'
        + 'ensure(t.startsWith("aa")&&!t.search("aa"));'
        + choose("Trie u;", "Trie u=new Trie();")
        + "u.insert(y);u.insert(z);u.insert(x);ensure(u.search(y)&&u.search(z)&&u.search(x));"
        + 'ensure(!u.search("a")&&u.startsWith("a"));'
    )
    code[46] = run(arr(6), "s.permute(a).size()==720")
    code[78] = (
        arr(10, "i-5")
        + "VAR rows=s.subsets(a);ensure(rows.size()==1024);"
        + choose(
            "bool seen[1024]{};for(const auto& row:rows){",
            "boolean[] seen=new boolean[1024];for(var row:rows){",
        )
        + "int mask=0;for(int x:row){ensure(x>=-5&&x<5);int bit=1<<(x+5);"
        + "ensure((mask&bit)==0);mask|=bit;}ensure(!seen[mask]);seen[mask]=true;}"
        + "for(int i=0;i<1024;++i)ensure(seen[i]);"
    )
    code[17] = cond('s.letterCombinations("7979").size()==256')
    code[39] = run(arr(1, "2"), "s.combinationSum(a,40).size()==1")
    code[22] = cond("s.generateParenthesis(8).size()==1430")
    code[79] = run(
        grid(6, 6, "r==5&&c==5?'Z':'a'", "char"), 's.exist(a,"Zaaaaaaaaaaaaaa")'
    )
    code[131] = cond("s.partition(" + repeated("a", 16) + ").size()==32768")
    code[51] = cond("s.solveNQueens(9).size()==352")
    code[35] = run(arr(10000, "i*2-10000"), "s.searchInsert(a,9999)==10000")
    code[74] = run(
        grid(100, 100, "100*r+c"), "s.searchMatrix(a,9999)&&!s.searchMatrix(a,-1)"
    )
    code[34] = (
        arr(100000, "7") + "VAR r=s.searchRange(a,7);ensure(r[0]==0&&r[1]==99999);"
    )
    code[33] = run(
        arr(5000, "(i+2371)%5000"), "s.search(a,0)==2629&&s.search(a,-1)==-1"
    )
    code[153] = run(arr(5000, "(i+2371)%5000"), "s.findMin(a)==0")
    code[4] = run(
        arr(1000, "2*i") + arr(1000, "2*i+1", "b"),
        "s.findMedianSortedArrays(a,b)==999.5",
    )
    code[20] = cond(
        "s.isValid(" + repeated("(", 5000) + "+" + repeated(")", 5000) + ")"
    )
    code[155] = (
        choose("MinStack t;", "MinStack t=new MinStack();")
        + "for(int i=0;i<7000;i++)t.push(-i);for(int i=6999;i>=0;i--){ensure(t.top()==-i&&t.getMin()==-i);t.pop();}"
    )
    code[394] = cond('s.decodeString("100[100[10[a]]]").SLEN==100000')
    code[739] = (
        arr(100000, "i==99999?100:30")
        + "VAR wait=s.dailyTemperatures(a);for(int i=0;i<100000;++i)ensure(wait[i]==99999-i);"
    )
    code[84] = run(arr(100000, "10000"), "s.largestRectangleArea(a)==1000000000")
    code[215] = run(
        arr(100000, "i%2==0?10000:-10000"), "s.findKthLargest(a,50001)==-10000"
    )
    code[347] = (
        arr(100000, "i<50000?0:i<80000?10000:-10000")
        + "VAR r=s.topKFrequent(a,2);ensure(r[0]+r[1]==10000&&r[0]!=r[1]);"
    )
    code[295] = (
        choose("MedianFinder t;", "MedianFinder t=new MedianFinder();")
        + "for(int i=0;i<25000;i++){t.addNum(i-10000);ensure(t.findMedian()==0.5*i-10000);}"
    )
    code[121] = run(arr(100000, "i==99999?10000:0"), "s.maxProfit(a)==10000")
    code[55] = run(arr(10000, "i==9998?0:1"), "!s.canJump(a)")
    code[45] = run(arr(10000, "1"), "s.jump(a)==9999")
    code[763] = cond("s.partitionLabels(" + repeated("b", 500) + ").size()==1")
    code[70] = cond("s.climbStairs(45)==1836311903")
    code[118] = "VAR r=s.generate(30);" + cond(
        choose("r[29][14]", "r.get(29).get(14)") + "==77558760"
    )
    code[198] = run(arr(100, "400"), "s.rob(a)==20000")
    code[279] = cond(
        "s.numSquares(9999)==4&&s.numSquares(10000)==1&&s.numSquares(9998)>1"
    )
    code[322] = run(
        arr(5, "i==0?2147483647:i==1?1:i==2?2:i==3?5:7"), "s.coinChange(a,10000)==1430"
    )
    code[139] = choose(
        'vector<string> dict{"a","aa","aaaa","aaaaaa"};',
        'List<String> dict=Arrays.asList("a","aa","aaaa","aaaaaa");',
    ) + cond("!s.wordBreak(" + repeated("a", 299) + '+"b",dict)')
    code[300] = run(arr(2500), "s.lengthOfLIS(a)==2500")
    code[152] = run(arr(20000, "i%2==0?1:-1"), "s.maxProduct(a)==1")
    code[416] = run(arr(199, "100"), "!s.canPartition(a)")
    code[32] = cond(
        "s.longestValidParentheses("
        + repeated("(", 15000)
        + "+"
        + repeated(")", 15000)
        + ")==30000"
    )
    code[62] = cond("s.uniquePaths(17,17)==601080390")
    code[64] = run(grid(200, 200, "200"), "s.minPathSum(a)==79800")
    code[5] = cond("s.longestPalindrome(" + repeated("a", 1000) + ").SLEN==1000")
    code[1143] = cond(
        "s.longestCommonSubsequence("
        + repeated("a", 511)
        + "+"
        + repeated("b", 489)
        + ","
        + repeated("b", 489)
        + "+"
        + repeated("a", 511)
        + ")==511"
    )
    code[72] = cond(
        "s.minDistance(" + repeated("a", 500) + "," + repeated("b", 500) + ")==500"
    )
    code[136] = run(arr(29999, "i/2-7500"), "s.singleNumber(a)==7499")
    code[169] = run(arr(50000, "i<24999?i:-1"), "s.majorityElement(a)==-1")
    code[75] = (
        arr(300, "2-i%3") + "s.sortColors(a);for(int i=0;i<300;i++)ensure(a[i]==i/100);"
    )
    code[31] = (
        arr(100, "99-i") + "s.nextPermutation(a);for(int i=0;i<100;i++)ensure(a[i]==i);"
    )
    code[287] = (
        arr(100001, "i==100000?99999:i+1")
        + "ensure(s.findDuplicate(a)==99999);for(int i=0;i<100000;i++)ensure(a[i]==i+1);ensure(a[100000]==99999);"
        + "a[0]=99999;ensure(s.findDuplicate(a)==99999);ensure(a[0]==99999&&a[100000]==99999);"
        + "for(int i=1;i<100000;i++)ensure(a[i]==i+1);"
        + "for(int i=0;i<=100000;i++)a[i]=100000;ensure(s.findDuplicate(a)==100000);"
        + "for(int i=0;i<=100000;i++)ensure(a[i]==100000);"
    )
    assert len(code) == 100
    return {
        n: body.replace("VAR ", choose("auto ", "var "))
        .replace(".LEN", choose(".size()", ".length"))
        .replace(".SLEN", choose(".size()", ".length()"))
        .replace("->", choose("->", "."))
        .replace("nullptr", choose("nullptr", "null"))
        for n, body in code.items()
    }


def exercise(lang, items, options, tests=None, streams=None, validate_output=None):
    java = lang == "java"
    if tests is None:
        tests = cases(java)
    assert set(tests) == {q["number"] for q in items}
    units = []
    for q in items:
        n = q["number"]
        if options.only and n not in options.only:
            continue
        for e in q["entries"]:
            if e["language"] != lang:
                continue
            p = BASE / str(n) / e["file"]
            assert (
                p.parent == BASE / str(n)
                and not p.is_symlink()
                and native.digest(p) == e["source_sha256"]
            )
            src = p.read_text()
            if java:
                src = re.sub(
                    r"(?m)^(?:public )?(?:final )?class ", "static class ", src
                )
                src = re.sub(r"(?m)^import .*;\s*", "", src)
            init = (
                ""
                if n in (155, 146, 208, 295)
                else ("Solution s=new Solution();" if java else "Solution s;")
            )
            name = f"Q{n}V{len(units)}"
            block = (
                ("static class " if java else "namespace ")
                + name
                + "{\n"
                + src
                + "\nstatic void test(){"
                + init
                + tests[n]
                + "}\n}\n"
            )
            label = f"{n} {e['file']}"
            call = (
                f'System.err.println("{label}");{name}.test();'
                if java
                else f'cerr<<"{label}"<<endl;{name}::test();'
            )
            units.append((block, call, (n, e["file"])))
    assert units
    for i in range(0, len(units), options.batch_size):
        batch = units[i : i + options.batch_size]
        header = (
            BASE / ("NativeRuntime.java" if java else "native_runtime.hpp")
        ).read_text()
        body = "\n".join(u[0] for u in batch)
        calls = "\n".join(u[1] for u in batch)
        if java:
            code = (
                header
                + "\nclass Large extends NativeRuntime{\n"
                + body
                + "\npublic static void main(String[] args){\n"
                + calls
                + "\n}}\n"
            )
            file = "Large.java"
            build = ["javac", "-encoding", "UTF-8", "-g:none", file]
            invoke = ["java", "-Xss16m", "-Xmx768m", "-cp", ".", "Large"]
        else:
            code = header + "\n" + body + "\nint main(){\n" + calls + "\n}\n"
            file = "large.cpp"
            build = [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O1",
                "-Werror=return-type",
                file,
                "-o",
                "large",
            ]
            if options.ubsan:
                build.extend(
                    ["-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
                )
            invoke = ["./large"]
        with tempfile.TemporaryDirectory(prefix="hot100_large_") as folder:
            if streams:
                if not java:
                    code = "#include <fstream>\n" + code
                for n, stream in streams.items():
                    assert type(n) is int
                    (Path(folder) / f"{n}.txt").write_text(stream, encoding="ascii")
            (Path(folder) / file).write_text(code)
            for cmd in (build, invoke):
                proc = subprocess.run(
                    cmd, cwd=folder, capture_output=True, text=True, timeout=480
                )
                if proc.returncode:
                    print(
                        proc.stderr[:2200] if cmd == build else proc.stderr[-1400:],
                        flush=True,
                    )
                    proc.check_returncode()
            if validate_output is not None:
                validate_output([part[2] for part in batch], proc.stdout)
        print(lang, "large inputs", i + len(batch), "/", len(units), flush=True)
    return len(units)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument("--lang", choices=("cpp", "java", "both"), default="both")
    p.add_argument("--batch-size", type=int, default=60)
    p.add_argument(
        "--ubsan",
        action="store_true",
        help="check undefined behavior with a supporting C++ compiler",
    )
    a = p.parse_args()
    data = json.loads((BASE / "index.json").read_text())["questions"]
    assert not a.only or set(a.only) <= {q["number"] for q in data}
    assert a.batch_size > 0
    langs = ["java", "cpp"] if a.lang == "both" else [a.lang]
    print(json.dumps({lang: exercise(lang, data, a) for lang in langs}))


if __name__ == "__main__":
    main()
