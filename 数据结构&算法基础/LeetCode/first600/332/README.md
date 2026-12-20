# 332. 重新安排行程

困难 · 算法 · [原题](https://leetcode.cn/problems/reconstruct-itinerary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../331/README.md) · [下一题](../333/README.md)

从 JFK 出发，每张机票恰好使用一次，返回字典序最小的可行行程。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/reconstruct-itinerary/submissions/764044934/) | 82/82 | 5 ms | 12.99% | 19 MB | 100.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reconstruct-itinerary/submissions/764146100/) | 82/82 | 3 ms | 74.68% | 19.8 MB | 46.43% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按字典序寻找欧拉路径并逆序写回

把出航地的目的地按逆字典序存入列表，每次弹出最小目的地继续。没有剩余航班时将当前机场写入结果，最后整体翻转。

### 为什么成立

走到无路可走的机场时，它只能放在当前剩余行程的尾部。回溯会将尚未用完的环插入前方，使较小的可继续分支优先，并把提前走入的死路留到最后。

时间复杂度为 `O(E log E)，E 为机票数`，辅助空间为 `O(E)`。

### 边界条件

同一对城市之间可能有多张机票，邻接表必须保留重复项。

### Python 3 · 基础解

```python
from collections import defaultdict


class Solution:
    def findItinerary(self, tickets):
        adj = defaultdict(list)
        for a, b in sorted(tickets, reverse=True):
            adj[a].append(b)
        stack = ["JFK"]
        route = []
        while stack:
            u = stack[-1]
            if adj[u]:
                stack.append(adj[u].pop())
            else:
                route.append(stack.pop())
        route.reverse()
        return route
```

## 按出发地分别排序后递归拼接欧拉通路

把每个机场的目的地单独倒序排列，每次从末尾取最小者。某机场的机票用尽时把它记到答案末尾，最后翻转。

递归先取字典序较小的边。走到死路时回退，把已经走完的尾段固定下来，其余闭合行程在回退点前拼接。这样保留能接成完整通路的最小下一站。

时间为 O(E + Σ dᵥ log(dᵥ+1))，辅助空间为 O(E)。dᵥ 是机场的出边数。相同机票各占一个位置。递归最多 E+1 层，题目限制 E 不超过 300。

### Python 3 · 对照解

```python
class Solution:
    def findItinerary(self, tickets):
        g = {}
        for a, b in tickets:
            g.setdefault(a, []).append(b)
        for dest in g.values():
            dest.sort(reverse=True)
        path = []

        def visit(u):
            dest = g.get(u)
            while dest:
                visit(dest.pop())
            path.append(u)

        visit("JFK")
        path.reverse()
        return path
```

## C++ 与 Java 的实现细节

每个机场的目的地降序排列，从尾部取出字典序最小的可用机票。走到无出边的机场时才确定它在最终路线尾部的位置，最后整体翻转。时间 O(E log E)，空间 O(E)。

### C++

```cpp
class Solution {
public:
    vector<string> findItinerary(vector<vector<string>>& tickets) {
        unordered_map<string, vector<string>> edges;
        for (auto& t : tickets)
            edges[t[0]].push_back(t[1]);
        for (auto& [_, v] : edges)
            sort(v.rbegin(), v.rend());
        vector<string> stack{"JFK"}, ans;
        while (!stack.empty()) {
            auto& next = edges[stack.back()];
            if (next.empty()) {
                ans.push_back(stack.back());
                stack.pop_back();
            } else {
                stack.push_back(next.back());
                next.pop_back();
            }
        }
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<String> findItinerary(List<List<String>> tickets) {
        Map<String, ArrayList<String>> edges = new HashMap<>();
        for (List<String> t : tickets)
            edges.computeIfAbsent(t.get(0), u -> new ArrayList<>()).add(t.get(1));
        for (var v : edges.values())
            v.sort(Collections.reverseOrder());
        Deque<String> st = new ArrayDeque<>();
        List<String> ans = new ArrayList<>();
        st.push("JFK");
        while (!st.isEmpty()) {
            var next = edges.get(st.peek());
            if (next == null || next.isEmpty())
                ans.add(st.pop());
            else
                st.push(next.remove(next.size() - 1));
        }
        Collections.reverse(ans);
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
