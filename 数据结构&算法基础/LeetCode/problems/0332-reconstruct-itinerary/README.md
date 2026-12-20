# 332. 重新安排行程

[力扣中国站原题](https://leetcode.cn/problems/reconstruct-itinerary/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/reconstruct-itinerary/submissions/764146100/)已核对 82/82 个用例。运行时间 3 ms，击败 **74.68%**，内存 19.8 MB，击败 46.43%。 [查看同语言对比](../../官方判题.md)

从 JFK 出发，每张机票恰好使用一次，返回字典序最小的可行行程。

## 按字典序寻找欧拉路径并逆序写回

把出航地的目的地按逆字典序存入列表，每次弹出最小目的地继续。没有剩余航班时将当前机场写入结果，最后整体翻转。

## 为什么成立

走到无路可走的机场时，它只能放在当前剩余行程的尾部。回溯会将尚未用完的环插入前方，使较小的可继续分支优先，并把提前走入的死路留到最后。

## Python 3 实现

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

时间为 O(E log E)，E 为机票数，辅助空间为 O(E)。

## 对照实现 · 按出发地分别排序后递归拼接欧拉通路

把每个机场的目的地单独倒序排列，每次从末尾取最小者。某机场的机票用尽时把它记到答案末尾，最后翻转。

递归先取字典序较小的边。走到死路时回退，把已经走完的尾段固定下来，其余闭合行程在回退点前拼接。这样保留能接成完整通路的最小下一站。

时间为 O(E + Σ dᵥ log(dᵥ+1))，辅助空间为 O(E)。dᵥ 是机场的出边数。相同机票各占一个位置。递归最多 E+1 层，题目限制 E 不超过 300。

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

## 边界与验证

同一对城市之间可能有多张机票，邻接表必须保留重复项。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 图 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
