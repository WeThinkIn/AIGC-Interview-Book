# 2065. 最大化一张图中的路径价值

[力扣中国站原题](https://leetcode.cn/problems/maximum-path-quality-of-a-graph/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

从零号点出发在规定时间内返回，节点可重复经过但价值只计一次，求最大总价值。

## 用最短返回时间剪枝限时闭合路径搜索

先从零号点计算最短距离。搜索每一步时只选择仍来得及返回的邻居，用路径上的访问次数控制首次计分与离开时恢复。

## 为什么成立

无向图中最短距离也是从该点回到起点的最低耗时，连最短返回都无法满足的分支必定无效。其余选择均被探索，只在回到零号点时记录真实可行的得分。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def maximalPathQuality(self, values, edges, maxTime):
        adj = [[] for _ in values]
        for u, v, t in edges:
            adj[u].append((v, t))
            adj[v].append((u, t))
        dist = [maxTime + 1] * len(values)
        dist[0] = 0
        q = [(0, 0)]
        while q:
            d, u = heappop(q)
            if d != dist[u]:
                continue
            for v, t in adj[u]:
                if d + t < dist[v]:
                    dist[v] = d + t
                    heappush(q, (d + t, v))
        seen = bytearray(len(values))
        seen[0] = 1
        best = values[0]

        def walk(u, left, total):
            nonlocal best
            if u == 0 and total > best:
                best = total
            for v, t in adj[u]:
                if t + dist[v] <= left:
                    extra = 0 if seen[v] else values[v]
                    seen[v] += 1
                    walk(v, left - t, total + extra)
                    seen[v] -= 1

        walk(0, maxTime, values[0])
        return best
```

时间为 O((n+m) log(n+1)+4^D)，D 为最多移动步数，至多十，辅助空间为 O(n+m+D)。

## 边界与验证

允许多次回到起点后再出发。没有可用边时，只停留在起点也能获得起点价值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
