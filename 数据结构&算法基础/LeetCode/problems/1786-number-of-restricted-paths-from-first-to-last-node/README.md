# 1786. 从第一个节点出发到最后一个节点的受限路径数

[力扣中国站原题](https://leetcode.cn/problems/number-of-restricted-paths-from-first-to-last-node/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

统计从节点一走到节点 n 且每一步到终点的最短距离严格减小的路径数。

## 从终点跑最短路并按出堆顺序统计路径

从终点运行 Dijkstra。节点第一次以最短距离出堆时，汇总所有距离比它小的邻居的路径数，同时继续松弛其他邻居。

## 为什么成立

正权最短路按距离递增确定，所有可作为下一步的邻居都已经完成计数。严格递减排除了环，逐个首步求和互不重复，终点以一条空路径为基础。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def countRestrictedPaths(self, n, edges):
        adj = [[] for _ in range(n + 1)]
        for u, v, w in edges:
            adj[u].append((v, w))
            adj[v].append((u, w))
        dist = [float("inf")] * (n + 1)
        ways = [0] * (n + 1)
        dist[n] = 0
        ways[n] = 1
        heap = [(0, n)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            total = ways[u]
            for v, w in adj[u]:
                if dist[v] < d:
                    total += ways[v]
                elif d + w < dist[v]:
                    dist[v] = d + w
                    heappush(heap, (d + w, v))
            ways[u] = total % 1000000007
            if u == 1:
                return ways[u]
```

时间为 O((m+n) log n)，辅助空间为 O(m+n)。

## 边界与验证

等距离邻居不参与计数。跳过失效的堆记录，节点一确定后即可返回。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 动态规划 · 最短路

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
