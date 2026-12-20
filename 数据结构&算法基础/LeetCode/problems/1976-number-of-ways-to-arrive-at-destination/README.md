# 1976. 到达目的地的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-arrive-at-destination/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

求无向正权图中从零号路口到末号路口的不同最短路径数量。

## 在 Dijkstra 松弛时同步维护最短路径条数

从起点运行 Dijkstra。经当前点发现更短距离时覆盖旧计数，发现同样短的路线时将当前点的方案数加到目标点。

## 为什么成立

所有边权为正，每条最短路径的最后一个前驱都比终点更早确定。按最后一条边分类，方案互不重复。节点以最短距离出堆时，其全部前驱均已贡献完毕。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def countPaths(self, n, roads):
        adj = [[] for _ in range(n)]
        for x, y, w in roads:
            adj[x].append((y, w))
            adj[y].append((x, w))
        dist = [float("inf")] * n
        dist[0] = 0
        count = [0] * n
        count[0] = 1
        heap = [(0, 0)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            if u == n - 1:
                return count[u]
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    count[v] = count[u]
                    heappush(heap, (nd, v))
                elif nd == dist[v]:
                    count[v] = (count[v] + count[u]) % 1000000007
```

时间为 O((n+m) log(n+1))，辅助空间为 O(n+m)。

## 边界与验证

起点到自身有一条空路径。丢弃过期堆元素，避免从相同节点重复传播。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 动态规划 · 最短路

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
