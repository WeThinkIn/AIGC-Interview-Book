# 2699. 修改图中的边权

[力扣中国站原题](https://leetcode.cn/problems/modify-graph-edge-weights/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2601-2700.md)

无向图中一部分边的权重尚未确定。为它们赋合法正整数，使两点间的最短距离恰好为给定目标。

## 用到终点的最短距离下界确定可调边权

先把未知边视为一，从终点求出每个点到终点的最短下界。再从起点运行 Dijkstra，首次从已定距离点经过未知边时，用目标减去当前距离和邻点下界，取不小于一的最小边权。

## 为什么成立

未知边一旦从较近端赋值，沿它到终点的路径就不会短于目标。向反方向走也不会形成更短的最短路。沿一条原下界最短路继续推进，前缀距离加剩余下界始终不超过目标。若最终仍短于目标，则存在完全由固定边构成的过短路径。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def modifiedGraphEdges(self, n, edges, source, destination, target):
        graph = [[] for _ in range(n)]
        for i, (a, b, w) in enumerate(edges):
            graph[a].append((b, i))
            graph[b].append((a, i))

        def distances(start, lower=None):
            dist = [float("inf")] * n
            dist[start] = 0
            q = [(0, start)]
            while q:
                cost, u = heappop(q)
                if cost != dist[u]:
                    continue
                for v, i in graph[u]:
                    w = edges[i][2]
                    if w < 0:
                        if lower is None:
                            w = 1
                        else:
                            w = max(1, target - cost - lower[v])
                            edges[i][2] = w
                    if cost + w < dist[v]:
                        dist[v] = cost + w
                        heappush(q, (dist[v], v))
            return dist

        lower = distances(destination)
        if lower[source] > target:
            return []
        actual = distances(source, lower)
        return edges if actual[destination] == target else []
```

时间为 O((n+E) log n)，辅助空间为 O(n+E)。

## 边界与验证

邻接表同步引用同一个边编号，不能给一条无向边的两个方向分配不同权值。题目保证连通，遍历到结束可给全部边赋值。

本地通过 3 组公开输入和 600 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 最短路 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
