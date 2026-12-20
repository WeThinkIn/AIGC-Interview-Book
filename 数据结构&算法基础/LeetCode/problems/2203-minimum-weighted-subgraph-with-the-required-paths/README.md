# 2203. 包含要求路径的最小带权子图

[力扣中国站原题](https://leetcode.cn/problems/minimum-weighted-subgraph-with-the-required-paths/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

在有向正权图中选择边，使两个出发点都能到达同一终点，并让所选边的总权重最小。

## 三次最短路枚举汇合点

从两个起点分别求单源最短距离，再反转所有边从终点求一次。逐点计算两条到达该点的最短路和从此点到终点的最短路之和。

## 为什么成立

最优子图里的两条路可以从第一次相遇处共用一条后缀，删去另一路的冗余边不会增加费用。三段换成最短路的和不超过原费用。反过来任一候选三段的并集都合法，实际边权和至多等于候选值。

## Python 3 实现

```python
from heapq import heappop, heappush
from math import inf


class Solution:
    def minimumWeight(self, n, edges, src1, src2, dest):
        adj = [[] for _ in range(n)]
        rev = [[] for _ in range(n)]
        for x, y, w in edges:
            adj[x].append((y, w))
            rev[y].append((x, w))

        def distances(graph, start):
            d = [inf] * n
            d[start] = 0
            q = [(0, start)]
            while q:
                cost, u = heappop(q)
                if cost != d[u]:
                    continue
                for v, w in graph[u]:
                    alt = cost + w
                    if alt < d[v]:
                        d[v] = alt
                        heappush(q, (alt, v))
            return d

        a = distances(adj, src1)
        if a[dest] == inf:
            return -1
        b = distances(adj, src2)
        if b[dest] == inf:
            return -1
        c = distances(rev, dest)
        return min(x + y + z for x, y, z in zip(a, b, c))
```

时间为 O(n + m log(m+1))，辅助空间为 O(n + m)。

## 边界与验证

汇合点可为任一起点或终点。任一起点到不了终点时无解，保留平行边也不影响最短路。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 最短路 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
