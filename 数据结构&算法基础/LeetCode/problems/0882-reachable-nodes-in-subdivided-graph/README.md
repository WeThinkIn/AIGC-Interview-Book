# 882. 细分图中的可到达节点

[力扣中国站原题](https://leetcode.cn/problems/reachable-nodes-in-subdivided-graph/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每条边增加若干中间节点，求从零号点走给定步数以内能到达多少个不同节点。

## 把细分链压成带权边后从两端计数

对原图做最短路，把每条含 c 个中间点的边权改为 c+1。统计可达原点后，再按两端剩余步数累加每条边上能覆盖的中间点数量。

## 为什么成立

要进入一条细分链必先到达它的一端。两端分别能覆盖连续的前缀和后缀，合并后的大小等于两端剩余步数之和与中间点总数的较小值。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def reachableNodes(self, edges, maxMoves, n):
        adj = [[] for _ in range(n)]
        for a, b, count in edges:
            adj[a].append((b, count + 1))
            adj[b].append((a, count + 1))
        dist = [maxMoves + 1] * n
        dist[0] = 0
        q = [(0, 0)]
        while q:
            d, u = heappop(q)
            if d != dist[u]:
                continue
            for v, w in adj[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    heappush(q, (d + w, v))
        left = [max(0, maxMoves - d) for d in dist]
        answer = sum(d <= maxMoves for d in dist)
        for u, v, c in edges:
            answer += min(c, left[u] + left[v])
        return answer
```

时间为 O((V+E) log(V+1))，辅助空间为 O(V+E)。

## 边界与验证

剩余步数恰好为零的原节点本身也可达，但不能再贡献中间点。不可达一侧的贡献记零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 最短路 · Dijkstra 算法 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
