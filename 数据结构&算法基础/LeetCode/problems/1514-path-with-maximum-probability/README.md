# 1514. 概率最大的路径

[力扣中国站原题](https://leetcode.cn/problems/path-with-maximum-probability/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在无向图中寻找从起点到终点的最大成功概率，路径概率为各边概率的乘积。

## 按路径成功概率从高到低扩展

按负概率建立小根堆，保存到每个顶点的当前最高概率。取出最佳有效候选后尝试更新所有邻居。

## 为什么成立

所有边的概率介于零和一之间，延长路径不会提高概率。队首有效状态的概率已无法被其他尚未扩展的路径超过，因此可以在首次取出终点时结束。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def maxProbability(self, n, edges, succProb, start_node, end_node):
        g = [[] for _ in range(n)]
        for (a, b), p in zip(edges, succProb):
            g[a].append((b, p))
            g[b].append((a, p))
        best = [0.0] * n
        best[start_node] = 1.0
        q = [(-1.0, start_node)]
        while q:
            val, u = heappop(q)
            chance = -val
            if chance < best[u]:
                continue
            if u == end_node:
                return chance
            for v, p in g[u]:
                new = chance * p
                if new > best[v]:
                    best[v] = new
                    heappush(q, (-new, v))
        return 0.0
```

时间为 O(n+e log(e+1))，辅助空间为 O(n+e)。

## 边界与验证

没有连通路径或所有可用路径都包含零概率边时答案为零。相同顶点的过期候选要跳过。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 最短路 · Dijkstra 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
