# 743. 网络延迟时间

[力扣中国站原题](https://leetcode.cn/problems/network-delay-time/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/network-delay-time/submissions/764156193/)已核对 56/56 个用例。运行时间 10 ms，击败 **70.64%**，内存 21 MB，击败 73.85%。 [查看同语言对比](../../官方判题.md)

求从指定起点发出信号，经过有向带权边到达全部节点的最早时间。

## 用最短路确定最后收到信号的时刻

按信号到达时间维护小顶堆，取出当前最早的节点，尝试更新出边终点的到达时刻，最后一个被确定的节点给出答案。

## 为什么成立

边权非负，堆中最小且未过期的时间不会再被未处理路径缩短。各点按最短到达时刻出堆，最大最短路就是信号传到全部节点所需时间。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def networkDelayTime(self, times, n, k):
        adj = [[] for _ in range(n + 1)]
        for a, b, t in times:
            adj[a].append((b, t))
        dist = [float("inf")] * (n + 1)
        dist[k] = 0
        pending = [(0, k)]
        remaining = n
        while pending:
            t, u = heappop(pending)
            if t != dist[u]:
                continue
            remaining -= 1
            if not remaining:
                return t
            for v, c in adj[u]:
                arrival = t + c
                if arrival < dist[v]:
                    dist[v] = arrival
                    heappush(pending, (arrival, v))
        return -1
```

时间为 O((V+E) log(V+1))，辅助空间为 O(V+E)。

## 边界与验证

一个节点可能有旧的较慢记录，需要跳过。堆空时还有未到达的节点则返回负一。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 最短路

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
