# 2039. 网络空闲的时刻

[力扣中国站原题](https://leetcode.cn/problems/the-time-when-the-network-becomes-idle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每个节点向主服务器发消息并在收到首次回复前周期性重发，求网络首次完全空闲的时刻。

## 从主服务器分层计算最后一条回复的到达时间

从零号节点做广度优先搜索，最短距离的两倍即首个回复时刻 r。重发间隔为 p 时，最后一次发信是严格小于 r 的最大 p 的倍数，再加往返用时。

## 为什么成立

收到回复时已无需重发，所有同一来源的消息往返时间相同，因此最后发送的也最晚结束。所有节点的最后结束时间取最大值再加一就是空闲时刻。

## Python 3 实现

```python
from collections import deque


class Solution:
    def networkBecomesIdle(self, edges, patience):
        n = len(patience)
        adj = [[] for _ in patience]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        dist = [-1] * n
        dist[0] = 0
        q = deque([0])
        last = 0
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] >= 0:
                    continue
                dist[v] = dist[u] + 1
                q.append(v)
                r = dist[v] * 2
                p = patience[v]
                last = max(last, (r - 1) // p * p + r)
        return last + 1
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

主节点不参与重发。回复时刻恰好是间隔倍数时，应用 r−1 计算最后一次发送。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
