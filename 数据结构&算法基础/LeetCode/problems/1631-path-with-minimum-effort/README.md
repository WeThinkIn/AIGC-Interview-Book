# 1631. 最小体力消耗路径

[力扣中国站原题](https://leetcode.cn/problems/path-with-minimum-effort/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

从网格左上走到右下，最小化整条路径中相邻格高度差的最大值。

## 用路径最大边权替代最短路的加法

以到达每格所需的最小体力为键运行 Dijkstra，走下一条边时用已有体力和新高度差两者的较大值更新。

## 为什么成立

路径延伸后最大高度差不会减小，因此当前堆中代价最小的有效节点无法通过未处理路径进一步降低，满足逐点确定的条件。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def minimumEffortPath(self, heights):
        m, n = len(heights), len(heights[0])
        cost = [[float("inf")] * n for _ in range(m)]
        cost[0][0] = 0
        q = [(0, 0, 0)]
        while q:
            c, i, j = heappop(q)
            if c != cost[i][j]:
                continue
            if i == m - 1 and j == n - 1:
                return c
            h = heights[i][j]
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= u < m and 0 <= v < n:
                    val = max(c, abs(h - heights[u][v]))
                    if val < cost[u][v]:
                        cost[u][v] = val
                        heappush(q, (val, u, v))
```

时间为 O(mn log(mn+1))，辅助空间为 O(mn)。

## 边界与验证

一个格子无需移动，代价为零。允许绕行，不能只考虑向右和向下。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
