# 2577. 在网格图中访问一个格子的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-visit-a-cell-in-a-grid/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每秒必须走到相邻格，且到达时刻不得早于格子门槛，求最早到达右下角的时间。

## 按最早到达时间扩展，借往返补齐等待

检查第一步是否走得出去，再按最早到达时刻用小根堆扩展。若邻格尚未开放，就沿已经走过的边往返，直到能以正确的奇偶性进入。

## 为什么成立

棋盘上任一格的到达时刻奇偶性固定。所有能进入同一格的前驱都有相同奇偶性，允许的最早进入时间随前驱时刻单调不减。因此第一个出堆的相邻前驱已经给出最优进入时间，可在入堆时标记。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def minimumTime(self, grid):
        if min(grid[0][1], grid[1][0]) > 1:
            return -1
        m, n = len(grid), len(grid[0])
        seen = [bytearray(n) for _ in range(m)]
        seen[0][0] = 1
        q = [(0, 0, 0)]
        while q:
            t, i, j = heappop(q)
            if i == m - 1 and j == n - 1:
                return t
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and not seen[a][b]:
                    seen[a][b] = 1
                    nxt = t + 1
                    gate = grid[a][b]
                    if nxt < gate:
                        nxt = gate + ((gate - nxt) & 1)
                    heappush(q, (nxt, a, b))
        return -1
```

时间为 O(mn log(mn))，辅助空间为 O(mn)。

## 边界与验证

起点没有来路，两个邻格都无法在第一秒进入时直接返回负一。能够出发后，每次往返恰好消耗两秒。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
