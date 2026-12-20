# 2503. 矩阵查询可获得的最大分数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-points-from-grid-queries/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从左上角出发，只能在值严格低于查询值的格子上得分和继续移动，求每个查询能访问的最多不同格子数。

## 按查询门槛递增扩展可达格子的边界

将查询按阈值升序处理，小根堆保存已可达区域的外沿候选。只要最小候选低于当前门槛就取出、计分并把未发现的邻居入堆。保留尚未能通过的位置供更大查询使用。

## 为什么成立

门槛变大时可达区域只会扩大。若还有可访问但未计分的格子，其路径上第一个未处理格一定处在堆中且值低于门槛。因此堆顶不再满足条件时已恰好遍历全部可达格子。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def maxPoints(self, grid, queries):
        m, n = len(grid), len(grid[0])
        heap = [(grid[0][0], 0, 0)]
        grid[0][0] = 0
        counts = [0] * len(queries)
        score = 0
        for p in sorted(range(len(queries)), key=queries.__getitem__):
            limit = queries[p]
            while heap and heap[0][0] < limit:
                value, i, j = heappop(heap)
                score += 1
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b]:
                        heappush(heap, (grid[a][b], a, b))
                        grid[a][b] = 0
            counts[p] = score
        return counts
```

时间为 O(mn log(mn) + q log q)，辅助空间为 O(mn + q)。

## 边界与验证

必须严格小于查询值。题面格子都为正，可以在原网格用零标记已入堆位置，避免同一格重复入堆。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 并查集 · 数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
