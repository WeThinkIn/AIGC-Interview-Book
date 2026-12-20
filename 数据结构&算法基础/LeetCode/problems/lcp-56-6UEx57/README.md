# LCP 56. 信物传送

[力扣中国站原题](https://leetcode.cn/problems/6UEx57/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

经过某格时可以临时改变传送方向，求从起点到终点最少需要改变几次。

## 顺传送带走零代价边，改向走一代价边

从当前格向四个邻格连有向边，方向一致时权重为零，其他方向为一。用双端队列求 0–1 最短路，零代价松弛放队首，一代价松弛放队尾。

## 为什么成立

队列中待扩展的有效距离始终只相差至多一，且较小的在前。每次取出最小有效距离，终点首次这样出队时就得到最少施法次数。

## Python 3 实现

```python
from collections import deque


class Solution:
    def conveyorBelt(self, matrix: list[str], start: list[int], end: list[int]) -> int:
        h, w = len(matrix), len(matrix[0])
        sr, sc = start
        er, ec = end
        dist = [[h * w] * w for _ in matrix]
        dist[sr][sc] = 0
        queue = deque([(0, sr, sc)])
        while queue:
            cost, r, c = queue.popleft()
            if cost != dist[r][c]:
                continue
            if r == er and c == ec:
                return cost
            for dr, dc, sign in ((-1, 0, "^"), (1, 0, "v"), (0, 1, ">"), (0, -1, "<")):
                i, j = r + dr, c + dc
                if 0 <= i < h and 0 <= j < w:
                    change = sign != matrix[r][c]
                    alt = cost + change
                    if alt < dist[i][j]:
                        dist[i][j] = alt
                        if change:
                            queue.append((alt, i, j))
                        else:
                            queue.appendleft((alt, i, j))
        return -1
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

代价由出发格的箭头决定。起点等于终点时无需移动，零代价环上也只有严格改善距离才再次入队。

本地通过 3 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
