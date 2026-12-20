# 1368. 使网格图至少有一条有效路径的最小代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-make-at-least-one-valid-path-in-a-grid/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每格标有一个方向，求让左上角能沿箭头到达右下角所需的最少修改次数。

## 把箭头修改转成零一最短路

沿当前箭头走代价为零，走其他方向代价为一。使用双端队列，零代价的松弛放队首，单位代价放队尾。

## 为什么成立

队列按距离分层弹出有效状态，第一次确定终点时已是最小代价。最短路径能去掉重复顶点形成的环，因此每个格子的方向至多改一次。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minCost(self, grid):
        m, n = len(grid), len(grid[0])
        dist = [[m * n] * n for _ in range(m)]
        dist[0][0] = 0
        q = deque([(0, 0, 0)])
        while q:
            cost, i, j = q.popleft()
            if cost != dist[i][j]:
                continue
            if i == m - 1 and j == n - 1:
                return cost
            for d, (u, v) in enumerate(
                ((i, j + 1), (i, j - 1), (i + 1, j), (i - 1, j)), 1
            ):
                if 0 <= u < m and 0 <= v < n:
                    price = int(grid[i][j] != d)
                    if cost + price < dist[u][v]:
                        dist[u][v] = cost + price
                        if price:
                            q.append((cost + 1, u, v))
                        else:
                            q.appendleft((cost, u, v))
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

箭头指向矩阵外时不能直接走出。单格矩阵的起点就是终点，答案为零。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
