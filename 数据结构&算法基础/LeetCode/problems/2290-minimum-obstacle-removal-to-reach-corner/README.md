# 2290. 到达角落需要移除障碍物的最小数目

[力扣中国站原题](https://leetcode.cn/problems/minimum-obstacle-removal-to-reach-corner/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

从网格左上走到右下，可花一次代价移除一块障碍，求最少移除数量。

## 进入空地放队首，进入障碍放队尾

把进入空格和障碍的代价分别设为零和一。使用双端队列，遇到空地立即压到队首，遇到障碍就带着多一次的代价加入队尾。

## 为什么成立

双端队列按非递减代价取出状态，因为新的代价只可能与当前相等或多一。本题进入同一格的代价与来向无关，首次发现它的前驱已经具有最低代价，故入队时即可标记。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minimumObstacles(self, grid):
        m, n = len(grid), len(grid[0])
        q = deque([(0, 0, 0)])
        seen = [bytearray(n) for _ in range(m)]
        seen[0][0] = 1
        while q:
            i, j, cost = q.popleft()
            if i == m - 1 and j == n - 1:
                return cost
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                    seen[x][y] = 1
                    if grid[x][y]:
                        q.append((x, y, cost + 1))
                    else:
                        q.appendleft((x, y, cost))
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

起点和终点均为空地。若各个来向的边权不相同，就需要改用距离松弛，不能套用这里的首次入队标记。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
