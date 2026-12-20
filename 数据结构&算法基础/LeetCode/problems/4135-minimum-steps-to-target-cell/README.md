# 4135. 到达目标单元格的最少步数

[力扣中国站原题](https://leetcode.cn/problems/minimum-steps-to-target-cell/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

从网格外经过开放边进入，再沿可通行的相邻边到达目标，求最少步数。

## 从目标反向寻找最近的出口

把目标放在第 0 层，按上、右、下、左对应的 1、2、4、8 检查开放位。逐层扩展，首次沿开放边走到网格外时返回当前层数加一。

## 为什么成立

题目保证每条公共边在两端开闭相同。每条进入目标的路线都能反走，且步数相同。广度优先搜索按距离递增访问，所以首个越界步骤给出最短距离。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minStepsToTarget(self, grid: list[list[int]], target: list[int]) -> int:
        rows, cols = len(grid), len(grid[0])
        seen = [bytearray(cols) for _ in range(rows)]
        x, y = target
        seen[x][y] = 1
        queue = deque([(x, y)])
        step = 0
        directions = ((1, -1, 0), (2, 0, 1), (4, 1, 0), (8, 0, -1))
        while queue:
            step += 1
            for _ in range(len(queue)):
                i, j = queue.popleft()
                for bit, di, dj in directions:
                    if not (grid[i][j] & bit):
                        continue
                    r, c = i + di, j + dj
                    if not (0 <= r < rows and 0 <= c < cols):
                        return step
                    if not seen[r][c]:
                        seen[r][c] = 1
                        queue.append((r, c))
        return -1
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

目标位于边界仍要检查朝外的开放位。只有一个格子时，掩码为 0 返回 −1，掩码为 1 返回 1。

本地通过 3 组公开输入和 400 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
