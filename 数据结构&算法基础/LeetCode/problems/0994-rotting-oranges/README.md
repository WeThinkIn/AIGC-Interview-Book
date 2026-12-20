# 994. 腐烂的橘子

[中国站原题](https://leetcode.cn/problems/rotting-oranges/) · 图论 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/rotting-oranges/submissions/764029075/)已核对 307/307 个用例。运行时间 2 ms，击败 **80.41%**，内存 19 MB，击败 85.42%。 [查看同语言对比](../../官方判题.md)

每分钟腐烂会传给上下左右相邻的新鲜橘子，求全部腐烂所需的最少时间，无法完成时返回 −1。

## 把所有初始腐烂的橘子作为同一层起点

初始扫描时把所有腐烂位置同时入队，并统计新鲜橘子数。每分钟只处理这一轮开始时的队列长度，新感染位置入队前立即改写为腐烂状态。

## 为什么成立

多源广度优先搜索按到最近起点的距离递增。首次感染一个格子的轮次就是最早到达时间。新鲜数量首次为零的时刻自然对应最晚被感染的橘子。

## Python 3

```python
from collections import deque


class Solution:
    def orangesRotting(self, grid):
        q = deque()
        fresh = minutes = 0
        rows, cols = len(grid), len(grid[0])
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                if value == 1:
                    fresh += 1
                elif value == 2:
                    q.append((i, j))
        while q and fresh:
            minutes += 1
            for _ in range(len(q)):
                i, j = q.popleft()
                for x, y in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= x < rows and 0 <= y < cols and grid[x][y] == 1:
                        grid[x][y] = 2
                        fresh -= 1
                        q.append((x, y))
        return -1 if fresh else minutes
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

初始没有新鲜橘子时返回零。队列耗尽仍有新鲜橘子表示存在无法触达的区域。代码会修改网格。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 岛屿数量](../0200-number-of-islands/README.md) · [下一题 · 课程表](../0207-course-schedule/README.md)
