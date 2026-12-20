# 1926. 迷宫中离入口最近的出口

[力扣中国站原题](https://leetcode.cn/problems/nearest-exit-from-entrance-in-maze/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

在迷宫中沿四邻空格前进，求从入口走到其他边界出口的最短步数。

## 从入口分层搜索第一个可达的边界空格

先将入口标为已访问，再按步数递增扩展。第一次发现未访问的边界空格时直接返回步数，否则将新空格加入队列。

## 为什么成立

每次移动的代价均为一，广度优先搜索按最短步数处理节点。首个被发现的出口必然处在所有可达出口的最浅层。

## Python 3 实现

```python
from collections import deque


class Solution:
    def nearestExit(self, maze, entrance):
        m, n = len(maze), len(maze[0])
        x, y = entrance
        q = deque([(x, y, 0)])
        maze[x][y] = "+"
        while q:
            i, j, d = q.popleft()
            for a, b in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and maze[a][b] == ".":
                    if a == 0 or a == m - 1 or b == 0 or b == n - 1:
                        return d + 1
                    maze[a][b] = "+"
                    q.append((a, b, d + 1))
        return -1
```

时间为 O(mn)，辅助空间为 O(mn) 最坏，复用网格标记。

## 边界与验证

入口本身即使在边界上也不算出口。搜索耗尽后返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
