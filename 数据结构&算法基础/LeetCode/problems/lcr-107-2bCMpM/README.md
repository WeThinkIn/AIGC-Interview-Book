# LCR 107. 01 矩阵

[力扣中国站原题](https://leetcode.cn/problems/2bCMpM/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定零一矩阵，求各格到最近零格的最少四邻移动次数。

## 所有零格同时作为搜索起点

把所有零格的距离置为零并全部入队。其他位置初始为 −1，表示尚未访问。逐个扩展队首，首次发现邻居时写入当前距离加一。

## 为什么成立

每条边长度为一，所有源点同时入队使队列按到最近源点的距离递增。格子首次被访问时，任何更短路径的前驱都应已被处理。

## Python 3 实现

```python
from collections import deque


class Solution:
    def updateMatrix(self, mat: list[list[int]]) -> list[list[int]]:
        rows, cols = len(mat), len(mat[0])
        dist = [[-1] * cols for _ in mat]
        queue = deque()
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                if x == 0:
                    dist[i][j] = 0
                    queue.append((i, j))
        while queue:
            r, c = queue.popleft()
            for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= i < rows and 0 <= j < cols and dist[i][j] == -1:
                    dist[i][j] = dist[r][c] + 1
                    queue.append((i, j))
        return dist
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

只有一个零且它位于角落时，最远格的距离是 m+n−2。初始值不能用零，否则无法区分源点和未访问格。

本地通过 2 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
