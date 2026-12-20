# 542. 01 矩阵

[力扣中国站原题](https://leetcode.cn/problems/01-matrix/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/01-matrix/submissions/764161298/)已核对 50/50 个用例。运行时间 31 ms，击败 **100.00%**，内存 21.1 MB，击败 91.44%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 正反两趟扫描传播最近零的距离

第一遍从左上向右下，用上方和左侧距离更新。第二遍反向扫描，再用下方和右侧距离改进，不维护额外的广搜队列。

没有障碍时到任何零都有一条最短路径可由先向右或向下、再向左或向上的两段组成。两趟扫描依次传播这两段上的距离，每次转移又对应真实相邻边。

时间为 O(mn)，辅助空间为 O(1)，不计输出矩阵。零格距离不变。非零格的最小距离是一，第二趟中已为一的位置无需再更新。

```python
class Solution:
    def updateMatrix(self, mat):
        m, n = len(mat), len(mat[0])
        inf = m + n
        dist = [[0] * n for _ in range(m)]
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                if x:
                    a = dist[i - 1][j] if i else inf
                    b = dist[i][j - 1] if j else inf
                    dist[i][j] = min(a, b) + 1
        for i in range(m - 1, -1, -1):
            row = dist[i]
            for j in range(n - 1, -1, -1):
                if row[j] > 1:
                    if i + 1 < m and dist[i + 1][j] + 1 < row[j]:
                        row[j] = dist[i + 1][j] + 1
                    if j + 1 < n and row[j + 1] + 1 < row[j]:
                        row[j] = row[j + 1] + 1
        return dist
```

## 边界与验证

只有一个零且它位于角落时，最远格的距离是 m+n−2。初始值不能用零，否则无法区分源点和未访问格。

本地通过 2 组公开输入和 150 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
