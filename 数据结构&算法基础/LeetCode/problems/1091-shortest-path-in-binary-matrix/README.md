# 1091. 二进制矩阵中的最短路径

[力扣中国站原题](https://leetcode.cn/problems/shortest-path-in-binary-matrix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

从左上角走到右下角，只能经过零格且允许斜着移动，求最短路径上的格子数。

## 按八邻域进行逐层广度优先搜索

从起点开始向八个方向同步扩展，把已经发现的格子原地标记。每次处理一整层后路径长度加一。

## 为什么成立

所有移动代价相等，第一次入队时到该格的路径已经最短。首次访问终点时的层数就是最少经过的格子数。

## Python 3 实现

```python
class Solution:
    def shortestPathBinaryMatrix(self, grid):
        n = len(grid)
        if grid[0][0] or grid[-1][-1]:
            return -1
        grid[0][0] = 1
        q = [(0, 0)]
        distance = 1
        while q:
            nxt = []
            for i, j in q:
                if i == j == n - 1:
                    return distance
                for x in range(max(0, i - 1), min(i + 2, n)):
                    for y in range(max(0, j - 1), min(j + 2, n)):
                        if grid[x][y] == 0:
                            grid[x][y] = 1
                            nxt.append((x, y))
            distance += 1
            q = nxt
        return -1
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

长度从一开始计算，单个零格的答案是一。任一端点被阻塞或搜索耗尽则返回负一。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
