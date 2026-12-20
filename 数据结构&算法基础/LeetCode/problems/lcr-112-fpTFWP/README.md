# LCR 112. 矩阵中的最长递增路径

[力扣中国站原题](https://leetcode.cn/problems/fpTFWP/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

沿上下左右严格递增地移动，求网格中的最长路径长度。

## 从局部最大值开始逐层移除网格中的点

把每个格子指向更大的相邻格子，统计剩余出边数。从所有出度为零的位置开始，每轮移除这一层并更新较小邻居的出度。

## 为什么成立

沿边数值严格上升，所以图没有环。一个位置被移除的轮数恰好比所有更大邻居的最大轮数多一，正是从这里出发的最长路径长度。

## Python 3 实现

```python
class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        degree = [[0] * n for _ in range(m)]
        layer = []

        def near(i, j):
            if i:
                yield i - 1, j
            if i + 1 < m:
                yield i + 1, j
            if j:
                yield i, j - 1
            if j + 1 < n:
                yield i, j + 1

        for i in range(m):
            for j in range(n):
                d = sum(matrix[u][v] > matrix[i][j] for u, v in near(i, j))
                degree[i][j] = d
                if d == 0:
                    layer.append((i, j))
        length = 0
        while layer:
            length += 1
            following = []
            for i, j in layer:
                for u, v in near(i, j):
                    if matrix[u][v] < matrix[i][j]:
                        degree[u][v] -= 1
                        if not degree[u][v]:
                            following.append((u, v))
            layer = following
        return length
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

相等的格子不能互相转移。分层处理可避免长路径引发递归深度问题。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
