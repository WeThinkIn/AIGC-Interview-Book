# 3988. 创建一个恰好有 K 条路径的网格图 I

[力扣中国站原题](https://leetcode.cn/problems/create-grid-with-exactly-k-paths-i/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

构造只能向右或向下移动的障碍网格，使从左上到右下恰好有 k 条路径，k 不超过四。

## 用两行小矩形产生指定路径数，再延长唯一出口

空网格路径数由组合数给出，若小于 k 就无解。两行 k 列的矩形有 k 种向下位置，转置后同样成立。剩下的特例是在三乘三中构造四条路径，封住右上和左下即可。

## 为什么成立

三乘三空网格有六条路径，经过两个对角障碍的各有一条且不重叠。核心区域之外只留从其右下角延伸到终点的单通道，因此不会改变路径总数。

## Python 3 实现

```python
from math import comb


class Solution:
    def createGrid(self, m, n, k):
        if comb(m + n - 2, m - 1) < k:
            return []
        grid = [["#"] * n for _ in range(m)]
        if k == 1:
            h = w = 1
        elif n >= k:
            h, w = 2, k
        elif m >= k:
            h, w = k, 2
        else:
            h = w = 3
        for i in range(h):
            for j in range(w):
                grid[i][j] = "."
        if h == w == 3:
            grid[0][2] = grid[2][0] = "#"
        for j in range(w - 1, n):
            grid[h - 1][j] = "."
        for i in range(h - 1, m):
            grid[i][n - 1] = "."
        return ["".join(row) for row in grid]
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

一条路径只需单格核心。若只有一行或一列，空网格的组合数上界已经能排除其余要求。

本地通过 3 组公开输入和 400 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 组合数学 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
