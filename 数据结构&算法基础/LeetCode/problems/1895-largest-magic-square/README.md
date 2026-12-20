# 1895. 最大的幻方

[力扣中国站原题](https://leetcode.cn/problems/largest-magic-square/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求所有行、列和两条对角线的和都相同的最大正方形子矩阵边长。

## 用四个方向的前缀和筛选最大幻方

按行、列和两个对角线方向预处理前缀和。从大边长开始枚举左上角，先检查两条对角线，再与每行每列的区间和比较。

## 为什么成立

前缀差可以常数时间算出任一候选中的整条线段和。全部线段与主对角线相等正好满足定义，按边长降序第一个符合条件的就是最大幻方。

## Python 3 实现

```python
class Solution:
    def largestMagicSquare(self, grid):
        m, n = len(grid), len(grid[0])
        rs = [[0] * (n + 1) for _ in range(m)]
        cs = [[0] * n for _ in range(m + 1)]
        diag = [[0] * (n + 1) for _ in range(m + 1)]
        anti = [[0] * (n + 1) for _ in range(m + 1)]
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                rs[i][j + 1] = rs[i][j] + x
                cs[i + 1][j] = cs[i][j] + x
                diag[i + 1][j + 1] = diag[i][j] + x
                anti[i + 1][j] = anti[i][j + 1] + x
        for d in range(min(m, n), 1, -1):
            for i in range(m - d + 1):
                for j in range(n - d + 1):
                    s = diag[i + d][j + d] - diag[i][j]
                    if anti[i + d][j] - anti[i][j + d] != s:
                        continue
                    if all(
                        rs[i + k][j + d] - rs[i + k][j]
                        == s
                        == cs[i + d][j + k] - cs[i][j + k]
                        for k in range(d)
                    ):
                        return d
        return 1
```

时间为 O(mn·min(m,n)²) 最坏，辅助空间为 O(mn)。

## 边界与验证

幻方不要求各格互不相同。任意单个格子都符合条件，因此最少返回一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
