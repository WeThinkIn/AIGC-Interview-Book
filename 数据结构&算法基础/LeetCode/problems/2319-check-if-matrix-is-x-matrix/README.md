# 2319. 判断矩阵是否是一个 X 矩阵

[力扣中国站原题](https://leetcode.cn/problems/check-if-matrix-is-x-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

判断一个方阵的两条对角线是否全部非零，其余格子是否全部为零。

## 逐格比较非零性与对角线条件

逐个坐标判断行列相等或行列之和等于 n−1，再将这个布尔结果和格子值是否非零作比较。

## 为什么成立

两个坐标关系恰好描述两条对角线的并集。每格非零状态与该集合的成员关系相同，就是全部要求同时成立。

## Python 3 实现

```python
class Solution:
    def checkXMatrix(self, grid):
        n = len(grid)
        return all(
            bool(x) == (i == j or i + j == n - 1)
            for i, row in enumerate(grid)
            for j, x in enumerate(row)
        )
```

时间为 O(n²)，辅助空间为 O(1)。

## 边界与验证

奇数阶方阵的中心位于两条对角线上，用逻辑或可将其当作一个位置检查。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
