# 861. 翻转矩阵后的得分

[力扣中国站原题](https://leetcode.cn/problems/score-after-flipping-matrix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

可以任意翻转整行或整列的二进制矩阵，求各行二进制值的最大总和。

## 先固定最高位，再逐列选多数

优先保证每行首位为一。此时其余位只需检查原来是否与本行首位相等，按列统计一的数量并选择数量更多的方向。

## 为什么成立

最高位权值大于其余所有位权之和，首位为零的行整体翻转必然变大。固定以后，翻转某一列不会改变其他列，每列保留更多的一即可独立达到最大贡献。

## Python 3 实现

```python
class Solution:
    def matrixScore(self, grid):
        m, n = len(grid), len(grid[0])
        ans = m << (n - 1)
        for j in range(1, n):
            ones = sum(row[j] == row[0] for row in grid)
            ans += max(ones, m - ones) << (n - 1 - j)
        return ans
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

可以只做逻辑上的行翻转而保留原矩阵。左侧最高位的贡献还要乘行数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 位运算 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
