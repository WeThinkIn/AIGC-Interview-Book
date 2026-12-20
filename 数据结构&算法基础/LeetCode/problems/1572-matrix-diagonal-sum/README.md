# 1572. 矩阵对角线元素的和

[力扣中国站原题](https://leetcode.cn/problems/matrix-diagonal-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

求方阵两条对角线上所有不同位置的元素之和。

## 逐行取两条对角线并修正中心

对第 i 行加上下标 i 和 n−1−i 两列的值。若边长为奇数，再将中心元素扣除一次。

## 为什么成立

两条对角线同一行的列号相等恰好要求 2i=n−1，只有奇数阶方阵的中心满足。其他每个对角元素都只加一次。

## Python 3 实现

```python
class Solution:
    def diagonalSum(self, mat):
        n = len(mat)
        ans = sum(row[i] + row[n - 1 - i] for i, row in enumerate(mat))
        return ans - (mat[n // 2][n // 2] if n % 2 else 0)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

一阶矩阵的唯一元素被加两次再减一次，结果仍是自身。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
