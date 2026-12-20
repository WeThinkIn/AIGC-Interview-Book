# 1380. 矩阵中的幸运数

[力扣中国站原题](https://leetcode.cn/problems/lucky-numbers-in-a-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

在元素互异的矩阵中找出本行最小、同时又是本列最大的数。

## 只检查最大的行最小值

取所有行最小值中的最大者，定位其所在列，检查该列是否有更大的元素。

## 为什么成立

若某数是幸运数，它所在列的其他元素均不大于它，而每行最小值又不大于该行在此列的元素。因此该数一定是最大的行最小值。

## Python 3 实现

```python
class Solution:
    def luckyNumbers(self, matrix):
        v = max(map(min, matrix))
        row = next(row for row in matrix if min(row) == v)
        j = row.index(v)
        return [v] if all(r[j] <= v for r in matrix) else []
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

题目保证元素互异，候选唯一。候选若未通过列检查，答案为空。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
