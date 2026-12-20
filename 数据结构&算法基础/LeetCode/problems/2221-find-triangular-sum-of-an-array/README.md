# 2221. 数组的三角和

[力扣中国站原题](https://leetcode.cn/problems/find-triangular-sum-of-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

反复用相邻两个数之和的个位覆盖上一行，直到只剩一个数字，求最终结果。

## 按二项式系数累计每个数的贡献

把每轮左右相邻项相加的过程展开，第 i 个初始数的系数是 n−1 选 i。用相邻组合数的递推式精确算出系数，每次贡献只保留个位。

## 为什么成立

每下一层，系数来自上层相邻两项相加，与杨辉三角的递推完全相同。加法和乘法可以在模十下累加，最后一项就等于全部带权贡献之和的个位。

## Python 3 实现

```python
class Solution:
    def triangularSum(self, nums):
        n = len(nums) - 1
        coef = 1
        total = 0
        for i, x in enumerate(nums):
            total += x * (coef % 10)
            coef = coef * (n - i) // (i + 1)
        return total % 10
```

时间为 O(n) 次大整数运算，辅助空间为 O(n) 位。

## 边界与验证

模十时不能随意除以非互质数，组合数递推用精确整数先乘再整除。单个数字的系数是一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 组合数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
