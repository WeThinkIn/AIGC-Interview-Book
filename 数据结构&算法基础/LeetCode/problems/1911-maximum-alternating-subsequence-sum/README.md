# 1911. 最大交替子序列和

[力扣中国站原题](https://leetcode.cn/problems/maximum-alternating-subsequence-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从正整数数组中选择子序列，使按正、负交替相加的结果最大。

## 首项加上所有相邻正向增量

先计入第一项，再把每一段上升带来的增量全部加上，下降段不扣分。

## 为什么成立

正数使最佳非空序列可在正号位置结束。把开头视为从零上升到首个选中值，之后每组负号与正号形成一次增量，它们不超过所跨区间内的正向增量之和。依次选峰值与谷值可达到这个上界。

## Python 3 实现

```python
class Solution:
    def maxAlternatingSum(self, nums):
        best = nums[0]
        for i in range(1, len(nums)):
            if nums[i] > nums[i - 1]:
                best += nums[i] - nums[i - 1]
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全递减时保留第一项。相邻相等不产生增量。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
