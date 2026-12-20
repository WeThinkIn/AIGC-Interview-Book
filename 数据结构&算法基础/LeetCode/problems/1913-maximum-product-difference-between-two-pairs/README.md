# 1913. 两个数对之间的最大乘积差

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-difference-between-two-pairs/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

选取四个不同下标，最大化第一对的乘积减第二对的乘积。

## 分别保留最大两个数与最小两个数

找出最大的两项作为第一对，最小的两项作为第二对，直接计算差值。

## 为什么成立

所有数为正，任一对的乘积都不超过最大两项的乘积，也不小于最小两项的乘积。数组至少有四项，排序后首尾各两个位置不重合，可以同时取到两端界限。

## Python 3 实现

```python
from heapq import nlargest, nsmallest


class Solution:
    def maxProductDifference(self, nums):
        a, b = nlargest(2, nums)
        c, d = nsmallest(2, nums)
        return a * b - c * d
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

若有重复值，按不同位置保留副本，不可先对数组去重。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序 · 快速排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
