# 2529. 正整数和负整数的最大计数

[力扣中国站原题](https://leetcode.cn/problems/maximum-count-of-positive-integer-and-negative-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

给定非递减数组，求正数数量和负数数量中较大者。

## 两次二分跳过全部零

左二分找到零的第一个可插入位置，右二分找到零的最后一个可插入位置，分别据此求负数前缀长度和正数后缀长度。

## 为什么成立

有序性保证严格负数全部出现在零的左边，严格正数全部出现在零的右边，两次二分定位的边界就把这两段和全部零准确分开。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def maximumCount(self, nums):
        return max(bisect_left(nums, 0), len(nums) - bisect_right(nums, 0))
```

时间为 O(log(n+1))，辅助空间为 O(1)。

## 边界与验证

零不属于任一类，没有零时两条边界重合。全零数组返回零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
