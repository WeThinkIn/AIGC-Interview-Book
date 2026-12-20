# 1877. 数组中最大数对和的最小值

[力扣中国站原题](https://leetcode.cn/problems/minimize-maximum-pair-sum-in-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

将偶数个整数两两配对，使最大的数对和尽量小。

## 把最小值与最大值配对

排序后用首尾两个数配成一对，再向内重复，记录所有配对和的最大值。

## 为什么成立

若最大值原本配 x，最小值原本配 y，改成最大值配最小值、x 配 y，两个新和都不超过原来最大值与 x 的和。逐对交换可得到首尾方案且最大值不会变大。

## Python 3 实现

```python
class Solution:
    def minPairSum(self, nums):
        a = sorted(nums)
        return max(a[i] + a[-i - 1] for i in range(len(a) // 2))
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

出现相同数字时仍按位置配对。只有两个数时直接返回它们的和。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
