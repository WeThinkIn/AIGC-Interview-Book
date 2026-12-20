# 795. 区间子数组个数

[力扣中国站原题](https://leetcode.cn/problems/number-of-subarrays-with-bounded-maximum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

统计最大值位于给定闭区间的非空连续子数组数。

## 以每个右端点统计合法起点数

记录最近一个超过上界的位置，以及最近一个达到下界的位置。对每个右端点，两个位置的差就是本次可以选择的起点数。

## 为什么成立

合法区间必须避开超过上界的值，同时至少包含一个达到下界的值。起点因此要严格晚于前一个位置且不晚于后一个位置。

## Python 3 实现

```python
class Solution:
    def numSubarrayBoundedMax(self, nums, left, right):
        bad = valid = -1
        total = 0
        for i, x in enumerate(nums):
            if x > right:
                bad = i
            if x >= left:
                valid = i
            total += valid - bad
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

遇到大于上界的元素时两个位置同时更新，本轮贡献自然变成零。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
