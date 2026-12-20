# 2294. 划分数组使最大差为 K

[力扣中国站原题](https://leetcode.cn/problems/partition-array-such-that-maximum-difference-is-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

把数组划分为尽量少的子序列，要求每个子序列最大值与最小值之差不超过 k。

## 以最小剩余值为起点尽量扩张一组

排序后用尚未划分的最小元素开一组，将不超过该值加 k 的所有数都归进去。第一次越界时再新开一组。

## 为什么成立

包含最小值的组不可能覆盖超过其加 k 的数，而把范围内所有数都放进来不会使其他组失效。故能找到当前组覆盖整个前缀的最优划分，继续处理剩余部分即可。

## Python 3 实现

```python
class Solution:
    def partitionArray(self, nums, k):
        nums.sort()
        limit = nums[0] + k
        count = 1
        for x in nums:
            if x > limit:
                count += 1
                limit = x + k
        return count
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

分组后按原始下标读取每组即可成为子序列。差值恰好等于 k 时仍可同组。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
