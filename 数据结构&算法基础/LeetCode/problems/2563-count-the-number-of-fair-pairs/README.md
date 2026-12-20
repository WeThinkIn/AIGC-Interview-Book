# 2563. 统计公平数对的数目

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-fair-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

统计两数之和落入给定闭区间的不同下标对。

## 相减两次不超过阈值的数对计数

排序后用首尾双指针计算和不超过指定上界的对数。分别以上端点和下端点减一为界，取两次结果之差。

## 为什么成立

首尾和若合格，左端与其余全部候选都合格。否则右端与其余候选都超标。每步能排除一个端点且每对恰好算一次。

## Python 3 实现

```python
class Solution:
    def countFairPairs(self, nums, lower, upper):
        nums.sort()

        def count(bound):
            l, r = 0, len(nums) - 1
            ans = 0
            while l < r:
                if nums[l] + nums[r] <= bound:
                    ans += r - l
                    l += 1
                else:
                    r -= 1
            return ans

        return count(upper) - count(lower - 1)
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

排序只改变数对的先后方向，不改变无序下标对数量。重复数对应不同下标，仍要分别计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
