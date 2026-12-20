# 2461. 长度为 K 子数组中的最大和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-of-distinct-subarrays-with-length-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从所有长度等于 k 且内部没有重复值的连续子数组中找最大和。

## 同时限制滑动窗口的长度和重复元素

用字典记录上次出现下标，新元素加入时左边界至少要超过它之前的位置，也要保证窗口长度不超过 k。边界前进时维护元素和。

## 为什么成立

加入新值前窗口已经互异，新增冲突只可能来自这个新值。移过其旧位置即可解决重复，再满足长度限制后留下的是最长可行后缀，长度等于 k 时正是唯一需要检查的窗口。

## Python 3 实现

```python
class Solution:
    def maximumSubarraySum(self, nums, k):
        last = {}
        left = total = best = 0
        for i, x in enumerate(nums):
            total += x
            start = max(last.get(x, -1) + 1, i - k + 1)
            while left < start:
                total -= nums[left]
                left += 1
            last[x] = i
            if i - left + 1 == k and total > best:
                best = total
        return best
```

时间为 O(n)，辅助空间为 O(d)，d 为不同元素数。

## 边界与验证

不存在满足要求的窗口就返回零。历史位置若已在窗口外，左边界不会反向移动。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
