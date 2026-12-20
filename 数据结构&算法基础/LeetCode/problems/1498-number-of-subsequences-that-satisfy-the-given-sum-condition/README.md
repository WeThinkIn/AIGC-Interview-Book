# 1498. 满足条件的子序列数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-subsequences-that-satisfy-the-given-sum-condition/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计最小值与最大值之和不超过目标的非空子序列数量。

## 排序后固定最左入选下标计数

排序后用双指针维护可行范围。若两端之和太大就移除右端，否则固定左端必选，中间到右端的其他元素各自可选可不选。

## 为什么成立

排序只是重排位置，选择任意位置集合的极值不受影响。每个合法集合有唯一的最左入选位置，对应 2 的右左下标差次方种选法，按此分组不会重复。

## Python 3 实现

```python
class Solution:
    def numSubseq(self, nums, target):
        mod = 1000000007
        nums.sort()
        power = [1] * len(nums)
        for i in range(1, len(nums)):
            power[i] = power[i - 1] * 2 % mod
        l, r = 0, len(nums) - 1
        ans = 0
        while l <= r:
            if nums[l] + nums[r] > target:
                r -= 1
            else:
                ans += power[r - l]
                l += 1
        return ans % mod
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相同数值在不同位置代表不同选法。当两个指针相遇时仍要检查单元素是否满足两倍数值的限制。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
