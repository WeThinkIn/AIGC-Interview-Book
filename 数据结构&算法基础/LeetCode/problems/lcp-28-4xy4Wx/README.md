# LCP 28. 采购方案

[力扣中国站原题](https://leetcode.cn/problems/4xy4Wx/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

购买两个不同零件，求总价不超过预算的方案数。

## 固定较小报价，右端单调收缩

报价排序后从左到右固定第一件。若与右端相加超支就缩小右端，直至满足预算。此时两个下标之间的零件都能作为第二件。

## 为什么成立

报价升序保证合法的第二个下标构成连续区间。第一件变贵时，原先超支的第二件仍会超支，因此右指针无需回退。

## Python 3 实现

```python
class Solution:
    def purchasePlans(self, nums, target):
        nums.sort()
        ans = 0
        j = len(nums) - 1
        for i, v in enumerate(nums):
            while i < j and v + nums[j] > target:
                j -= 1
            if i >= j:
                break
            ans += j - i
        return ans % 1000000007
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

只统计后一位置，避免同一零件用两次或者反向重复计数。相同价格对应不同零件。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
