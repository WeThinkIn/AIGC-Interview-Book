# 1775. 通过最少操作次数使数组的和相等

[力扣中国站原题](https://leetcode.cn/problems/equal-sum-arrays-with-minimum-number-of-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每次可把一个元素改为一到六中的任意整数，求使两数组和相等的最少操作数。

## 按一次操作最多能缩小的差额分桶

让和较大的数组只考虑降低，和较小的数组只考虑升高。把每个元素能消除的最大差值按零到五分桶，从大到小使用。

## 为什么成立

固定次数能消除的差额上限是最大的若干个改变量之和。达到差额时，最后一次可以只改剩余量，因此首个达到上限的次数一定可行且最少。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums1, nums2):
        d = sum(nums1) - sum(nums2)
        if d < 0:
            nums1, nums2 = nums2, nums1
            d = -d
        if not d:
            return 0
        freq = [0] * 6
        for x in nums1:
            freq[x - 1] += 1
        for x in nums2:
            freq[6 - x] += 1
        ops = 0
        for step in range(5, 0, -1):
            if step * freq[step] >= d:
                return ops + (d + step - 1) // step
            ops += freq[step]
            d -= step * freq[step]
        return -1
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

本来相等时无需操作。所有元素都改到极端仍有差额时返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
