# 2179. 统计数组中好三元组数目

[力扣中国站原题](https://leetcode.cn/problems/count-good-triplets-in-an-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

两个排列中有多少组三个不同值，在两个排列里的相对顺序完全一致。

## 以中间元素为轴用树状数组统计两侧

把第一个排列的元素映射成它们在第二个排列里的下标。按顺序用树状数组统计已经出现且比当前位置小的数量，再从所有较大位置中扣掉左边较大的个数。

## 为什么成立

映射后目标等价于严格递增的三元组。中间值固定时，左侧较小元素与右侧较大元素可任意组合，每个有效三元组只会在其中间元素处被计数。

## Python 3 实现

```python
class Solution:
    def goodTriplets(self, nums1, nums2):
        n = len(nums1)
        pos = [0] * n
        for i, x in enumerate(nums2):
            pos[x] = i
        bit = [0] * (n + 1)
        ans = 0
        for i, x in enumerate(nums1):
            p = pos[x]
            left = 0
            j = p
            while j:
                left += bit[j]
                j -= j & -j
            right = n - 1 - p - (i - left)
            ans += left * right
            j = p + 1
            while j <= n:
                bit[j] += 1
                j += j & -j
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

位置从零开始而树状数组从一开始。查询使用 p，更新使用 p+1，确保只统计严格较小位置。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
