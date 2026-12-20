# 786. 第 K 个最小的质数分数

[力扣中国站原题](https://leetcode.cn/problems/k-th-smallest-prime-fraction/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

在递增的质数与一构成的数组里，找所有真分数的第 k 小项。

## 用整数网格精确二分分数排名

以最大分母的平方加一作为固定分母，对分子做整数二分。每轮按原数组分母从小到大扫描，用单向指针累计不超过阈值的真分数个数。最后找出阈值以下的最大分数。

## 为什么成立

两个不同的既约分数交叉相乘后至少相差一，所以原值间距至少为 1/M²。二分网格更细，每次跨一格至多跨过一个候选。第一个计数达到 k 的网格点对应的最大候选恰为目标。

## Python 3 实现

```python
class Solution:
    def kthSmallestPrimeFraction(self, arr, k):
        n = len(arr)
        scale = arr[-1] ** 2 + 1
        lo, hi = 0, scale
        while lo < hi:
            mid = (lo + hi) // 2
            count = i = 0
            for b in arr:
                while i < n and arr[i] * scale <= mid * b:
                    i += 1
                count += i
            if count < k:
                lo = mid + 1
            else:
                hi = mid
        i = x = 0
        y = 1
        for b in arr:
            while i < n and arr[i] * scale <= lo * b:
                i += 1
            if i and arr[i - 1] * y > x * b:
                x, y = arr[i - 1], b
        return [x, y]
```

时间为 O(n log M)，M 为最大分母，辅助空间为 O(1)。

## 边界与验证

原分数全部既约且互不相同。分子分母通过交叉相乘比较，避免浮点精度和循环终止问题。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
