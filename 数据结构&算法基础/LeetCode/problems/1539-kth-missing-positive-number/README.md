# 1539. 第 k 个缺失的正整数

[力扣中国站原题](https://leetcode.cn/problems/kth-missing-positive-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在严格递增的正整数数组中找到第 k 个没有出现的正整数。

## 二分缺失数累计量的首个达标位置

截至下标 i，缺失数量为 arr[i]−i−1。二分找该计数第一次不小于 k 的位置。

## 为什么成立

缺失量随下标不减。二分结束时恰有 lo 个已出现的正整数排在所求目标之前，前 k 个缺失数再加这些已出现的数，给出目标值 lo+k。

## Python 3 实现

```python
class Solution:
    def findKthPositive(self, arr, k):
        lo, hi = 0, len(arr)
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] - mid - 1 >= k:
                hi = mid
            else:
                lo = mid + 1
        return lo + k
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

首项之前可能已经缺够 k 个。若整段不足，lo 会落在数组末尾之后。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
