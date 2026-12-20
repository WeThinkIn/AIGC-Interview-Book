# 1760. 袋子里最少数目的球

[力扣中国站原题](https://leetcode.cn/problems/minimum-limit-of-balls-in-a-bag/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每次把一袋球拆成两个非空袋，在限定操作数内让最大袋尽量小。

## 二分每袋允许的最大球数

用总球数除以最多袋数并向上取整作为下界。试定最大容量 b，一袋 x 个球至少需拆 (x−1) 整除 b 次，累加判断是否超出预算。

## 为什么成立

每次拆袋只增加一袋，分成上取整的 x/b 袋就能满足上限。所需操作数随容量增大单调不增，因此二分能定位首个可行容量。

## Python 3 实现

```python
class Solution:
    def minimumSize(self, nums, maxOperations):
        lo = max(
            1,
            (sum(nums) + len(nums) + maxOperations - 1) // (len(nums) + maxOperations),
        )
        hi = max(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            if sum((x - 1) // mid for x in nums) > maxOperations:
                lo = mid + 1
            else:
                hi = mid
        return lo
```

时间为 O(n log(U+1))，U 为初始最大袋容量，辅助空间为 O(1)。

## 边界与验证

整除时不能多算一次操作。允许少于给定次数，最小容量不会低于一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
