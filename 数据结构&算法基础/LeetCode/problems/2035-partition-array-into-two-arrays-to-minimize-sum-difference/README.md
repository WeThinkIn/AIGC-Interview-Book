# 2035. 将数组分成两个数组并最小化数组和的差

[力扣中国站原题](https://leetcode.cn/problems/partition-array-into-two-arrays-to-minimize-sum-difference/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

将偶数个整数等分成两个数组，使两组总和的绝对差最小。

## 按所选元素个数分桶后折半搜索

将数组平分，各自按所选元素数量记录可能的子集和。左边选择 k 项时，右边限定为 n−k 项，在有序右和中二分最接近总和一半减去左和的位置。

## 为什么成立

两组元素个数相等时，只需确定第一组。其和为 S 时目标为总和减去 2S 的绝对值，最佳右和一定在目标插入点或它的前一个位置。枚举左半所有选择就能覆盖最优分组。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def minimumDifference(self, nums):
        def sums(row):
            buckets = [{0}] + [set() for _ in row]
            for i, x in enumerate(row):
                for k in range(i, -1, -1):
                    buckets[k + 1].update(y + x for y in buckets[k])
            return buckets

        n = len(nums) // 2
        a, b = sums(nums[:n]), sums(nums[n:])
        total = sum(nums)
        best = float("inf")
        for k, left in enumerate(a):
            right = sorted(b[n - k])
            for x in left:
                y = total - 2 * x
                i = bisect_left(right, (y + 1) // 2)
                if i:
                    best = min(best, abs(2 * right[i - 1] - y))
                if i < len(right):
                    best = min(best, abs(2 * right[i] - y))
                if best == total % 2:
                    return best
        return best
```

时间为 O(n·2^n) 期望，原数组共 2n 项，辅助空间为 O(2^n)。

## 边界与验证

允许负数，使用整数上取整定位。总和为奇数时最小差至少为一，偶数时下界为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
