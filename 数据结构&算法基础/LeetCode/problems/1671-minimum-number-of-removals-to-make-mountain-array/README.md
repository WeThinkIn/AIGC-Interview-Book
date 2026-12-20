# 1671. 得到山形数组的最少删除次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-removals-to-make-mountain-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

删除尽量少的元素，使剩余序列先严格递增再严格递减，且两侧都非空。

## 两次最长严格递增子序列定位山峰

向前计算以各位置结束的最长递增长度，再反向计算从该位置出发的最长递减长度。枚举合法峰值并合并两边。

## 为什么成立

给定峰值后两侧下标互不冲突，可独立取最优子序列。二分找到首个不小于当前值的最小尾项，其下标加一正是以当前项为结尾的最长严格递增长度。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def minimumMountainRemovals(self, nums):
        def lengths(row):
            tails = []
            ans = []
            for x in row:
                j = bisect_left(tails, x)
                if j == len(tails):
                    tails.append(x)
                else:
                    tails[j] = x
                ans.append(j + 1)
            return ans

        up = lengths(nums)
        down = lengths(reversed(nums))
        return len(nums) - max(
            a + b - 1 for a, b in zip(up, reversed(down)) if a > 1 and b > 1
        )
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

两侧长度都必须大于一。峰值在两个长度中各计了一次，合并时扣掉一项。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
