# 2226. 每个小孩最多能分到多少糖果

[力扣中国站原题](https://leetcode.cn/problems/maximum-candies-allocated-to-k-children/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

糖果堆可拆分但不能合并，给每个孩子一样多的糖果，求每人至多能拿多少。

## 二分每个孩子能拿到的最大份量

把最大堆大小与总量除以人数的较小值作为上界。二分每份的糖果数，逐堆整除得到可分出的完整份数，达到人数即可停止。

## 为什么成立

固定份量后每堆能提供的完整份数彼此独立，余数不能跨堆合并。份量越大可提供的份数越少，故能二分出最后一个可行值。

## Python 3 实现

```python
class Solution:
    def maximumCandies(self, candies, k):
        lo, hi = 0, min(max(candies), sum(candies) // k)
        while lo < hi:
            size = (lo + hi + 1) // 2
            count = 0
            for a in candies:
                count += a // size
                if count >= k:
                    break
            if count >= k:
                lo = size
            else:
                hi = size - 1
        return lo
```

时间为 O(n log(U+2))，U 为单份数量的上界，辅助空间为 O(1)。

## 边界与验证

总糖果数不够每人一颗时上界为零。使用向上取整的中点，避免除零和区间不缩小。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
