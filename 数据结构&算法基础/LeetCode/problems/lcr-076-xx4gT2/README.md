# LCR 076. 数组中的第 K 个最大元素

[力扣中国站原题](https://leetcode.cn/problems/xx4gT2/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从允许重复的整数数组中取按降序排列的第 k 项，重复值各占一个名次。题目把值限制在 −10,000 到 10,000 之间。

## 密集值域计数，稀疏值域二分

先找最小值和最大值。若 k 是首尾名次，直接返回对应极值。其余情况设 U = max(nums) − min(nums) + 1。值域较紧时，每个整数占一个桶，从大到小累计名次。例如 [9, 4, 9, 5] 的第 2 大仍是 9，频次为 2 的第一个桶已覆盖所求名次。

值域远比数组长时，改为二分整数值。对候选值 x 统计不小于它的元素个数。数量至少为 k 就能提高下界，否则要降低上界。

## 为什么成立

计数分支中，减去一个桶的频次等于跳过这一整段等值名次，首次使剩余名次不大于零的桶即答案。二分分支的谓词随 x 单调地从真变假，最大的真值正好是第 k 大。中点向上取整，保证只剩相邻两值时仍能缩小区间。

## Python 3 实现

```python
class Solution:
    def findKthLargest(self, nums: list[int], k: int) -> int:
        low, high = min(nums), max(nums)
        if k == 1:
            return high
        if k == len(nums):
            return low

        span = high - low + 1
        if span > 64 * len(nums):
            # 值域稀疏时，找出至少有 k 个数不小于它的最大整数。
            while low < high:
                mid = (low + high + 1) // 2
                if sum(value >= mid for value in nums) >= k:
                    low = mid
                else:
                    high = mid - 1
            return low

        counts = [0] * span
        for value in nums:
            counts[value - low] += 1
        for offset in range(span - 1, -1, -1):
            k -= counts[offset]
            if k <= 0:
                return low + offset
```

时间为 题设范围内 O(n)，辅助空间为 计数 O(U)，二分 O(1)。

## 边界与验证

用集合去重会改变名次。测试逐项对比排序参考，覆盖重复值、负数、极值、升降序、跨度很大的小数组和 100,000 个元素的输入。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 分治 · 快速选择 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
