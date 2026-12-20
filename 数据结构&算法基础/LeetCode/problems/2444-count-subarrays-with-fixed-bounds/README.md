# 2444. 统计定界子数组的数目

[力扣中国站原题](https://leetcode.cn/problems/count-subarrays-with-fixed-bounds/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计最小值恰好为指定下界、最大值恰好为指定上界的连续子数组。

## 由三个最近出现位置确定合法左端区间

记录最近一次越界的位置、最近一次出现下界的位置和最近一次出现上界的位置。对每个右端点，计算从越界位置之后到两个边界位置较早者之间的可选左端数。

## 为什么成立

子数组中没有越界值要求起点严格晚于最近越界位置。要同时包含上下界，起点又不能晚于二者各自的最后出现位置。这两项合在一起恰好保证最小值和最大值都达标。

## Python 3 实现

```python
class Solution:
    def countSubarrays(self, nums, minK, maxK):
        bad = low = high = -1
        ans = 0
        for i, x in enumerate(nums):
            if x < minK or x > maxK:
                bad = i
            if x == minK:
                low = i
            if x == maxK:
                high = i
            end = min(low, high)
            if end > bad:
                ans += end - bad
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

上下界相等时两个记录要同时更新。任一边界尚未出现都不会产生贡献。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 滑动窗口 · 单调队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
