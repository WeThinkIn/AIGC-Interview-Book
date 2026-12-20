# 1749. 任意子数组和的绝对值的最大值

[力扣中国站原题](https://leetcode.cn/problems/maximum-absolute-sum-of-any-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求连续子数组和的绝对值最大能有多大。

## 取全部前缀和的极差

扫描时保留当前前缀和及历史最大、最小前缀和，最终用最大值减去最小值。

## 为什么成立

任一子数组的和都是两个前缀和之差。取绝对值后不受两个位置先后次序影响，所以极大与极小前缀的距离既是上界也一定能取到。

## Python 3 实现

```python
class Solution:
    def maxAbsoluteSum(self, nums):
        s = hi = lo = 0
        for x in nums:
            s += x
            if s > hi:
                hi = s
            elif s < lo:
                lo = s
        return hi - lo
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空前缀零要参与比较，否则可能漏掉从首项开始的最优区间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
