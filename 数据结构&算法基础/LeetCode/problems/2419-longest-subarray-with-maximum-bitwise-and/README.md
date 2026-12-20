# 2419. 按位与最大的最长子数组

[力扣中国站原题](https://leetcode.cn/problems/longest-subarray-with-maximum-bitwise-and/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

在所有按位与值最大的非空子数组里求最长长度。

## 在扫描最大值时跟踪它的连续段

维护当前最大数、它的连续出现长度及最长记录。遇到更大值时旧记录全部失效，遇到较小值时只断开当前连续段。

## 为什么成立

按位与不会超过参与运算的任一正整数，而全局最大数单独就能达到最大值。要让整段仍达到它，段中每个数都必须是该最大数，因此只需要找最长相同最大值段。

## Python 3 实现

```python
class Solution:
    def longestSubarray(self, nums):
        peak = run = best = 0
        for x in nums:
            if x > peak:
                peak = x
                run = best = 1
            elif x == peak:
                run += 1
                best = max(run, best)
            else:
                run = 0
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

较大的数若在尾部首次出现，也要把已经记录的较小值长段清除。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 脑筋急转弯 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
