# 1802. 有界数组中指定下标处的最大值

[力扣中国站原题](https://leetcode.cn/problems/maximum-value-at-a-given-index-in-a-bounded-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

构造相邻差至多一的正整数数组，在总和上限内最大化指定位置的值。

## 二分峰值并用等差和计算最低开销

试定指定位置为 x。左右两边每步减一，减至一后保持不变，分别按等差数列和常数段求和，二分最大的可行值。

## 为什么成立

相邻差限制了每一步的下降幅度，正数限制了最低值，构造的两侧逐项达到最小可能值。这个最小总和随峰值严格增加，可用它判断可行性。

## Python 3 实现

```python
class Solution:
    def maxValue(self, n, index, maxSum):
        def side(top, length):
            k = min(top - 1, length)
            return k * (2 * top - k - 1) // 2 + length - k

        l, r = 1, maxSum - n + 1
        while l < r:
            x = (l + r + 1) // 2
            if x + side(x, index) + side(x, n - 1 - index) <= maxSum:
                l = x
            else:
                r = x - 1
        return l
```

时间为 O(log(maxSum+1))，辅助空间为 O(1)。

## 边界与验证

峰值在端点时一侧长度为零。总和恰好为 n 时只能全为一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
