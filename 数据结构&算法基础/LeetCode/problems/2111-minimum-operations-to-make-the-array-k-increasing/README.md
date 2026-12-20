# 2111. 使数组 K 递增的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-the-array-k-increasing/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

允许替换元素，求使每个值都不小于其前面相距 k 的值所需的最少替换数。

## 按下标模 k 分组保留最长非递减子序列

按下标除以 k 的余数分组。对每组用右二分维护各长度非递减子序列的最小末项，将各组能保留的最大长度相加后从 n 中扣去。

## 为什么成立

每组内不修改的元素必须形成非递减子序列。反过来，保留这样一条子序列后，可用相邻保留值填满其间空隙和首尾，达到这个保留上界。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def kIncreasing(self, arr, k):
        n = len(arr)
        keep = 0
        for start in range(k):
            tails = []
            for i in range(start, n, k):
                x = arr[i]
                j = bisect_right(tails, x)
                if j == len(tails):
                    tails.append(x)
                else:
                    tails[j] = x
            keep += len(tails)
        return n - keep
```

时间为 O(n log(1+⌈n/k⌉))，辅助空间为 O(⌈n/k⌉)。

## 边界与验证

允许相等，因此用右二分。k 等于数组长度时每组只有一项，无需修改。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 最长上升子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
