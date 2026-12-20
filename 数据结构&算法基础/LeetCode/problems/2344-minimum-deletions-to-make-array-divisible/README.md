# 2344. 使数组可以被整除的最少删除次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-deletions-to-make-array-divisible/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从第一个数组删除尽量少的元素，使它剩下的最小值能整除第二个数组的每个数。

## 用全部被除数的最大公约数筛选最小候选

先把第二个数组归约为最大公约数。扫描第一个数组，找到能整除该公约数的最小候选，最后只统计比该候选严格小的元素。

## 为什么成立

整除所有数等价于整除它们的最大公约数。选定最终最小值后，所有比它小的数必须被删且只删这些就足够。选择最小可行候选使删除量最少。

## Python 3 实现

```python
from math import gcd


class Solution:
    def minOperations(self, nums, numsDivide):
        g = 0
        for x in numsDivide:
            g = gcd(g, x)
        best = min((x for x in nums if g % x == 0), default=None)
        if best is None:
            return -1
        return sum(x < best for x in nums)
```

时间为 O(m log(U+1) + n)，U 为最大值，辅助空间为 O(1)。

## 边界与验证

同值副本不需要删除。如果找不到任何可行候选，返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 最大公约数 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
