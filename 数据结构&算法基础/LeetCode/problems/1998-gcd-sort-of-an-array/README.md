# 1998. 数组的最大公因数排序

[力扣中国站原题](https://leetcode.cn/problems/gcd-sort-of-an-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

只能交换最大公约数大于一的两个数，判断数组能否变为非递减。

## 按质因子连接可交换的数值分量

筛出每个数的最小质因子，再把出现过的数与其所有不同质因子合并。比较原数组与排序目标的每个位置，检查两值是否属于同一连通分量。

## 为什么成立

共享质因子的两个数可直接交换，路径上的相邻交换可合成端点交换。因此同一分量的所有值可任意重排，而不同分量永远不能互换所在位置。逐位分量一致就是充要条件。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def gcdSort(self, nums):
        u = max(nums)
        spf = list(range(u + 1))
        for p in range(2, isqrt(u) + 1):
            if spf[p] == p:
                for x in range(p * p, u + 1, p):
                    if spf[x] == x:
                        spf[x] = p
        parent = list(range(u + 1))

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for x in set(nums):
            v = x
            while v > 1:
                p = spf[v]
                parent[root(p)] = root(x)
                while v % p == 0:
                    v //= p
        return all(x == y or root(x) == root(y) for x, y in zip(nums, sorted(nums)))
```

时间为 O(U log log U+n log n+n log² U) 保守上界，辅助空间为 O(U+n)，U 为最大值。

## 边界与验证

质因子可以作为连接标记，即使质数自身没有出现在数组中。重复数值保留原有份数参与排序。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 数组 · 数学 · 最大公约数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
