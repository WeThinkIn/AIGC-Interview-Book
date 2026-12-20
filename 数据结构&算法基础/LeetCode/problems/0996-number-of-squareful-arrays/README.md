# 996. 平方数组的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-squareful-arrays/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求相邻元素之和都是完全平方数的不同全排列个数。

## 按剩余频次记忆符合平方和的排列

对 u 种数值建立可相连关系。用末尾值和剩余各值的出现次数作状态，逐个枚举下一种合法数值并减少其频次。

## 为什么成立

相同数值的副本不区分身份，每个结果都唯一决定按值选择的顺序。末尾与剩余频次相同时，后面的合法排列完全一致。

## Python 3 实现

```python
from collections import Counter
from math import isqrt
from functools import cache


class Solution:
    def numSquarefulPerms(self, nums):
        counts = Counter(nums)
        keys = list(counts)
        n = len(keys)
        edges = [
            [j for j, y in enumerate(keys) if isqrt(x + y) ** 2 == x + y] for x in keys
        ]
        edges.append(list(range(n)))

        @cache
        def count(prev, left):
            if not any(left):
                return 1
            ans = 0
            for i in edges[prev]:
                if left[i]:
                    new = left[:i] + (left[i] - 1,) + left[i + 1 :]
                    ans += count(i, new)
            return ans

        return count(n, tuple(counts.values()))
```

时间为 O(u³P)，P 为各频次加一的连乘积，辅助空间为 O(u²P)。

## 边界与验证

起始状态允许任意首项。使用整数平方根精确判断，零和自身相邻也可以形成完全平方数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
