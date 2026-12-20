# 1735. 生成乘积数组的方案数

[力扣中国站原题](https://leetcode.cn/problems/count-ways-to-make-array-with-product/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

对每个长度 n 和目标乘积 k，统计正整数数组的数量。

## 把各质因子的指数独立分配到数组各项

缓存 k 的分解指数。对每个质因子的指数 p，把它拆成 n 个非负整数，有 C(n−1+p,p) 种分法，各质因子的方案数相乘并取模。

## 为什么成立

唯一分解保证每个数组对应唯一的一组指数分配。把 p 个相同单位用 n−1 道隔板分成 n 份，允许空份，正好得到所需的组合数。

## Python 3 实现

```python
from math import comb
from functools import lru_cache


class Solution:
    def waysToFillArray(self, queries):
        @lru_cache(None)
        def factors(k):
            out = []
            d = 2
            while d * d <= k:
                power = 0
                while k % d == 0:
                    power += 1
                    k //= d
                if power:
                    out.append(power)
                d += 1 if d == 2 else 2
            if k > 1:
                out.append(1)
            return out

        ans = []
        for n, k in queries:
            count = 1
            for p in factors(k):
                count = count * comb(n - 1 + p, p) % 1000000007
            ans.append(count)
        return ans
```

时间为 O(u√K+q log K)，u 为不同乘积数，K 为最大乘积，辅助空间为 O(u log K)，不计结果。

## 边界与验证

k 为一时只有全一数组，空乘积取一。不同的质因子即使指数相同也要分别计数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
