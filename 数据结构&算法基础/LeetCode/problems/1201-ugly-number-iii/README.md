# 1201. 丑数 III

[力扣中国站原题](https://leetcode.cn/problems/ugly-number-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

一个正整数只要能被三个指定除数之一整除就合格，求从小到大的第 n 个合格数。

## 用容斥原理计算排名后做下界二分

上界取最小除数的 n 倍。二分候选 m 时，累加三个倍数计数，扣除每两组的交集，再补回三者交集。

## 为什么成立

两组倍数的交集恰是对应最小公倍数的倍数。容斥处理后每个合格数只计一次，计数随 m 单调不减，达到 n 的首个位置就是答案。

## Python 3 实现

```python
from math import lcm


class Solution:
    def nthUglyNumber(self, n, a, b, c):
        ab, ac, bc = lcm(a, b), lcm(a, c), lcm(b, c)
        abc = lcm(ab, c)
        lo, hi = 1, min(a, b, c) * n
        while lo < hi:
            m = (lo + hi) // 2
            total = m // a + m // b + m // c - m // ab - m // ac - m // bc + m // abc
            if total < n:
                lo = m + 1
            else:
                hi = m
        return lo
```

时间为 O(log(n·min(a,b,c)+1)+log M)，M 为最大除数，辅助空间为 O(1)。

## 边界与验证

三个除数可以相等或存在整除关系，容斥公式仍然成立。Python 整数可直接存放三数的最小公倍数。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找 · 组合数学 · 最大公约数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
