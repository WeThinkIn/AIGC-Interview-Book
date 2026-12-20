# 1860. 增长的内存泄露

[力扣中国站原题](https://leetcode.cn/problems/incremental-memory-leak/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

第 i 秒从剩余较多的内存条分配 i 位，相等时优先第一条，求首次分配失败的时刻和剩余容量。

## 先消除容量差，再用等差数列计算交替分配

先求不超过初始容量差的最大三角数，前 k 秒可全部由较大的一侧承担。此后差额小于下次需求，双方将交替承担需求。用整数平方根分别计算两条内存最多能承担多少项。

## 为什么成立

差额小于本次需求时，分配后另一侧会严格更大，且新差额仍小于下一次需求，所以交替关系一直持续。首项为 s、公差为二的 t 项和为 t(s+t−1)，解出可承担的项数再按先后截断即可。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def memLeak(self, memory1, memory2):
        a, b = memory1, memory2
        d = abs(a - b)
        k = (isqrt(1 + 8 * d) - 1) // 2
        if a >= b:
            a -= k * (k + 1) // 2
        else:
            b -= k * (k + 1) // 2
        if b > a:
            a, b = b, a
            flipped = True
        else:
            flipped = False

        def terms(amount, start):
            v = (isqrt((start - 1) ** 2 + 4 * amount) - (start - 1)) // 2
            return v

        p = terms(a, k + 1)
        q = terms(b, k + 2)
        p = min(p, q + 1)
        q = min(p, q)
        a -= p * (k + p)
        b -= q * (k + 1 + q)
        return [k + p + q + 1, b, a] if flipped else [k + p + q + 1, a, b]
```

时间为 O(1)，按题设定长整数计算，辅助空间为 O(1)。

## 边界与验证

抹平差额时必须按原编号优先第一条。任一侧失败后不能绕过它继续分配。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
