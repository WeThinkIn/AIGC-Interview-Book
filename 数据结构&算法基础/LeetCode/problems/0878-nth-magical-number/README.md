# 878. 第 N 个神奇数字

[力扣中国站原题](https://leetcode.cn/problems/nth-magical-number/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求能被 a 或 b 整除的第 n 个正整数，并返回取模后的结果。

## 容斥计数后二分第 n 个倍数

求两个数的最小公倍数。对任意上界，分别统计两类倍数，再扣掉两边都计入的公共倍数，用结果进行二分。

## 为什么成立

计数单调不减，每遇到一个合法整数恰好增加一。首次达到 n 的上界就等于第 n 个合法数。较小除数的前 n 个倍数给出可行上界。

## Python 3 实现

```python
from math import lcm


class Solution:
    def nthMagicalNumber(self, n, a, b):
        step = lcm(a, b)
        lo, hi = 1, n * min(a, b)
        while lo < hi:
            x = (lo + hi) // 2
            if x // a + x // b - x // step >= n:
                hi = x
            else:
                lo = x + 1
        return lo % 1000000007
```

时间为 O(log(n·min(a,b))+log(max(a,b)))，辅助空间为 O(1)。

## 边界与验证

只在定位答案之后取模，提前取模会破坏二分所需的次序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找 · 容斥原理 · 最小公倍数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
