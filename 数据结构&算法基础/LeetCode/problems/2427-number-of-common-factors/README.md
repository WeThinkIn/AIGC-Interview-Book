# 2427. 公因子的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-common-factors/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

求同时整除两个正整数的正整数个数。

## 成对枚举最大公约数的因数

先求最大公约数，再检查从一到它的整数平方根的所有候选因数。每个命中的因数通常能配出另一个因数，最后修正平方根的重复。

## 为什么成立

两数的公因数正是它们最大公约数的全部因数。任意一对互补因数中至少一个不超过平方根，只有完全平方数的那一对相同。

## Python 3 实现

```python
from math import gcd, isqrt


class Solution:
    def commonFactors(self, a, b):
        g = gcd(a, b)
        r = isqrt(g)
        return 2 * sum(g % i == 0 for i in range(1, r + 1)) - (r * r == g)
```

时间为 O(log(min(a,b)+1) + √g)，g 为最大公约数，辅助空间为 O(1)。

## 边界与验证

两数互质时最大公约数为一，答案仍包含公因数一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举 · 最大公约数 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
