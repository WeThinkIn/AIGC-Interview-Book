# 507. 完美数

[力扣中国站原题](https://leetcode.cn/problems/perfect-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/perfect-number/submissions/764052946/)已核对 98/98 个用例。运行时间 3 ms，击败 **88.45%**，内存 19.1 MB，击败 42.23%。 [查看同语言对比](../../官方判题.md)

判断一个正整数是否等于自身以外所有正因子的和。

## 成对枚举真因子

预先加入一，从二枚举到整数平方根。每遇到一个因子就同时考虑它配对的商，累计值过大时立即返回。

## 为什么成立

每一对因子中至少有一个不超过平方根，因此所有真因子都会被枚举到。平方根与商相等时只加入一次。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def checkPerfectNumber(self, num):
        if num < 2:
            return False
        total = 1
        for d in range(2, isqrt(num) + 1):
            if num % d == 0:
                total += d
                q = num // d
                if d != q:
                    total += q
                if total > num:
                    return False
        return total == num
```

时间为 O(√n)，辅助空间为 O(1)。

## 边界与验证

一没有正真因子。正因子之和只增不减，提前判否不会漏掉解。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
