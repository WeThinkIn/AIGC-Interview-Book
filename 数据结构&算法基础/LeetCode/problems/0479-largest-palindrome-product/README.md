# 479. 最大回文数乘积

[力扣中国站原题](https://leetcode.cn/problems/largest-palindrome-product/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/largest-palindrome-product/submissions/764051646/)已核对 8/8 个用例。运行时间 6 ms，击败 **88.37%**，内存 19.1 MB，击败 30.23%。 [查看同语言对比](../../官方判题.md)

求两个 n 位正整数乘积中最大的回文数，再对 1337 取余。

## 按回文前半段倒序枚举，用判别式检查因子

令 p=10ⁿ，将候选写为 (p−i)p+L，L 是前半段反转得到的低位部分。若两因子为 p−a 和 p−b，则 ab=L+qp 且 a+b=i+q。枚举可能的进位 q，通过二次方程判断两个根是否为合法整数。

## 为什么成立

每个因子都小于 p，所以两者都要大于回文前半段 p−i，得到 a,b<i，进位最多为 (i−1)² 整除 p。按前半段从大到小枚举时，第一个可分解的回文数最大。题设 n 为二到八时都能找到满两倍位数的解。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def largestPalindrome(self, n):
        if n == 1:
            return 9
        p = 10**n
        for i in range(1, 9 * p // 10 + 1):
            high = p - i
            low = int(str(high)[::-1])
            for carry in range((i - 1) ** 2 // p + 1):
                s = i + carry
                prod = low + p * carry
                disc = s * s - 4 * prod
                if disc < 0:
                    continue
                root = isqrt(disc)
                if root * root != disc or (s - root) % 2:
                    continue
                a, b = (s - root) // 2, (s + root) // 2
                if 1 <= a <= b <= 9 * p // 10:
                    return (high * p + low) % 1337
```

时间为 O(t·n+t³/10ⁿ)，t 为检查的前半段数量，按定宽整数计，辅助空间为 O(n)。

## 边界与验证

一位数情况单独返回 9。判别式须为完全平方数，根还须具有正确奇偶性并满足因子位数。

本地通过 2 组公开输入和 8 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
