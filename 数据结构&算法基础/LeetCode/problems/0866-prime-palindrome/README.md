# 866. 回文质数

[力扣中国站原题](https://leetcode.cn/problems/prime-palindrome/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找不小于给定整数的最小回文质数。

## 只构造奇数长度回文并试除

先处理较小的几个质数。其余情况从合适的前半段开始按序生成奇数位回文，跳过小于目标的候选，再检查质因子。

## 为什么成立

偶数位回文的奇偶位数码和相同，所以能被十一整除。除十一外只需枚举奇数位回文。固定长度时前缀越大，镜像得到的数越大，第一个合格者即为最小。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def primePalindrome(self, n):
        for p in (2, 3, 5, 7, 11):
            if p >= n:
                return p

        def prime(x):
            if x % 2 == 0 or x % 3 == 0:
                return False
            for a in range(5, isqrt(x) + 1, 6):
                if x % a == 0 or x % (a + 2) == 0:
                    return False
            return True

        size = len(str(n))
        half = 10 ** (size // 2) if size % 2 == 0 else int(str(n)[: size // 2 + 1])
        while True:
            s = str(half)
            x = int(s + s[-2::-1])
            if x >= n and prime(x):
                return x
            half += 1
```

时间为 O(P√M) 上界，P 为尝试的回文数个数，M 为结果，辅助空间为 O(log M)。

## 边界与验证

单独处理十一及更小的质数。试除二和三之后，只需检查模六余一或五的可能因子。

本地通过 3 组公开输入和 97 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 数论 · 素性测试

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
