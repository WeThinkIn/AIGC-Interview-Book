# 1175. 质数排列

[力扣中国站原题](https://leetcode.cn/problems/prime-arrangements/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

把一到 n 重新排列，所有质数都必须出现在质数下标上，求方案数。

## 将质数与其余数字分别排列

先筛出一到 n 的质数个数 k。质数与质数下标恰好等量，将它们在各自的下标中任意排列，其余数也各自排列。

## 为什么成立

要求所有质数都在质数位置，恰好占满这些位置。两组互不干扰，由乘法原理得到 k 的阶乘乘以 n−k 的阶乘。

## Python 3 实现

```python
from math import factorial


class Solution:
    def numPrimeArrangements(self, n):
        prime = [True] * (n + 1)
        prime[0] = prime[1] = False
        p = 2
        while p * p <= n:
            if prime[p]:
                for j in range(p * p, n + 1, p):
                    prime[j] = False
            p += 1
        k = sum(prime)
        return factorial(k) * factorial(n - k) % 1000000007
```

时间为 O(n log log(n+2))，阶乘按 n≤100 计，辅助空间为 O(n)。

## 边界与验证

下标从一开始，一不属于质数。没有质数时空排列的数量是一。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 素性测试 · 筛法 · 素数筛法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
