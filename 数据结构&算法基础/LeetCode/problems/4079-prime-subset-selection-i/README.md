# 4079. 选择质数子集 I

[力扣中国站原题](https://leetcode.cn/problems/prime-subset-selection-i/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4001-4100.md)

在不超过 n 的质数中选出尽量多的不同质数，使总和不超过给定预算，并按升序输出。

## 筛出可选质数后从最小者开始取

用埃拉托斯特尼筛找出所有不超过 n 与初始预算较小值的质数。按大小依次选择，遇到超出剩余预算的第一个质数就结束。

## 为什么成立

任取 k 个不同质数，它们的和至少是最小 k 个质数的和。当前缀再增加一个质数都会超出预算时，不存在更大的可行集合。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def maxPrimes(self, n, s):
        n = min(n, s)
        prime = bytearray([1]) * (n + 1)
        for p in range(2, isqrt(n) + 1):
            if prime[p]:
                prime[p * p :: p] = bytes((n - p * p) // p + 1)
        out = []
        for p in range(2, n + 1):
            if prime[p]:
                if p > s:
                    break
                out.append(p)
                s -= p
        return out
```

时间为 O(M log log M)，辅助空间为 O(M)。

## 边界与验证

一不是质数，从二开始枚举。预算不足二时得到空数组。M 为实际筛选上限。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
