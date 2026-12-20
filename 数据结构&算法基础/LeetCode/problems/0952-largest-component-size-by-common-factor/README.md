# 952. 按公因数计算最大组件大小

[力扣中国站原题](https://leetcode.cn/problems/largest-component-size-by-common-factor/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

若两个数的公因数大于一则连边，求最大连通分量包含的数字个数。

## 按质因数合并共享因子的数

预筛不大于最大值 M 平方根的质数，逐一分解输入。给每个出现的质因数记下首个拥有者，将其余拥有者合入同一集合。

## 为什么成立

共享大于一的因数等价于共享某个质因数。同一质因数对应的所有节点通过首个拥有者连通，与加入全部两两连边的连通性相同。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def largestComponentSize(self, nums):
        parent = list(range(len(nums)))
        size = [1] * len(nums)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def link(i, j):
            i, j = root(i), root(j)
            if i == j:
                return
            if size[i] < size[j]:
                i, j = j, i
            parent[j] = i
            size[i] += size[j]

        limit = isqrt(max(nums))
        prime = bytearray([1]) * (limit + 1)
        primes = []
        for p in range(2, limit + 1):
            if prime[p]:
                primes.append(p)
                for j in range(p * p, limit + 1, p):
                    prime[j] = 0
        owner = {}
        for i, x in enumerate(nums):
            for p in primes:
                if p * p > x:
                    break
                if x % p == 0:
                    if p in owner:
                        link(i, owner[p])
                    else:
                        owner[p] = i
                    while x % p == 0:
                        x //= p
            if x > 1:
                if x in owner:
                    link(i, owner[x])
                else:
                    owner[x] = i
        return max(size)
```

时间为 O(√M log log(M+2) + n(√M + log M·α(n)))，辅助空间为 O(n+√M+u)。

## 边界与验证

u 为不同质因数数目。除尽小质因数后剩余的大质因数也要登记，数字一单独成组。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
