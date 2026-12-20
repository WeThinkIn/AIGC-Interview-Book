# 2584. 分割数组使乘积互质

[力扣中国站原题](https://leetcode.cn/problems/split-the-array-to-make-coprime-products/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

将数组切成两个非空部分，求最早使两边乘积互质的切点。

## 把同一质因子的首尾位置连成禁切区间

先筛出试除所需的小质数。对每个质因子记录首次出现的下标，在该下标维护所有相关质因子最后出现的最远位置。随后从左向右合并覆盖范围。

## 为什么成立

两边不互质等价于某个质因子在切点两侧都出现。扫描到一个下标时，已见因子都没有延伸到它右边，就可以在这里切开。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def findValidSplit(self, nums):
        n = len(nums)
        if n < 2:
            return -1
        u = isqrt(max(nums))
        isprime = bytearray([1]) * (u + 1)
        primes = []
        for p in range(2, u + 1):
            if isprime[p]:
                primes.append(p)
                if p * p <= u:
                    isprime[p * p :: p] = bytes((u - p * p) // p + 1)
        first = {}
        right = list(range(n))
        for i, x in enumerate(nums):
            for p in primes:
                if p * p > x:
                    break
                if x % p:
                    continue
                right[first.setdefault(p, i)] = i
                while x % p == 0:
                    x //= p
            if x > 1:
                right[first.setdefault(x, i)] = i
        end = 0
        for i in range(n - 1):
            end = max(end, right[i])
            if end == i:
                return i
        return -1
```

时间为 O(n(π(√V)+log V)+√V log log V)，π 表示质数计数，V 为最大值，辅助空间为 O(n+√V+u)，u 为不同质因子数。

## 边界与验证

数值一没有质因子，不会限制切点。末尾不能切，单元素直接返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
