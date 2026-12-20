# 3984. 可整除游戏

[力扣中国站原题](https://leetcode.cn/problems/divisible-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

选择一个大于一的整数和非空连续区间，能被它整除的值记正分，其余记负分，求最高分乘以达到它的最小整数。

## 只枚举实际出现的质因数，按正贡献位置更新最大子段和

任意合数换成它的质因数，原正贡献仍为正，还可能增加正贡献。对每个质数，只在它整除当前值时更新最大子段和，用数组前缀和一次扣除两次命中间的负贡献。

## 为什么成立

最优的正分区间一定以正贡献结尾。在相邻两次可整除位置之间，所有数都贡献负值，因此可以把这一段合成一次扣减。分数相同时比较质数大小。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def divisibleGame(self, nums):
        limit = isqrt(max(nums))
        composite = bytearray(limit + 1)
        primes = []
        for p in range(2, limit + 1):
            if not composite[p]:
                primes.append(p)
                for i in range(p * p, limit + 1, p):
                    composite[i] = 1
        state = {}
        prefix = 0
        score = -1
        chosen = 2
        for x in nums:
            v = x
            factors = []
            for p in primes:
                if p * p > v:
                    break
                if v % p == 0:
                    factors.append(p)
                    while v % p == 0:
                        v //= p
            if v > 1:
                factors.append(v)
            for p in factors:
                old, end = state.get(p, (0, 0))
                value = max(0, old - (prefix - end)) + x
                state[p] = (value, prefix + x)
                if value > score or value == score and p < chosen:
                    score, chosen = value, p
            prefix += x
        return score * chosen % 1_000_000_007
```

时间为 O(n·√M) 上界，辅助空间为 O(√M+U)。

## 边界与验证

如果数组全是一，最优非空区间只取一个元素，分数为负一，最小整数为二。M 是最大元素，U 是不同质因数总数。

本地通过 3 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
