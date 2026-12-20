# 2338. 统计理想数组的数目

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-ideal-arrays/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

统计长度固定、每一项都整除后一项且所有值不超过上界的正整数数组。

## 按末项质因数分别分配指数增量

固定最后一个值，分解出各质因子的指数。某个指数 e 可以看成分到 n 个位置上的非负增量之和，用隔板法算出分法数。预筛最小质因子，去除一个完整的质因子幂后复用较小末项的结果。

## 为什么成立

整除链恰好要求每种质因子的指数序列非递减。初始指数和相邻差组成一组非负增量，和为 e，有 C(n+e−1,e) 种取法。各质因子选择独立，所有中间值又都整除末项，于是可按末项相加。

## Python 3 实现

```python
from math import comb, isqrt


class Solution:
    def idealArrays(self, n, maxValue):
        mod = 1000000007
        spf = list(range(maxValue + 1))
        for p in range(2, isqrt(maxValue) + 1):
            if spf[p] == p:
                for j in range(p * p, maxValue + 1, p):
                    if spf[j] == j:
                        spf[j] = p
        ways = [comb(n - 1 + i, i) % mod for i in range(maxValue.bit_length())]
        count = [1] * (maxValue + 1)
        ans = 1
        for x in range(2, maxValue + 1):
            p = spf[x]
            rem = x
            e = 0
            while rem % p == 0:
                rem //= p
                e += 1
            count[x] = count[rem] * ways[e] % mod
            ans += count[x]
        return ans % mod
```

时间为 O(M log(M+1))，M 为最大允许值，按题面数值范围计，辅助空间为 O(M)。

## 边界与验证

末项为一时只有全一序列。允许相等，因此增量可以为零。组合数先精确求出再取模。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
