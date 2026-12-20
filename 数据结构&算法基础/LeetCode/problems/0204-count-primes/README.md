# 204. 计数质数

[力扣中国站原题](https://leetcode.cn/problems/count-primes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/count-primes/submissions/764039533/)已核对 182/182 个用例。运行时间 65 ms，击败 **97.84%**，内存 22.4 MB，击败 99.62%。 [查看同语言对比](../../官方判题.md)

统计严格小于给定整数 n 的质数数量。

## 只保存奇数的埃拉托斯特尼筛

单独计算质数二。数组下标 i 表示奇数 2i+1，对每个尚未排除的奇数质数，从它的平方开始，用等差切片批量标记奇数倍。

## 为什么成立

所有小于 p² 的合数倍已经被更小因子排除，且合数至少有一个因子不超过自身平方根。因此筛到 n−1 的平方根即可。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def countPrimes(self, n):
        if n <= 2:
            return 0
        size = n // 2
        sieve = bytearray([1]) * size
        sieve[0] = 0
        for p in range(3, isqrt(n - 1) + 1, 2):
            if sieve[p >> 1]:
                start = p * p >> 1
                sieve[start::p] = bytes((size - 1 - start) // p + 1)
        return 1 + sieve.count(1)
```

时间为 O(n log log n)，辅助空间为 O(n)。

## 边界与验证

上界 n 不纳入结果，数字一也必须排除。奇数值间隔 2p 转换成数组下标后只需步长 p。

本地通过 3 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 枚举 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
