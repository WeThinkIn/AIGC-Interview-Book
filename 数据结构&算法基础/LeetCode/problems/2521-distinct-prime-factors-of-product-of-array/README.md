# 2521. 数组乘积中的不同质因数数目

[力扣中国站原题](https://leetcode.cn/problems/distinct-prime-factors-of-product-of-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

求全部数组元素相乘后含有多少种不同的质因数。

## 逐个分解原数并合并质因子集合

只分解不同的原始值。遇到能整除当前值的因数就加入集合并除尽该因数，最后把剩余的大于一的整数也放入集合。

## 为什么成立

质数整除一个乘积必然整除其中至少一个因子，反之也成立。因此乘积中的不同质因子集合就是各个元素的质因子并集，无需构造巨大乘积。

## Python 3 实现

```python
class Solution:
    def distinctPrimeFactors(self, nums):
        primes = set()
        for x in set(nums):
            p = 2
            while p * p <= x:
                if x % p == 0:
                    primes.add(p)
                    while x % p == 0:
                        x //= p
                p = 3 if p == 2 else p + 2
            if x > 1:
                primes.add(x)
        return len(primes)
```

时间为 O(n + d√U)，d 为不同值个数，U 为上界，辅助空间为 O(d + p)，p 为不同质因子个数。

## 边界与验证

重复数值和同一质数的多次幂只贡献一种质因子。试除过程中上界可随剩余值减小。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 最大公约数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
