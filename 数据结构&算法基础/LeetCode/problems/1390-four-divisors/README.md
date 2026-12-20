# 1390. 四因数

[力扣中国站原题](https://leetcode.cn/problems/four-divisors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

只对恰好有四个正因数的输入值计算因数和，再将各项相加。

## 最小质因子筛识别两类四因数整数

筛出最小质因子 p，检查商是与 p 不同的质数，还是 p 的平方。分别用四项展开式直接计算因数和。

## 为什么成立

因数个数等于各质因子指数加一的乘积。四只能分成四或二乘二，因此原数必为质数立方或两个不同质数的乘积。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def sumFourDivisors(self, nums):
        n = max(nums)
        small = list(range(n + 1))
        for p in range(2, isqrt(n) + 1):
            if small[p] != p:
                continue
            for x in range(p * p, n + 1, p):
                if small[x] == x:
                    small[x] = p
        ans = 0
        for x in nums:
            if x < 6:
                continue
            p = small[x]
            q = x // p
            if q != p and q > 1 and small[q] == q:
                ans += (p + 1) * (q + 1)
            elif q == p * p:
                ans += 1 + p + q + x
        return ans
```

时间为 O(U log log U+n)，U 为最大输入值，辅助空间为 O(U)。

## 边界与验证

质数平方只有三个正因数，应排除。输入中的重复元素各自贡献。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 筛法 · 质因数分解

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
