# 279. 完全平方数

[中国站原题](https://leetcode.cn/problems/perfect-squares/) · 动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/perfect-squares/submissions/764030502/)已核对 589/589 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 52.91%。 [查看同语言对比](../../官方判题.md)

求和恰为正整数 n 所需的最少完全平方数个数。

## 用平方和定理把候选个数限制为四类

先判断 n 是否为完全平方。除尽因子 4 后，若余数对 8 取模等于 7，则由勒让德三平方定理必须用四项。其余情况枚举第一项，检查剩余数能否写成一个平方。

## 为什么成立

拉格朗日四平方定理给出四项上界。不能表示为三平方之和的正整数恰为 4ᵃ(8b+7)。两个平方的和若能被 4 整除，两项底数都为偶数，因此除尽因子 4 也不影响两平方判定。排除 1、2、4 后只剩 3。

## Python 3

```python
from math import isqrt


class Solution:
    def numSquares(self, n):
        def square(x):
            return isqrt(x) ** 2 == x

        if square(n):
            return 1
        # 勒让德三平方定理排除 4^a(8b+7)。
        while n % 4 == 0:
            n //= 4
        if n % 8 == 7:
            return 4
        for i in range(1, isqrt(n) + 1):
            if square(n - i * i):
                return 2
        return 3
```

时间为 O(√n) 次整数平方检查，辅助空间为 O(1) 个整数。

## 边界与验证

使用 isqrt 做整数判断，避免浮点舍入。该循环要求 n 为正，若扩展到零必须先返回零。

本地已核对 2 组公开输入和 202 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 打家劫舍](../0198-house-robber/README.md) · [下一题 · 零钱兑换](../0322-coin-change/README.md)
