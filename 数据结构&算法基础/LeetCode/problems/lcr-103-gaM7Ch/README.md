# LCR 103. 零钱兑换

[力扣中国站原题](https://leetcode.cn/problems/gaM7Ch/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给出可无限使用的正面额硬币，找凑成指定金额所需的最少枚数，无法凑成时返回 −1。

## 先约去公因子，再做完全背包

丢掉超过目标的面额。若剩余面额的最大公因子不能整除金额则无解，否则同时约掉这个公因子。对每种面额 c，从 c 向上更新余额 x 的答案。

## 为什么成立

任一使用 c 的方案都可以取走一枚，剩下的金额是 x−c。正向扫描允许复用同一种硬币，保留旧值则覆盖不用它的方案。A 是约分后的目标，m 为可用面额数。

## Python 3 实现

```python
from math import gcd


class Solution:
    def coinChange(self, coins, amount):
        if amount == 0:
            return 0
        coins = [c for c in coins if c <= amount]
        if not coins:
            return -1
        step = gcd(*coins)
        if amount % step:
            return -1
        amount //= step
        dp = [0] + [amount + 1] * amount
        for coin in coins:
            coin //= step
            for x in range(coin, amount + 1):
                pick = dp[x - coin] + 1
                if pick < dp[x]:
                    dp[x] = pick
        return dp[amount] if dp[amount] <= amount else -1
```

时间为 O(mA)，辅助空间为 O(A + m)。

## 边界与验证

金额为零时无需硬币。倒序枚举余额会限制每种面额只能使用一次，与本题条件不符。

本地通过 4 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
