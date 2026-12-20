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
