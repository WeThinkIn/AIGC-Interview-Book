class Solution:
    def change(self, amount, coins):
        ways = [1] + [0] * amount
        for c in coins:
            for total in range(c, amount + 1):
                ways[total] += ways[total - c]
        return ways[amount]
