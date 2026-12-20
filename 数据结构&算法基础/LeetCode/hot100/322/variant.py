class Solution:
    def coinChange(self, coins, amount):
        if amount == 0:
            return 0
        coins = [c for c in coins if c <= amount]
        if not coins:
            return -1
        if len(coins) == 1:
            return amount // coins[0] if amount % coins[0] == 0 else -1
        target = 1 << amount
        mask = (target << 1) - 1
        front = seen = 1
        depth = 0
        while front:
            depth += 1
            nxt = 0
            for coin in coins:
                nxt |= front << coin
            if nxt & target:
                return depth
            front = nxt & mask & ~seen
            seen |= front
        return -1
