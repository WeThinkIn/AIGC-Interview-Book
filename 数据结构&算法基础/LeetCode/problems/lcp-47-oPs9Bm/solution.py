class Solution:
    def securityCheck(self, capacities, k):
        total = sum(capacities) - len(capacities)
        if k > total:
            return 0
        k = min(k, total - k)
        # 第 i 段保存权值和为 i 的方案数，各段之间不会产生进位。
        width = len(capacities) + 1
        mask = (1 << (width * (k + 1))) - 1
        ways = 1
        for c in capacities:
            if c - 1 <= k:
                ways = (ways + (ways << (width * (c - 1)))) & mask
        return (ways >> (width * k)) % 1000000007
