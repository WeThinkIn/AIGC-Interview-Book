class Solution:
    def minStoneSum(self, piles, k):
        u = max(piles)
        freq = [0] * (u + 1)
        for x in piles:
            freq[x] += 1
        total = sum(piles)
        for x in range(u, 1, -1):
            take = min(k, freq[x])
            total -= take * (x // 2)
            freq[(x + 1) // 2] += take
            k -= take
            if not k:
                break
        return total
