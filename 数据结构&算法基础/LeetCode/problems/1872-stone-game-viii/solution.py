class Solution:
    def stoneGameVIII(self, stones):
        prefix = best = sum(stones)
        for i in range(len(stones) - 1, 1, -1):
            prefix -= stones[i]
            best = max(best, prefix - best)
        return best
