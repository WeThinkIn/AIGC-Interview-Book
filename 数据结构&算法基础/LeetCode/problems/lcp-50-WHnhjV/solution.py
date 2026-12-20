class Solution:
    def giveGem(self, gem, operations):
        for x, y in operations:
            value = gem[x] // 2
            gem[x] -= value
            gem[y] += value
        return max(gem) - min(gem)
