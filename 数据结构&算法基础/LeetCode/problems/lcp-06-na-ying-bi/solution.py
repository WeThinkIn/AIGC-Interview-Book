class Solution:
    def minCount(self, coins):
        return sum((c + 1) // 2 for c in coins)
