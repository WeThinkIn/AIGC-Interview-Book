class Solution:
    def numJewelsInStones(self, jewels, stones):
        special = set(jewels)
        return sum(c in special for c in stones)
