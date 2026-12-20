class Solution:
    def maxJump(self, stones):
        if len(stones) == 2:
            return stones[1] - stones[0]
        return max(stones[i] - stones[i - 2] for i in range(2, len(stones)))
