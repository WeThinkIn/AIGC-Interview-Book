class Solution:
    def minMoves(self, target, maxDoubles):
        steps = 0
        while target > 1 and maxDoubles:
            steps += 1 + (target & 1)
            target >>= 1
            maxDoubles -= 1
        return steps + target - 1
