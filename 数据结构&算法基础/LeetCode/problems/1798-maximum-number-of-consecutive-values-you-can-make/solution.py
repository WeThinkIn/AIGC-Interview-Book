class Solution:
    def getMaximumConsecutive(self, coins):
        end = 1
        for x in sorted(coins):
            if x > end:
                break
            end += x
        return end
