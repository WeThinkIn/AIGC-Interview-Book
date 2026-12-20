class Solution:
    def maxConsecutive(self, bottom, top, special):
        special.sort()
        prev = bottom - 1
        best = 0
        for x in special:
            best = max(best, x - prev - 1)
            prev = x
        return max(best, top - prev)
