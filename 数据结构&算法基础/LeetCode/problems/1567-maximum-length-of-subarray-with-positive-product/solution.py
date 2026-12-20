class Solution:
    def getMaxLen(self, nums):
        p = q = best = 0
        for x in nums:
            if x > 0:
                p += 1
                if q:
                    q += 1
            elif x < 0:
                p, q = (q + 1 if q else 0), p + 1
            else:
                p = q = 0
            best = max(best, p)
        return best
