class Solution:
    def findFinalValue(self, nums, original):
        mask = 0
        for x in nums:
            q, r = divmod(x, original)
            if r == 0 and q & (q - 1) == 0:
                mask |= q
        return original * ((mask + 1) & ~mask)
