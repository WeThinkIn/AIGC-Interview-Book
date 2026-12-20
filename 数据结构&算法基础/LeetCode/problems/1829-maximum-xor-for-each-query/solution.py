class Solution:
    def getMaximumXor(self, nums, maximumBit):
        mask = (1 << maximumBit) - 1
        out = []
        for x in nums:
            mask ^= x
            out.append(mask)
        out.reverse()
        return out
