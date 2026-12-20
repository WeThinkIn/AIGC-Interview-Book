class Solution:
    def minPatches(self, nums, n):
        end = n + 1
        reach = 1
        patches = 0
        for x in nums:
            if reach >= end:
                return patches
            if x > reach:
                gap = (min(x, end) - 1) // reach
                count = gap.bit_length()
                reach <<= count
                patches += count
                if reach >= end:
                    return patches
            reach += x
        if reach < end:
            patches += (n // reach).bit_length()
        return patches
