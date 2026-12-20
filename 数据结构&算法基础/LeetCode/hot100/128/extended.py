class Solution:
    def longestConsecutive(self, nums):
        if not nums:
            return 0
        low = min(nums)
        width = max(nums) - low + 1
        if width <= 2 * len(nums):
            flags = bytearray(width)
            for x in nums:
                flags[x - low] = 1
            return max(map(len, flags.split(b"\0")))
        seen = set(nums)
        best = 0
        for x in seen:
            if x - 1 not in seen:
                stop = x + 1
                while stop in seen:
                    stop += 1
                if stop - x > best:
                    best = stop - x
        return best
