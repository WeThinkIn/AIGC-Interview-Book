class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        values = set(nums)
        best = 0
        for start in values:
            if start - 1 in values:
                continue
            end = start + 1
            while end in values:
                end += 1
            if end - start > best:
                best = end - start
        return best
