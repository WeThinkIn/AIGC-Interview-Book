class Solution:
    def summaryRanges(self, nums):
        out = []
        i = 0
        while i < len(nums):
            start = nums[i]
            while i + 1 < len(nums) and nums[i + 1] == nums[i] + 1:
                i += 1
            end = nums[i]
            out.append(str(start) if start == end else f"{start}->{end}")
            i += 1
        return out
