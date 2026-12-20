class Solution:
    def findDisappearedNumbers(self, nums):
        seen = bytearray(len(nums) + 1)
        for x in nums:
            seen[x] = 1
        return [x for x in range(1, len(seen)) if not seen[x]]
