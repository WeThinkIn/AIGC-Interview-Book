class Solution:
    def arithmeticTriplets(self, nums, diff):
        values = set(nums)
        return sum(x + diff in values and x + 2 * diff in values for x in nums)
