class Solution:
    def countDistinctIntegers(self, nums):
        values = set(nums)
        values.update(int(str(x)[::-1]) for x in nums)
        return len(values)
