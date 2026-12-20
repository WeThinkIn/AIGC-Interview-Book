class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, value in enumerate(nums):
            other = target - value
            if other in seen:
                return [seen[other], i]
            seen[value] = i
