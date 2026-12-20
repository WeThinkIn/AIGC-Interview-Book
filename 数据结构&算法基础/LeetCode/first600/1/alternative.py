class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        lookup = seen.get
        for right, value in enumerate(nums):
            left = lookup(target - value)
            if left is not None:
                return [left, right]
            seen[value] = right
