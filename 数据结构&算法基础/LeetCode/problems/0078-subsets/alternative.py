from itertools import combinations


class Solution:
    def subsets(self, nums):
        return [
            list(p) for size in range(len(nums) + 1) for p in combinations(nums, size)
        ]
