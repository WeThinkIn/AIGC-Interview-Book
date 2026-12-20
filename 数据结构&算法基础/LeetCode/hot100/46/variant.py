from itertools import permutations


class Solution:
    def permute(self, nums):
        return [list(row) for row in permutations(nums)]
