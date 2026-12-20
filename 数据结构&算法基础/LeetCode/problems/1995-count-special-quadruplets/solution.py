from collections import defaultdict


class Solution:
    def countQuadruplets(self, nums):
        freq = defaultdict(int)
        ans = 0
        for j in range(1, len(nums) - 2):
            for i in range(j):
                freq[nums[i] + nums[j]] += 1
            for l in range(j + 2, len(nums)):
                ans += freq[nums[l] - nums[j + 1]]
        return ans
