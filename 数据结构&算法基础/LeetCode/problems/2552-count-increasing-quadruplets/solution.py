class Solution:
    def countQuadruplets(self, nums):
        triple = [0] * len(nums)
        ans = 0
        for end, x in enumerate(nums):
            smaller = 0
            for j in range(end):
                if nums[j] < x:
                    ans += triple[j]
                    smaller += 1
                else:
                    triple[j] += smaller
        return ans
