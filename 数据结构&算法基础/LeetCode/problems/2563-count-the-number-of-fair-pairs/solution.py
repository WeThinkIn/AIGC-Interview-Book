class Solution:
    def countFairPairs(self, nums, lower, upper):
        nums.sort()

        def count(bound):
            l, r = 0, len(nums) - 1
            ans = 0
            while l < r:
                if nums[l] + nums[r] <= bound:
                    ans += r - l
                    l += 1
                else:
                    r -= 1
            return ans

        return count(upper) - count(lower - 1)
