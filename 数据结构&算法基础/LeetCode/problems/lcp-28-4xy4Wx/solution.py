class Solution:
    def purchasePlans(self, nums, target):
        nums.sort()
        ans = 0
        j = len(nums) - 1
        for i, v in enumerate(nums):
            while i < j and v + nums[j] > target:
                j -= 1
            if i >= j:
                break
            ans += j - i
        return ans % 1000000007
