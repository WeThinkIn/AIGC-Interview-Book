class Solution:
    def minKBitFlips(self, nums, k):
        active = ans = 0
        for i, x in enumerate(nums):
            if i >= k and nums[i - k] >= 2:
                active ^= 1
                nums[i - k] -= 2
            if x == active:
                if i + k > len(nums):
                    return -1
                nums[i] += 2
                active ^= 1
                ans += 1
        return ans
