class Solution:
    def countSubarrays(self, nums, minK, maxK):
        bad = low = high = -1
        ans = 0
        for i, x in enumerate(nums):
            if x < minK or x > maxK:
                bad = i
            if x == minK:
                low = i
            if x == maxK:
                high = i
            end = min(low, high)
            if end > bad:
                ans += end - bad
        return ans
