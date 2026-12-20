class Solution:
    def maximumScore(self, nums, k):
        i = j = k
        low = best = nums[k]
        n = len(nums)
        while i or j + 1 < n:
            if j + 1 == n or i and nums[i - 1] > nums[j + 1]:
                i -= 1
                low = min(low, nums[i])
            else:
                j += 1
                low = min(low, nums[j])
            best = max(best, low * (j - i + 1))
        return best
