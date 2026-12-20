class Solution:
    def findKDistantIndices(self, nums, key, k):
        ans = []
        start = 0
        for i, x in enumerate(nums):
            if x == key:
                end = min(len(nums), i + k + 1)
                ans.extend(range(max(start, i - k), end))
                start = end
        return ans
