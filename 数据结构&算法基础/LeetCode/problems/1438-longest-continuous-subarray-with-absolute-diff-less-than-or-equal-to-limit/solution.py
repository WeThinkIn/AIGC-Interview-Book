from collections import deque


class Solution:
    def longestSubarray(self, nums, limit):
        hi, lo = deque(), deque()
        left = best = 0
        for i, x in enumerate(nums):
            while hi and nums[hi[-1]] <= x:
                hi.pop()
            while lo and nums[lo[-1]] >= x:
                lo.pop()
            hi.append(i)
            lo.append(i)
            while nums[hi[0]] - nums[lo[0]] > limit:
                left = min(hi[0], lo[0]) + 1
                if hi[0] < left:
                    hi.popleft()
                if lo[0] < left:
                    lo.popleft()
            best = max(best, i - left + 1)
        return best
