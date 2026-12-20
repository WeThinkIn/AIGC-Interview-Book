from collections import deque


class Solution:
    def maxSlidingWindow(self, nums: list[int], k: int) -> list[int]:
        candidates = deque()
        values = []
        for i, x in enumerate(nums):
            if candidates and candidates[0] <= i - k:
                candidates.popleft()
            while candidates and nums[candidates[-1]] <= x:
                candidates.pop()
            candidates.append(i)
            if i >= k - 1:
                values.append(nums[candidates[0]])
        return values
