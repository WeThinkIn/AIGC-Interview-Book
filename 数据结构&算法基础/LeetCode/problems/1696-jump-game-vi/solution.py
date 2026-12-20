from collections import deque


class Solution:
    def maxResult(self, nums, k):
        q = deque([(0, nums[0])])
        for i in range(1, len(nums)):
            if i - q[0][0] > k:
                q.popleft()
            val = nums[i] + q[0][1]
            while q and q[-1][1] <= val:
                q.pop()
            q.append((i, val))
        return q[-1][1]
