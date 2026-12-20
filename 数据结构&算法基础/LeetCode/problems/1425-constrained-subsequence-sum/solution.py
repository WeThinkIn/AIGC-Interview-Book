from collections import deque


class Solution:
    def constrainedSubsetSum(self, nums, k):
        q = deque()
        ans = nums[0]
        for i, x in enumerate(nums):
            if q and i - q[0][0] > k:
                q.popleft()
            value = x + (q[0][1] if q else 0)
            ans = max(ans, value)
            if value > 0:
                while q and q[-1][1] <= value:
                    q.pop()
                q.append((i, value))
        return ans
