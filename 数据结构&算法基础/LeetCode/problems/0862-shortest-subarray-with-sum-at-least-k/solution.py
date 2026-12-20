from collections import deque


class Solution:
    def shortestSubarray(self, nums, k):
        q = deque([(0, 0)])
        value = 0
        answer = len(nums) + 1
        for i, x in enumerate(nums, 1):
            value += x
            while q and value - q[0][1] >= k:
                answer = min(answer, i - q.popleft()[0])
            while q and q[-1][1] >= value:
                q.pop()
            q.append((i, value))
        return answer if answer <= len(nums) else -1
