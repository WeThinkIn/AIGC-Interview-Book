from collections import deque


class Solution:
    def maxSlidingWindow(self, nums, k):
        if k == 1:
            return nums[:]
        if k == len(nums):
            return [max(nums)]
        window = deque()
        out = []
        for i, x in enumerate(nums):
            if i >= k and window[0] == nums[i - k]:
                window.popleft()
            while window and window[-1] < x:
                window.pop()
            window.append(x)
            if i + 1 >= k:
                out.append(window[0])
        return out
