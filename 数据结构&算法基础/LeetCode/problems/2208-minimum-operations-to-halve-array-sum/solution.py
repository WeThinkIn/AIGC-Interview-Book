from heapq import heapify, heapreplace


class Solution:
    def halveArray(self, nums):
        q = [-(x << 25) for x in nums]
        heapify(q)
        left = -sum(q) // 2
        steps = 0
        while left > 0:
            part = q[0] // 2
            heapreplace(q, part)
            left += part
            steps += 1
        return steps
