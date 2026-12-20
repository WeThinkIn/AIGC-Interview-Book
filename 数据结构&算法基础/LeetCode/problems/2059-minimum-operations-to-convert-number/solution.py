from collections import deque


class Solution:
    def minimumOperations(self, nums, start, goal):
        q = deque([(start, 0)])
        seen = bytearray(1001)
        seen[start] = 1
        while q:
            x, d = q.popleft()
            for v in nums:
                for y in (x + v, x - v, x ^ v):
                    if y == goal:
                        return d + 1
                    if 0 <= y <= 1000 and not seen[y]:
                        seen[y] = 1
                        q.append((y, d + 1))
        return -1
