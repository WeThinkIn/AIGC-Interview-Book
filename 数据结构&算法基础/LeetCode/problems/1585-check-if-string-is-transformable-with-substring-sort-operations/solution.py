from collections import deque


class Solution:
    def isTransformable(self, s, t):
        positions = [deque() for _ in range(10)]
        for i, c in enumerate(s):
            positions[int(c)].append(i)
        for c in t:
            d = int(c)
            if not positions[d]:
                return False
            pos = positions[d].popleft()
            for x in range(d):
                if positions[x] and positions[x][0] < pos:
                    return False
        return True
