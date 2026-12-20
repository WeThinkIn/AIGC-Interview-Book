class Solution:
    def maxDistance(self, position, m):
        position.sort()
        lo, hi = 1, (position[-1] - position[0]) // (m - 1)
        while lo < hi:
            gap = (lo + hi + 1) // 2
            last = position[0]
            used = 1
            for x in position:
                if x - last >= gap:
                    last = x
                    used += 1
                    if used == m:
                        break
            if used >= m:
                lo = gap
            else:
                hi = gap - 1
        return lo
