class Solution:
    def maximumDetonation(self, bombs):
        n = len(bombs)
        reach = []
        for a, b, r in bombs:
            mask = 0
            for j, (x, y, _) in enumerate(bombs):
                if (a - x) ** 2 + (b - y) ** 2 <= r * r:
                    mask |= 1 << j
            reach.append(mask)
        for k in range(n):
            bit = 1 << k
            for i in range(n):
                if reach[i] & bit:
                    reach[i] |= reach[k]
        return max(mask.bit_count() for mask in reach)
