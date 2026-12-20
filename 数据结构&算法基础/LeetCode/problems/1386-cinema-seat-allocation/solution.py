class Solution:
    def maxNumberOfFamilies(self, n, reservedSeats):
        masks = {}
        for r, c in reservedSeats:
            if 2 <= c <= 9:
                masks[r] = masks.get(r, 0) | 1 << (c - 2)
        ans = 2 * (n - len(masks))
        for mask in masks.values():
            if mask & 15 == 0 or mask & 240 == 0 or mask & 60 == 0:
                ans += 1
        return ans
