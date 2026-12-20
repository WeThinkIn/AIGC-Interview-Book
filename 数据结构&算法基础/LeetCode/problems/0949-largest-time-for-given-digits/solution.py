from itertools import permutations


class Solution:
    def largestTimeFromDigits(self, arr):
        best = max(
            (
                h * 600 + i * 60 + j * 10 + k
                for h, i, j, k in permutations(arr)
                if h * 10 + i < 24 and j < 6
            ),
            default=-1,
        )
        if best < 0:
            return ""
        h, m = divmod(best, 60)
        return f"{h:02d}:{m:02d}"
