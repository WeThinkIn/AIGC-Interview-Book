from collections import Counter


class Solution:
    def isPossibleDivide(self, nums, k):
        if len(nums) % k:
            return False
        counts = Counter(nums)
        for x in sorted(counts):
            copies = counts[x]
            if copies == 0:
                continue
            for y in range(x, x + k):
                if counts[y] < copies:
                    return False
                counts[y] -= copies
        return True
