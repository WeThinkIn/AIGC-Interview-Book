class Solution:
    def dominantIndex(self, nums):
        top = next_best = -1
        idx = -1
        for i, x in enumerate(nums):
            if x > top:
                top, next_best, idx = x, top, i
            elif x > next_best:
                next_best = x
        return idx if top >= 2 * next_best else -1
