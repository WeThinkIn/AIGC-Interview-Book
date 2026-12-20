class Solution:
    def findMaxLength(self, nums):
        first = {0: -1}
        total = best = 0
        for i, x in enumerate(nums):
            total += 1 if x else -1
            start = first.setdefault(total, i)
            if i - start > best:
                best = i - start
        return best
